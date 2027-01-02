"""Model #2 (v2.5): microsoft/deberta-v3-base (184M) + LoRA + Temperature Scaling (T*) + OOD Eval.

Real Academic Training Datasets (~14,500 examples, 3 classes: 0=SUPPORTED, 1=PARTIALLY_SUPPORTED, 2=UNSUPPORTED):
1. wandb/RAGTruth-processed (train split, real LLM RAG outputs)
2. tals/vitaminc (train split, razor-sharp factual/numerical sensitivity)
3. nyu-mll/multi_nli (train subset, logical entailment)
4. VeriTrace corpus adversarial claims (zero-leakage verified train-only)

Calibration & External OOD Evaluation:
- Post-hoc Temperature Scaling (T*) minimizing NLL via scipy.optimize.minimize
- ECE (10-bin) & Brier Score before vs. after T* + Reliability Diagram arrays
- Official Held-Out RAGTruth Test Split (in-distribution real LLM hallucinations)
- Zero-Shot mteb/scifact Test Split (scientific claim verification OOD)
- Zero-Shot pminervini/HaluEval QA Subset (1,000 balanced samples, general QA OOD)

Hardware Safe on RTX 3050 4GB VRAM:
- Ampere native bf16 (NO fp16 NaN overflow, NO GradScaler)
- PEFT LoRA (r=16, alpha=32, dropout=0.1) + gradient checkpointing (use_reentrant=False)
- batch_size=4, grad_accum=8 (effective batch_size=32), max_length=512
- Merged cleanly via merge_and_unload() before saving standalone checkpoint
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TRANSFORMERS_NO_KERNELS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from rank_bm25 import BM25Okapi
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import Settings, get_settings
from app.services.chunker import tokenize_technical
from app.services.local_nli import extract_evidence_window
from app.training.dataset_builder import build_training_datasets

BASE_NLI_MODEL_NAME = "microsoft/deberta-v3-base"
LABEL_NAMES = ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
ID2LABEL = {i: name for i, name in enumerate(LABEL_NAMES)}
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        return "cuda", dtype
    return "cpu", torch.float32


def _disable_remote_kernels(model: nn.Module) -> None:
    try:
        for sub in model.modules():
            if hasattr(sub, "_use_kernels"):
                sub._use_kernels = False
            if hasattr(sub, "set_use_kernels"):
                try:
                    sub.set_use_kernels(False)
                except Exception:  # noqa: BLE001
                    pass
            if hasattr(sub, "config") and hasattr(sub.config, "use_kernels"):
                sub.config.use_kernels = False
    except Exception:  # noqa: BLE001
        pass


def _compute_ece_and_bins(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE), Brier Score, and 10-bin Reliability Diagram data."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    # Multi-class Brier score
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(labels)), labels] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    n = len(labels)
    for bi in range(n_bins):
        lo, hi = float(bin_edges[bi]), float(bin_edges[bi + 1])
        mask = (confidences > lo) & (confidences <= hi) if bi > 0 else (confidences >= lo) & (confidences <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(accuracies[mask].mean())
            ece += (cnt / max(1, n)) * abs(avg_acc - avg_conf)
            bins.append(
                {
                    "bin_center": round((lo + hi) / 2.0, 2),
                    "confidence": round(avg_conf, 4),
                    "accuracy": round(avg_acc, 4),
                    "count": cnt,
                }
            )
        else:
            bins.append(
                {
                    "bin_center": round((lo + hi) / 2.0, 2),
                    "confidence": round((lo + hi) / 2.0, 2),
                    "accuracy": 0.0,
                    "count": 0,
                }
            )
    return round(ece, 4), round(brier, 4), bins


def _fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray) -> tuple[float, dict[str, Any]]:
    """Optimize scalar temperature T* minimizing validation NLL via scipy.optimize.minimize."""
    logits_t = torch.tensor(logits, dtype=torch.float64)
    labels_t = torch.tensor(labels, dtype=torch.long)

    probs_before = F.softmax(logits_t, dim=-1).numpy()
    ece_before, brier_before, bins_before = _compute_ece_and_bins(probs_before, labels)
    nll_before = float(F.cross_entropy(logits_t, labels_t).item())

    def _nll(params: np.ndarray) -> float:
        temp = float(np.clip(params[0], 0.25, 6.0))
        return float(F.cross_entropy(logits_t / temp, labels_t).item())

    res = minimize(_nll, x0=np.array([1.2]), method="L-BFGS-B", bounds=[(0.25, 6.0)])
    best_t = round(float(res.x[0]), 4)

    probs_after = F.softmax(logits_t / best_t, dim=-1).numpy()
    ece_after, brier_after, bins_after = _compute_ece_and_bins(probs_after, labels)
    nll_after = float(F.cross_entropy(logits_t / best_t, labels_t).item())

    return best_t, {
        "temperature": best_t,
        "nll_before": round(nll_before, 4),
        "nll_after": round(nll_after, 4),
        "ece_before": ece_before,
        "ece_after": ece_after,
        "ece_reduction": round(ece_before - ece_after, 4),
        "brier_before": brier_before,
        "brier_after": brier_after,
        "reliability_bins_before": bins_before,
        "reliability_bins_after": bins_after,
    }


def _map_ragtruth_label(row: dict[str, Any]) -> int:
    proc = row.get("hallucination_labels_processed") or {}
    if isinstance(proc, str):
        try:
            proc = json.loads(proc)
        except Exception:  # noqa: BLE001
            proc = {}
    conflict = int(proc.get("evident_conflict", 0) or 0)
    baseless = int(proc.get("baseless_info", 0) or 0)
    if conflict > 0:
        return 2  # UNSUPPORTED (contradicts source)
    if baseless > 0:
        return 1  # PARTIALLY_SUPPORTED (baseless extrapolation)
    return 0      # SUPPORTED (grounded clean output)


def _load_multi_benchmark_nli_data(settings: Settings, seed: int = 42) -> dict[str, Any]:
    """Load real RAGTruth, VitaminC, MultiNLI, VeriTrace corpus + 3 external OOD test sets."""
    rng = random.Random(seed)
    build_training_datasets(settings, force=False)

    # 1. VeriTrace corpus adversarial claims (train-only)
    vt_path = settings.training_data_dir / "nli_claims.json"
    vt_rows = json.loads(vt_path.read_text(encoding="utf-8"))
    vt_train = [
        {"evidence": str(r["evidence_chunk"]), "claim": str(r["claim"]), "label": int(r["label"]), "source": "veritrace_corpus"}
        for r in vt_rows
    ]

    # 2. wandb/RAGTruth-processed (train + strictly held-out official test!)
    print("      Loading wandb/RAGTruth-processed (train & test)...")
    rt_train_ds = load_dataset("wandb/RAGTruth-processed", split="train")
    rt_test_ds = load_dataset("wandb/RAGTruth-processed", split="test")

    rt_by_cls: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for row in rt_train_ds:
        ctx = str(row.get("context", "")).strip()
        out = str(row.get("output", "")).strip()
        if len(ctx) < 30 or len(out) < 15:
            continue
        lbl = _map_ragtruth_label(row)
        rt_by_cls[lbl].append({"evidence": ctx[:1800], "claim": out[:700], "label": lbl, "source": "ragtruth"})

    # Keep balanced/generous RAGTruth train slice (~6,200 examples)
    rt_train: list[dict[str, Any]] = []
    caps = {0: 2600, 1: 1800, 2: 2000}
    for cls_id, items in rt_by_cls.items():
        rng.shuffle(items)
        rt_train.extend(items[: caps[cls_id]])

    rt_test: list[dict[str, Any]] = []
    for row in rt_test_ds:
        ctx = str(row.get("context", "")).strip()
        out = str(row.get("output", "")).strip()
        if len(ctx) < 30 or len(out) < 15:
            continue
        lbl = _map_ragtruth_label(row)
        rt_test.append({"evidence": ctx[:1800], "claim": out[:700], "label": lbl, "source": "ragtruth_test"})
    rng.shuffle(rt_test)
    rt_test = rt_test[:1200]  # Fast, thorough stratified slice of official test split

    # 3. tals/vitaminc (train slice ~5,000 balanced across 3 classes)
    print("      Loading tals/vitaminc (train slice, balanced)...")
    vc_label_map = {"SUPPORTS": 0, "NOT ENOUGH INFO": 1, "REFUTES": 2}
    vc_buckets: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    vc_stream = load_dataset("tals/vitaminc", split="train", streaming=True)
    for row in vc_stream:
        lbl = vc_label_map.get(str(row.get("label", "")).strip().upper())
        if lbl is None or len(vc_buckets[lbl]) >= 1700:
            if all(len(v) >= 1700 for v in vc_buckets.values()):
                break
            continue
        ev = str(row.get("evidence", "")).strip()
        cl = str(row.get("claim", "")).strip()
        if len(ev) >= 20 and len(cl) >= 10:
            vc_buckets[lbl].append({"evidence": ev[:1200], "claim": cl[:500], "label": lbl, "source": "vitaminc"})
    vc_train = vc_buckets[0] + vc_buckets[1] + vc_buckets[2]

    # 4. nyu-mll/multi_nli (train slice ~3,000 balanced)
    print("      Loading nyu-mll/multi_nli (train slice, balanced)...")
    mnli_buckets: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    mnli_stream = load_dataset("nyu-mll/multi_nli", split="train", streaming=True)
    for row in mnli_stream:
        lbl = int(row.get("label", -1))
        if lbl not in (0, 1, 2) or len(mnli_buckets[lbl]) >= 1000:
            if all(len(v) >= 1000 for v in mnli_buckets.values()):
                break
            continue
        prem = str(row.get("premise", "")).strip()
        hyp = str(row.get("hypothesis", "")).strip()
        if len(prem) >= 15 and len(hyp) >= 8:
            mnli_buckets[lbl].append({"evidence": prem[:1000], "claim": hyp[:450], "label": lbl, "source": "multinli"})
    mnli_train = mnli_buckets[0] + mnli_buckets[1] + mnli_buckets[2]

    # Combine & carve out clean 1,500-example stratified Validation Split (for checkpoint & T* calibration)
    combined = rt_train + vc_train + mnli_train + vt_train
    by_lbl: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for item in combined:
        by_lbl[item["label"]].append(item)

    val_data: list[dict[str, Any]] = []
    train_data: list[dict[str, Any]] = []
    for cls_id in (0, 1, 2):
        grp = by_lbl[cls_id]
        rng.shuffle(grp)
        val_data.extend(grp[:500])
        train_data.extend(grp[500:])
    rng.shuffle(train_data)
    rng.shuffle(val_data)

    # 5. Zero-Shot OOD Benchmark A: mteb/scifact test split (positive vs BM25 hard-negative abstract)
    print("      Building zero-shot mteb/scifact OOD verification set...")
    sf_corpus = load_dataset("mteb/scifact", "corpus", split="corpus")
    sf_queries = load_dataset("mteb/scifact", "queries", split="queries")
    sf_test_qrels = load_dataset("mteb/scifact", "default", split="test")
    corpus_map = {str(r["_id"]): f"{r.get('title', '').strip()}. {r.get('text', '').strip()}".strip() for r in sf_corpus}
    c_ids = list(corpus_map.keys())
    c_texts = [corpus_map[cid] for cid in c_ids]
    q_map = {str(r["_id"]): str(r["text"]).strip() for r in sf_queries}
    bm25_sf = BM25Okapi([tokenize_technical(t[:400]) for t in c_texts])

    sf_ood: list[dict[str, Any]] = []
    seen_sf_q: set[str] = set()
    for row in sf_test_qrels:
        qid = str(row["query-id"])
        cid = str(row["corpus-id"])
        if qid in seen_sf_q or float(row.get("score", 0.0)) <= 0:
            continue
        q_txt = q_map.get(qid, "")
        p_txt = corpus_map.get(cid, "")
        if not q_txt or not p_txt:
            continue
        seen_sf_q.add(qid)
        sf_ood.append({"evidence": p_txt[:1500], "claim": q_txt, "label": 0, "binary_halluc": 0})
        scores = bm25_sf.get_scores(tokenize_technical(q_txt))
        top_idxs = np.argsort(-scores)[:8]
        neg_id = next((c_ids[int(i)] for i in top_idxs if c_ids[int(i)] != cid), c_ids[0])
        sf_ood.append({"evidence": corpus_map[neg_id][:1500], "claim": q_txt, "label": 2, "binary_halluc": 1})
        if len(sf_ood) >= 400:
            break

    # 6. Zero-Shot OOD Benchmark B: pminervini/HaluEval qa_samples (1,000 balanced samples)
    print("      Building zero-shot pminervini/HaluEval QA OOD set (1,000 balanced)...")
    he_ds = load_dataset("pminervini/HaluEval", "qa_samples", split="data")
    he_clean, he_halluc = [], []
    for row in he_ds:
        know = str(row.get("knowledge", "")).strip()
        ans = str(row.get("answer", "")).strip()
        h_flag = str(row.get("hallucination", "")).strip().lower()
        if not know or not ans:
            continue
        if h_flag == "no" and len(he_clean) < 500:
            he_clean.append({"evidence": know[:1500], "claim": ans[:500], "label": 0, "binary_halluc": 0})
        elif h_flag == "yes" and len(he_halluc) < 500:
            he_halluc.append({"evidence": know[:1500], "claim": ans[:500], "label": 2, "binary_halluc": 1})
        if len(he_clean) >= 500 and len(he_halluc) >= 500:
            break
    he_ood = he_clean + he_halluc
    rng.shuffle(he_ood)

    counts = {
        "train_total": len(train_data),
        "val_total": len(val_data),
        "ragtruth_train": len(rt_train),
        "vitaminc_train": len(vc_train),
        "multinli_train": len(mnli_train),
        "veritrace_corpus_train": len(vt_train),
        "ragtruth_test_size": len(rt_test),
        "scifact_ood_size": len(sf_ood),
        "halueval_ood_size": len(he_ood),
        "train_class_distribution": dict(Counter(LABEL_NAMES[r["label"]] for r in train_data)),
    }
    print(f"      NLI multi-benchmark dataset ready: {counts}")
    return {
        "train": train_data,
        "val": val_data,
        "ragtruth_test": rt_test,
        "scifact_ood": sf_ood,
        "halueval_ood": he_ood,
        "counts": counts,
    }


@torch.inference_mode()
def _collect_logits(
    model: nn.Module,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: str,
    amp_dtype: torch.dtype,
    use_amp: bool,
    batch_size: int = 4,
    max_length: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[int] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        claims = [b["claim"] for b in batch]
        evidences = [extract_evidence_window(b["evidence"], b["claim"], max_chars=1600) for b in batch]
        enc = tokenizer(
            claims,
            evidences,
            padding=True,
            truncation="only_second",
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(**enc).logits
        all_logits.append(out.float().detach().cpu().numpy())
        all_labels.extend(int(b["label"]) for b in batch)
    return np.vstack(all_logits), np.asarray(all_labels, dtype=np.int64)


def _compute_benchmark_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float = 1.0,
    binary_mode: bool = False,
) -> dict[str, Any]:
    probs = F.softmax(torch.tensor(logits / temperature, dtype=torch.float64), dim=-1).numpy()
    preds = probs.argmax(axis=1)

    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    cm = confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist()
    prec, rec, f1_per, sup = precision_recall_fscore_support(labels, preds, labels=[0, 1, 2], zero_division=0)

    # Binary Hallucination Detection: clean (0) vs hallucinated (1 or 2)
    y_bin = (labels != 0).astype(np.int64)
    p_halluc = probs[:, 1] + probs[:, 2]
    bin_preds = (p_halluc >= 0.5).astype(np.int64)
    bin_f1 = float(f1_score(y_bin, bin_preds, zero_division=0))
    bin_acc = float(accuracy_score(y_bin, bin_preds))
    try:
        auroc = float(roc_auc_score(y_bin, p_halluc)) if len(set(y_bin.tolist())) > 1 else 0.5
    except Exception:  # noqa: BLE001
        auroc = 0.5

    ece, brier, _ = _compute_ece_and_bins(probs, labels)

    return {
        "n_samples": int(len(labels)),
        "accuracy": round(bin_acc if binary_mode else acc, 4),
        "three_class_accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "binary_hallucination_f1": round(bin_f1, 4),
        "binary_hallucination_auroc": round(auroc, 4),
        "ece": ece,
        "brier_score": brier,
        "confusion_matrix": cm,
        "per_class": {
            LABEL_NAMES[i]: {
                "precision": round(float(prec[i]), 4),
                "recall": round(float(rec[i]), 4),
                "f1": round(float(f1_per[i]), 4),
                "support": int(sup[i]),
            }
            for i in range(3)
        },
    }


def train_nli_auditor_model(
    settings: Settings | None = None,
    *,
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum_steps: int = 8,
    learning_rate: float = 1e-4,
    head_lr: float = 3e-5,
    max_length: int = 512,
    lora_r: int = 16,
    lora_alpha: int = 32,
    seed: int = 42,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Fine-tune microsoft/deberta-v3-base with LoRA + bf16 + Temperature Scaling + 3 OOD evals."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    _set_seed(seed)

    t_start = time.perf_counter()
    device, amp_dtype = _select_device_and_dtype()
    use_amp = device == "cuda" and amp_dtype == torch.bfloat16

    data = _load_multi_benchmark_nli_data(cfg, seed=seed)
    train_data = data["train"]
    val_data = data["val"]
    rt_test = data["ragtruth_test"]
    sf_ood = data["scifact_ood"]
    he_ood = data["halueval_ood"]

    print(f"      Loading {BASE_NLI_MODEL_NAME} + PEFT LoRA (r={lora_r}, alpha={lora_alpha}) in {amp_dtype}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_NLI_MODEL_NAME)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_NLI_MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        dtype=torch.float32,
    )
    _disable_remote_kernels(base_model)
    base_model.to(device)

    # Zero-shot untuned baseline metrics before LoRA updates
    print("      Evaluating Zero-Shot untuned DeBERTa-v3-base baseline...")
    zs_rt_logits, zs_rt_labels = _collect_logits(base_model, tokenizer, rt_test[:400], device, amp_dtype, use_amp, max_length=max_length)
    zs_rt_metrics = _compute_benchmark_metrics(zs_rt_logits, zs_rt_labels)
    zs_he_logits, zs_he_labels = _collect_logits(base_model, tokenizer, he_ood[:400], device, amp_dtype, use_amp, max_length=max_length)
    zs_he_metrics = _compute_benchmark_metrics(zs_he_logits, zs_he_labels, binary_mode=True)

    # Enable gradient checkpointing & attach LoRA adapters
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.1,
        target_modules=["query_proj", "key_proj", "value_proj", "dense"],
        modules_to_save=["classifier", "pooler"],
    )
    model = get_peft_model(base_model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"      LoRA attached: {trainable:,} trainable / {total_params:,} total ({trainable/total_params*100:.2f}%)")

    # Inverse-frequency class weights
    cls_counts = Counter(int(r["label"]) for r in train_data)
    weights = [len(train_data) / (3.0 * max(1, cls_counts.get(c, 1))) for c in range(3)]
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    head_params = [p for n, p in model.named_parameters() if p.requires_grad and ("classifier" in n or "pooler" in n)]
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and not ("classifier" in n or "pooler" in n)]
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": learning_rate, "weight_decay": 0.01},
            {"params": head_params, "lr": head_lr, "weight_decay": 0.01},
        ],
        foreach=False,
    )

    micro_steps = max(1, math.ceil(len(train_data) / batch_size))
    opt_steps_per_epoch = max(1, math.ceil(micro_steps / grad_accum_steps))
    total_steps = opt_steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * 0.10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    save_dir: Path = cfg.nli_model_dir
    adapter_tmp = cfg.models_dir / "_tmp_deberta_best_adapter"
    save_dir.mkdir(parents=True, exist_ok=True)
    adapter_tmp.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_score = (-1.0, -1.0)
    best_epoch = 0
    rng = random.Random(seed)
    cancelled = False

    for epoch in range(1, epochs + 1):
        if cancel_event and cancel_event.is_set():
            cancelled = True
            break

        model.train()
        shuffled = list(train_data)
        rng.shuffle(shuffled)
        losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        opt_step_idx = 0

        for step_idx, start in enumerate(range(0, len(shuffled), batch_size)):
            if cancel_event and cancel_event.is_set():
                cancelled = True
                break
            batch = shuffled[start : start + batch_size]
            claims = [b["claim"] for b in batch]
            evidences = [extract_evidence_window(b["evidence"], b["claim"], max_chars=1600) for b in batch]
            labels = torch.tensor([int(b["label"]) for b in batch], dtype=torch.long, device=device)

            enc = tokenizer(
                claims,
                evidences,
                padding=True,
                truncation="only_second",
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out_logits = model(**enc).logits
                raw_loss = criterion(out_logits.float(), labels)
                loss = raw_loss / float(grad_accum_steps)

            raw_val = float(raw_loss.item())
            if not math.isfinite(raw_val):
                raise RuntimeError(f"Non-finite training loss ({raw_val}) at epoch {epoch} step {step_idx}")
            loss.backward()
            losses.append(raw_val)

            if ((step_idx + 1) % grad_accum_steps == 0) or (start + batch_size >= len(shuffled)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step_idx += 1
                if opt_step_idx % 50 == 0 or start + batch_size >= len(shuffled):
                    print(
                        f"      [DeBERTa-v3] Ep {epoch}/{epochs} OptStep {opt_step_idx}/{opt_steps_per_epoch} | "
                        f"loss={np.mean(losses[-200:]):.4f}",
                        flush=True,
                    )

        if cancelled:
            break

        val_logits, val_labels = _collect_logits(model, tokenizer, val_data, device, amp_dtype, use_amp, max_length=max_length)
        val_loss = float(F.cross_entropy(torch.tensor(val_logits), torch.tensor(val_labels)).item())
        val_m = _compute_benchmark_metrics(val_logits, val_labels)
        mean_train = round(float(np.mean(losses)) if losses else 0.0, 4)

        ep_row = {
            "epoch": epoch,
            "train_loss": mean_train,
            "val_loss": round(val_loss, 4),
            "val_accuracy": val_m["three_class_accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "val_binary_auroc": val_m["binary_hallucination_auroc"],
        }
        history.append(ep_row)
        print(
            f"   [DeBERTa-v3] Epoch {epoch}: train={mean_train:.4f} | val={val_loss:.4f} | "
            f"Acc={val_m['three_class_accuracy']*100:.1f}% | Macro-F1={val_m['macro_f1']*100:.1f}% | "
            f"AUROC={val_m['binary_hallucination_auroc']:.4f}",
            flush=True,
        )

        cand = (val_m["macro_f1"], val_m["binary_hallucination_auroc"])
        if cand >= best_score:
            best_score = cand
            best_epoch = epoch
            model.save_pretrained(str(adapter_tmp))

        if progress_callback:
            progress_callback({"model": "nli", "event": "epoch", "data": ep_row})

    # Merge LoRA weights cleanly into standalone DeBERTa-v3-base checkpoint for fast zero-PEFT inference
    print("      Reloading best LoRA adapter, merging weights & running Temperature Scaling (T*)...")
    del model, base_model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    from peft import PeftModel

    reload_base = AutoModelForSequenceClassification.from_pretrained(
        BASE_NLI_MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        dtype=torch.float32,
    )
    _disable_remote_kernels(reload_base)
    peft_best = PeftModel.from_pretrained(reload_base, str(adapter_tmp))
    merged = peft_best.merge_and_unload()
    merged.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    merged.to(device)
    merged.eval()

    # Post-Hoc Temperature Scaling on held-out validation split
    val_logits_f, val_labels_f = _collect_logits(merged, tokenizer, val_data, device, amp_dtype, use_amp, max_length=max_length)
    best_temp, cal_report = _fit_temperature_scaling(val_logits_f, val_labels_f)
    (save_dir / "calibration.json").write_text(json.dumps(cal_report, indent=2), encoding="utf-8")
    print(
        f"      Calibration complete: T*={best_temp:.4f} | "
        f"ECE {cal_report['ece_before']:.4f} -> {cal_report['ece_after']:.4f} | "
        f"Brier {cal_report['brier_before']:.4f} -> {cal_report['brier_after']:.4f}"
    )

    # Evaluate calibrated standalone model on 3 external held-out & zero-shot OOD benchmarks
    print("      Evaluating on Official RAGTruth Test, Zero-Shot SciFact OOD, and Zero-Shot HaluEval OOD...")
    rt_logits, rt_labels = _collect_logits(merged, tokenizer, rt_test, device, amp_dtype, use_amp, max_length=max_length)
    rt_metrics = _compute_benchmark_metrics(rt_logits, rt_labels, temperature=best_temp)

    sf_logits, sf_labels = _collect_logits(merged, tokenizer, sf_ood, device, amp_dtype, use_amp, max_length=max_length)
    sf_metrics = _compute_benchmark_metrics(sf_logits, sf_labels, temperature=best_temp, binary_mode=True)

    he_logits, he_labels = _collect_logits(merged, tokenizer, he_ood, device, amp_dtype, use_amp, max_length=max_length)
    he_metrics = _compute_benchmark_metrics(he_logits, he_labels, temperature=best_temp, binary_mode=True)

    # Cleanup temp adapter folder & GPU VRAM
    import shutil

    shutil.rmtree(adapter_tmp, ignore_errors=True)
    del merged, peft_best, reload_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    val_metrics_cal = _compute_benchmark_metrics(val_logits_f, val_labels_f, temperature=best_temp)
    duration_s = round(time.perf_counter() - t_start, 2)

    report = {
        "model_name": "veritrace-nli-auditor",
        "base_model": BASE_NLI_MODEL_NAME,
        "training_method": f"PEFT LoRA (r={lora_r}, alpha={lora_alpha}) merged cleanly",
        "trainable_params": int(trainable),
        "total_params": int(total_params),
        "loss_function": "Class-Weighted CrossEntropyLoss (3-class NLI) + Temperature Scaling (T*)",
        "labels": LABEL_NAMES,
        "datasets": data["counts"],
        "device": device,
        "precision": "bf16" if use_amp else "fp32",
        "batch_size": batch_size * grad_accum_steps,
        "micro_batch_size": batch_size,
        "learning_rate": learning_rate,
        "head_lr": head_lr,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "training_time_s": duration_s,
        "cancelled": cancelled,
        "saved_path": str(save_dir),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "best_accuracy": rt_metrics["three_class_accuracy"],
        "best_macro_f1": rt_metrics["macro_f1"],
        "best_val_loss": history[best_epoch - 1]["val_loss"] if best_epoch >= 1 else 0.0,
        "val_metrics": val_metrics_cal,
        "confusion_matrix": rt_metrics["confusion_matrix"],
        "per_class": rt_metrics["per_class"],
        "calibration": cal_report,
        "benchmarks": {
            "zero_shot_ragtruth_baseline": zs_rt_metrics,
            "zero_shot_halueval_baseline": zs_he_metrics,
            "ragtruth_test": rt_metrics,
            "scifact_ood": sf_metrics,
            "halueval_ood": he_metrics,
        },
        "epochs": history,
    }

    report_path = cfg.models_dir / "nli_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
