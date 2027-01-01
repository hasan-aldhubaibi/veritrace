"""Model #2: Native PyTorch 3-class Local Neural NLI Hallucination Verifier (4GB VRAM safe)."""

from __future__ import annotations

import gc
import json
import math
import os
import random

os.environ.setdefault("TRANSFORMERS_NO_KERNELS", "1")
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import Settings, get_settings
from app.services.local_nli import extract_evidence_window

BASE_NLI_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LABEL_NAMES = ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
ID2LABEL = {i: name for i, name in enumerate(LABEL_NAMES)}
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device() -> str:
    if torch.cuda.is_available():
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes / (1024**3) >= 0.8:
                return "cuda"
        except Exception:  # noqa: BLE001
            pass
    return "cpu"


@torch.inference_mode()
def _evaluate_nli(
    model: nn.Module,
    tokenizer: Any,
    val_data: list[dict[str, Any]],
    criterion: nn.Module,
    device: str,
    batch_size: int = 16,
    max_length: int = 384,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    y_true: list[int] = []
    y_pred: list[int] = []

    for start in range(0, len(val_data), batch_size):
        batch = val_data[start : start + batch_size]
        claims = [b["claim"] for b in batch]
        evidences = [extract_evidence_window(b["evidence_chunk"], b["claim"]) for b in batch]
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
        outputs = model(**enc)
        loss = criterion(outputs.logits, labels)
        losses.append(float(loss.item()))

        preds = torch.argmax(outputs.logits, dim=-1).detach().cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(labels.detach().cpu().tolist())

    acc = float(accuracy_score(y_true, y_pred)) if y_true else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if y_true else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    prec, rec, f1_per, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )

    per_class = {
        LABEL_NAMES[i]: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_per[i]), 4),
            "support": int(sup[i]),
        }
        for i in range(3)
    }

    return {
        "val_loss": round(float(np.mean(losses)) if losses else 0.0, 4),
        "val_accuracy": round(acc, 4),
        "val_macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def train_nli_auditor_model(
    settings: Settings | None = None,
    *,
    epochs: int = 8,
    batch_size: int = 4,
    grad_accum_steps: int = 2,
    learning_rate: float = 4e-5,
    max_length: int = 512,
    seed: int = 42,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Fine-tune cross-encoder/ms-marco-MiniLM-L-6-v2 with a 3-class NLI hallucination head."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    _set_seed(seed)

    nli_path = cfg.training_data_dir / "nli_claims.json"
    if not nli_path.exists():
        raise FileNotFoundError(f"NLI dataset not found: {nli_path}. Run dataset_builder first.")

    rows: list[dict[str, Any]] = json.loads(nli_path.read_text(encoding="utf-8"))
    train_data = [r for r in rows if r["split"] == "train"]
    val_data = [r for r in rows if r["split"] == "val"]

    device = _select_device()
    use_amp = device == "cuda"
    t_start = time.perf_counter()

    try:
        tokenizer = AutoTokenizer.from_pretrained(BASE_NLI_MODEL_NAME, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_NLI_MODEL_NAME,
            num_labels=3,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            ignore_mismatched_sizes=True,
            local_files_only=True,
        )
    except Exception:  # noqa: BLE001
        tokenizer = AutoTokenizer.from_pretrained(BASE_NLI_MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_NLI_MODEL_NAME,
            num_labels=3,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            ignore_mismatched_sizes=True,
        )
    model.to(device)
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

    # Inverse-frequency class weights for balanced 3-class hallucination detection
    counts = Counter(int(r["label"]) for r in train_data)
    total_train = max(1, len(train_data))
    weights = [total_train / (3.0 * max(1, counts.get(c, 1))) for c in range(3)]
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Differential LR: faster adaptation for freshly initialized 3-class head
    head_params = [p for n, p in model.named_parameters() if "classifier" in n]
    body_params = [p for n, p in model.named_parameters() if "classifier" not in n]
    optimizer = torch.optim.AdamW(
        [
            {"params": body_params, "lr": learning_rate, "weight_decay": 0.01},
            {"params": head_params, "lr": learning_rate * 8.0, "weight_decay": 0.01},
        ]
    )
    micro_steps_per_epoch = max(1, math.ceil(len(train_data) / batch_size))
    opt_steps_per_epoch = max(1, math.ceil(micro_steps_per_epoch / max(1, grad_accum_steps)))
    total_steps = opt_steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * 0.12))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_dir: Path = cfg.nli_model_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_eval: dict[str, Any] | None = None
    best_score = (-1.0, -1.0, -999.0)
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
        batch_losses: list[float] = []

        optimizer.zero_grad(set_to_none=True)
        for step_idx, start in enumerate(range(0, len(shuffled), batch_size)):
            if cancel_event and cancel_event.is_set():
                cancelled = True
                break
            batch = shuffled[start : start + batch_size]
            claims = [b["claim"] for b in batch]
            evidences = [extract_evidence_window(b["evidence_chunk"], b["claim"]) for b in batch]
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

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                outputs = model(**enc)
                raw_loss = criterion(outputs.logits, labels)
                loss = raw_loss / float(max(1, grad_accum_steps))

            scaler.scale(loss).backward()
            batch_losses.append(float(raw_loss.item()))

            is_step = ((step_idx + 1) % max(1, grad_accum_steps) == 0) or (
                start + batch_size >= len(shuffled)
            )
            if is_step:
                prev_scale = scaler.get_scale()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if not use_amp or scaler.get_scale() >= prev_scale:
                    scheduler.step()

        if cancelled:
            break

        eval_metrics = _evaluate_nli(model, tokenizer, val_data, criterion, device, batch_size=8, max_length=max_length)
        mean_train_loss = round(float(np.mean(batch_losses)) if batch_losses else 0.0, 4)

        ep_row = {
            "epoch": epoch,
            "train_loss": mean_train_loss,
            "val_loss": eval_metrics["val_loss"],
            "val_accuracy": eval_metrics["val_accuracy"],
            "val_macro_f1": eval_metrics["val_macro_f1"],
        }
        history.append(ep_row)

        cand_score = (
            eval_metrics["val_macro_f1"],
            eval_metrics["val_accuracy"],
            -eval_metrics["val_loss"],
        )
        if cand_score >= best_score:
            best_score = cand_score
            best_eval = eval_metrics
            best_epoch = epoch
            model.save_pretrained(str(save_dir))
            tokenizer.save_pretrained(str(save_dir))

        if progress_callback:
            progress_callback({"model": "nli", "event": "epoch", "data": ep_row})

    duration_s = round(time.perf_counter() - t_start, 2)
    final_eval = best_eval or {
        "val_loss": 0.0,
        "val_accuracy": 0.0,
        "val_macro_f1": 0.0,
        "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        "per_class": {},
    }

    report = {
        "model_name": "veritrace-nli-auditor",
        "base_model": BASE_NLI_MODEL_NAME,
        "loss_function": "Class-Weighted CrossEntropyLoss (3-class NLI head)",
        "labels": LABEL_NAMES,
        "device": device,
        "fp16_amp": use_amp,
        "batch_size": batch_size * max(1, grad_accum_steps),
        "micro_batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "training_time_s": duration_s,
        "cancelled": cancelled,
        "saved_path": str(save_dir),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "best_accuracy": final_eval["val_accuracy"],
        "best_macro_f1": final_eval["val_macro_f1"],
        "best_val_loss": final_eval["val_loss"],
        "confusion_matrix": final_eval["confusion_matrix"],
        "per_class": final_eval["per_class"],
        "epochs": history,
    }

    report_path = cfg.models_dir / "nli_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    del model, tokenizer, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return report
