"""Model #1: Native PyTorch contrastive fine-tuning of BAAI/bge-small-en-v1.5 (4GB VRAM safe)."""

from __future__ import annotations

import gc
import json
import math
import os
import random

os.environ.setdefault("TRANSFORMERS_NO_KERNELS", "1")
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from app.config import Settings, get_settings
from app.services.chunker import chunk_semantic, parse_document_bytes

BASE_EMBEDDER_NAME = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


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


def _load_full_corpus_passages(settings: Settings) -> tuple[list[str], list[str]]:
    """Return (chunk_ids, context_texts) matching dataset_builder deterministic chunking."""
    files = sorted(
        p for p in settings.corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
    )
    chunk_ids: list[str] = []
    texts: list[str] = []
    for idx, fp in enumerate(files):
        parsed = parse_document_bytes(fp.name, fp.read_bytes())
        for ch in chunk_semantic(parsed, doc_id=f"corpus_{idx:02d}", filename=fp.name):
            chunk_ids.append(ch.chunk_id)
            texts.append(ch.context_text)
    return chunk_ids, texts


def _move_features(features: dict[str, Any], device: str) -> dict[str, Any]:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in features.items()}


def _encode_differentiable(
    model: SentenceTransformer,
    texts: list[str],
    device: str,
    max_length: int,
) -> torch.Tensor:
    """Differentiable forward pass through SentenceTransformer returning L2-normalized vectors."""
    features = (
        model.preprocess(texts)
        if hasattr(model, "preprocess")
        else model.tokenize(texts)
    )
    for key in ("input_ids", "attention_mask", "token_type_ids"):
        if key in features and isinstance(features[key], torch.Tensor):
            features[key] = features[key][:, :max_length]
    features = _move_features(features, device)
    emb = model(features)["sentence_embedding"]
    return F.normalize(emb, p=2, dim=-1)


@torch.inference_mode()
def _evaluate_retrieval(
    model: SentenceTransformer,
    val_triplets: list[dict[str, Any]],
    corpus_ids: list[str],
    corpus_texts: list[str],
    device: str,
    temperature: float = 20.0,
) -> dict[str, float]:
    """Compute validation MultipleNegatives loss + full-corpus Recall@5, MRR@5, NDCG@5."""
    model.eval()
    doc_emb = model.encode(
        corpus_texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_tensor=True,
        device=device,
    )
    queries = [f"{BGE_QUERY_PREFIX}{t['query']}" for t in val_triplets]
    q_emb = model.encode(
        queries,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_tensor=True,
        device=device,
    )

    id_to_idx = {cid: i for i, cid in enumerate(corpus_ids)}
    sim_matrix = torch.matmul(q_emb, doc_emb.T)

    # Validation contrastive loss against full corpus pool
    targets_list: list[int] = []
    valid_rows: list[int] = []
    for row_i, t in enumerate(val_triplets):
        pos_idx = id_to_idx.get(t["positive_chunk_id"])
        if pos_idx is not None:
            valid_rows.append(row_i)
            targets_list.append(pos_idx)

    val_loss = 0.0
    if valid_rows:
        idx_tensor = torch.tensor(valid_rows, device=device)
        target_tensor = torch.tensor(targets_list, device=device)
        val_loss = float(F.cross_entropy(sim_matrix[idx_tensor] * temperature, target_tensor).item())

    # Full-corpus ranking metrics @1 and @5
    ranks_top5: list[float] = []
    recalls_at_1: list[float] = []
    recalls_at_5: list[float] = []
    ndcgs_at_5: list[float] = []

    sim_cpu = sim_matrix.detach().cpu().numpy()
    for row_i, t in enumerate(val_triplets):
        pos_id = t["positive_chunk_id"]
        if pos_id not in id_to_idx:
            continue
        pos_idx = id_to_idx[pos_id]
        ranked = np.argsort(-sim_cpu[row_i])
        top5 = ranked[:5].tolist()
        recalls_at_1.append(1.0 if ranked[0] == pos_idx else 0.0)
        if pos_idx in top5:
            rank_1based = top5.index(pos_idx) + 1
            recalls_at_5.append(1.0)
            ranks_top5.append(1.0 / rank_1based)
            ndcgs_at_5.append(1.0 / math.log2(rank_1based + 1))
        else:
            recalls_at_5.append(0.0)
            ranks_top5.append(0.0)
            ndcgs_at_5.append(0.0)

    return {
        "val_loss": round(val_loss, 4),
        "recall_at_1": round(float(np.mean(recalls_at_1)) if recalls_at_1 else 0.0, 4),
        "recall_at_5": round(float(np.mean(recalls_at_5)) if recalls_at_5 else 0.0, 4),
        "mrr_at_5": round(float(np.mean(ranks_top5)) if ranks_top5 else 0.0, 4),
        "ndcg_at_5": round(float(np.mean(ndcgs_at_5)) if ndcgs_at_5 else 0.0, 4),
    }


def train_embedder_model(
    settings: Settings | None = None,
    *,
    epochs: int = 5,
    batch_size: int = 4,
    grad_accum_steps: int = 2,
    learning_rate: float = 2.5e-5,
    max_length: int = 256,
    seed: int = 42,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Fine-tune BAAI/bge-small-en-v1.5 with hard-negative MultipleNegativesRankingLoss."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    _set_seed(seed)

    triplets_path = cfg.training_data_dir / "retrieval_triplets.json"
    if not triplets_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {triplets_path}. Run dataset_builder first.")

    triplets: list[dict[str, Any]] = json.loads(triplets_path.read_text(encoding="utf-8"))
    train_data = [t for t in triplets if t["split"] == "train"]
    val_data = [t for t in triplets if t["split"] == "val"]
    corpus_ids, corpus_texts = _load_full_corpus_passages(cfg)

    device = _select_device()
    use_amp = device == "cuda"
    t_start = time.perf_counter()

    try:
        model = SentenceTransformer(BASE_EMBEDDER_NAME, device=device, local_files_only=True)
    except Exception:  # noqa: BLE001
        model = SentenceTransformer(BASE_EMBEDDER_NAME, device=device)

    model.max_seq_length = max_length
    try:
        # Avoid transformers 5.x attempting remote kernel hub fetch on model.train()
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
    temperature = 20.0

    # Epoch 0: Base model baseline evaluation before any gradient updates
    base_metrics = _evaluate_retrieval(model, val_data, corpus_ids, corpus_texts, device, temperature)
    history: list[dict[str, Any]] = [
        {
            "epoch": 0,
            "train_loss": base_metrics["val_loss"],
            **base_metrics,
        }
    ]
    if progress_callback:
        progress_callback({"model": "embedder", "event": "epoch", "data": history[0]})

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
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

    best_score = (base_metrics["mrr_at_5"], base_metrics["recall_at_5"], -base_metrics["val_loss"])
    best_metrics = dict(base_metrics)
    best_epoch = 0
    save_dir: Path = cfg.finetuned_embedder_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(save_dir))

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
            queries = [f"{BGE_QUERY_PREFIX}{item['query']}" for item in batch]
            positives = [item["positive_chunk"] for item in batch]
            negatives = [item["hard_negative_chunk"] for item in batch]

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                q_emb = _encode_differentiable(model, queries, device, max_length)
                p_emb = _encode_differentiable(model, positives, device, max_length)
                n_emb = _encode_differentiable(model, negatives, device, max_length)
                cand_emb = torch.cat([p_emb, n_emb], dim=0)
                logits = torch.matmul(q_emb, cand_emb.T) * temperature
                labels = torch.arange(len(batch), device=device)
                raw_loss = F.cross_entropy(logits, labels)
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

        val_metrics = _evaluate_retrieval(model, val_data, corpus_ids, corpus_texts, device, temperature)
        mean_train_loss = round(float(np.mean(batch_losses)) if batch_losses else 0.0, 4)
        ep_row = {
            "epoch": epoch,
            "train_loss": mean_train_loss,
            **val_metrics,
        }
        history.append(ep_row)

        cand_score = (val_metrics["mrr_at_5"], val_metrics["recall_at_5"], -val_metrics["val_loss"])
        if cand_score >= best_score:
            best_score = cand_score
            best_metrics = dict(val_metrics)
            best_epoch = epoch
            model.save(str(save_dir))

        if progress_callback:
            progress_callback({"model": "embedder", "event": "epoch", "data": ep_row})

    duration_s = round(time.perf_counter() - t_start, 2)
    report = {
        "model_name": "veritrace-bge-finetuned",
        "base_model": BASE_EMBEDDER_NAME,
        "loss_function": "MultipleNegativesRankingLoss (in-batch + hard negatives, scale=20.0)",
        "device": device,
        "fp16_amp": use_amp,
        "batch_size": batch_size * max(1, grad_accum_steps),
        "micro_batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs_completed": len(history) - 1,
        "best_epoch": best_epoch,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "corpus_pool_size": len(corpus_texts),
        "training_time_s": duration_s,
        "cancelled": cancelled,
        "saved_path": str(save_dir),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_metrics": base_metrics,
        "finetuned_metrics": best_metrics,
        "lift": {
            "recall_at_1": round(best_metrics["recall_at_1"] - base_metrics["recall_at_1"], 4),
            "recall_at_5": round(best_metrics["recall_at_5"] - base_metrics["recall_at_5"], 4),
            "mrr_at_5": round(best_metrics["mrr_at_5"] - base_metrics["mrr_at_5"], 4),
            "ndcg_at_5": round(best_metrics["ndcg_at_5"] - base_metrics["ndcg_at_5"], 4),
            "val_loss_delta": round(best_metrics["val_loss"] - base_metrics["val_loss"], 4),
        },
        "epochs": history,
    }

    report_path = cfg.models_dir / "embedder_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Release VRAM cleanly before the next sequential training job
    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return report
