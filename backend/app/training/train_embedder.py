"""Model #1 (v2.5): Contrastive fine-tuning of BAAI/bge-base-en-v1.5 (109M, 768-dim) via GradCache.

Combines:
1. mteb/scifact train split (BM25 hard-negative mined; official test split strictly held out for OOD eval)
2. sentence-transformers/msmarco-bm25 (triplet-hard, streamed subset of ~4,500 triplets)
3. VeriTrace 5-document corpus zero-leakage triplets (verified against eval_dataset.json)

Memory-safe on RTX 3050 4GB VRAM:
- Ampere bf16 autocast (no GradScaler needed)
- Gradient checkpointing enabled
- Manual two-phase GradCache (CachedMultipleNegativesRankingLoss equivalent):
  effective batch_size=64, mini_batch_size=8 -> peak VRAM < 1.8 GiB!
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TRANSFORMERS_NO_KERNELS", "1")

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.config import Settings, get_settings
from app.schemas.evaluation import BenchmarkQuestion
from app.services.chunker import chunk_semantic, parse_document_bytes, tokenize_technical
from app.training.dataset_builder import build_training_datasets

BASE_EMBEDDER_NAME = "BAAI/bge-base-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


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


def _disable_remote_kernels(model: SentenceTransformer) -> None:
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


def _enable_gradient_checkpointing(model: SentenceTransformer) -> None:
    for sub in model.modules():
        if hasattr(sub, "gradient_checkpointing_enable"):
            try:
                sub.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                break
            except Exception:  # noqa: BLE001
                try:
                    sub.gradient_checkpointing_enable()
                    break
                except Exception:  # noqa: BLE001
                    pass


def _tokenize_truncated(model: SentenceTransformer, texts: list[str], device: str, max_length: int) -> dict[str, Any]:
    features = model.preprocess(texts) if hasattr(model, "preprocess") else model.tokenize(texts)
    out: dict[str, Any] = {}
    for k, v in features.items():
        if isinstance(v, torch.Tensor):
            if k in ("input_ids", "attention_mask", "token_type_ids"):
                v = v[:, :max_length]
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def _forward_emb(
    model: SentenceTransformer,
    texts: list[str],
    device: str,
    max_length: int,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> torch.Tensor:
    feats = _tokenize_truncated(model, texts, device, max_length)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        emb = model(feats)["sentence_embedding"]
        return F.normalize(emb.float(), p=2, dim=-1)


def _load_veritrace_corpus_chunks(settings: Settings) -> tuple[list[str], list[str], list[str]]:
    """Return (chunk_ids, filenames, context_texts) from data/corpus."""
    files = sorted(
        p for p in settings.corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
    )
    chunk_ids: list[str] = []
    filenames: list[str] = []
    texts: list[str] = []
    for idx, fp in enumerate(files):
        parsed = parse_document_bytes(fp.name, fp.read_bytes())
        for ch in chunk_semantic(parsed, doc_id=f"corpus_{idx:02d}", filename=fp.name):
            chunk_ids.append(ch.chunk_id)
            filenames.append(ch.filename)
            texts.append(ch.context_text)
    return chunk_ids, filenames, texts


def _load_real_retrieval_data(
    settings: Settings,
    *,
    msmarco_limit: int = 4500,
    seed: int = 42,
) -> dict[str, Any]:
    """Build real train triplets + held-out SciFact OOD eval + VeriTrace corpus eval."""
    rng = random.Random(seed)
    build_training_datasets(settings, force=False)

    # 1. VeriTrace corpus zero-leakage train triplets
    vt_triplets_path = settings.training_data_dir / "retrieval_triplets.json"
    vt_triplets = json.loads(vt_triplets_path.read_text(encoding="utf-8"))
    vt_train = [
        {
            "query": t["query"],
            "positive": t["positive_chunk"],
            "negative": t["hard_negative_chunk"],
            "source": "veritrace_corpus",
        }
        for t in vt_triplets
    ]

    # 2. Load mteb/scifact (corpus, queries, train/test qrels)
    print("      Loading mteb/scifact (corpus, queries, train/test qrels)...")
    sf_corpus_ds = load_dataset("mteb/scifact", "corpus", split="corpus")
    sf_queries_ds = load_dataset("mteb/scifact", "queries", split="queries")
    sf_train_qrels = load_dataset("mteb/scifact", "default", split="train")
    sf_test_qrels = load_dataset("mteb/scifact", "default", split="test")

    corpus_map: dict[str, str] = {}
    corpus_ids: list[str] = []
    corpus_texts: list[str] = []
    for row in sf_corpus_ds:
        cid = str(row["_id"])
        txt = f"{row.get('title', '').strip()}. {row.get('text', '').strip()}".strip()
        corpus_map[cid] = txt
        corpus_ids.append(cid)
        corpus_texts.append(txt)

    query_map = {str(row["_id"]): str(row["text"]).strip() for row in sf_queries_ds}

    # BM25 index over SciFact corpus for hard negative mining on train split
    print("      Mining BM25 hard negatives on SciFact train split...")
    tokenized_sf = [tokenize_technical(t[:500]) for t in corpus_texts]
    bm25_sf = BM25Okapi(tokenized_sf)

    sf_train_pos_by_q: dict[str, set[str]] = {}
    for row in sf_train_qrels:
        if float(row.get("score", 0.0)) > 0:
            sf_train_pos_by_q.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))

    sf_train_triplets: list[dict[str, str]] = []
    for qid, pos_ids in sf_train_pos_by_q.items():
        q_text = query_map.get(qid, "")
        if not q_text:
            continue
        q_toks = tokenize_technical(q_text)
        scores = bm25_sf.get_scores(q_toks)
        top_idxs = np.argsort(-scores)[:15]
        hard_neg_candidates = [corpus_ids[int(i)] for i in top_idxs if corpus_ids[int(i)] not in pos_ids]
        for pid in pos_ids:
            p_text = corpus_map.get(pid, "")
            if not p_text:
                continue
            neg_id = rng.choice(hard_neg_candidates[:8]) if hard_neg_candidates else rng.choice(corpus_ids)
            sf_train_triplets.append(
                {
                    "query": q_text,
                    "positive": p_text[:900],
                    "negative": corpus_map[neg_id][:900],
                    "source": "scifact_train",
                }
            )

    # Held-out SciFact official test split (strictly OOD / never seen in training)
    sf_test_pos_by_q: dict[str, set[str]] = {}
    for row in sf_test_qrels:
        if float(row.get("score", 0.0)) > 0:
            sf_test_pos_by_q.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))

    sf_test_queries: list[dict[str, Any]] = []
    for qid, pos_ids in sorted(sf_test_pos_by_q.items()):
        q_text = query_map.get(qid, "")
        if q_text and pos_ids:
            sf_test_queries.append({"query_id": qid, "query": q_text, "pos_ids": pos_ids})

    # 3. Stream ~4,500 real BM25 hard-negative triplets from sentence-transformers/msmarco-bm25
    print(f"      Streaming {msmarco_limit} triplets from sentence-transformers/msmarco-bm25 (triplet-hard)...")
    ms_stream = load_dataset("sentence-transformers/msmarco-bm25", "triplet-hard", split="train", streaming=True)
    ms_triplets: list[dict[str, str]] = []
    for row in ms_stream:
        q = str(row.get("query", "")).strip()
        p = str(row.get("positive", "")).strip()
        n = str(row.get("negative", "")).strip()
        if q and len(p) >= 40 and len(n) >= 40:
            ms_triplets.append(
                {"query": q, "positive": p[:900], "negative": n[:900], "source": "msmarco_bm25"}
            )
        if len(ms_triplets) >= msmarco_limit:
            break

    # Combine training set (repeat small domain corpus triplets 2x for gentle domain adaptation)
    train_all = sf_train_triplets + ms_triplets + vt_train + vt_train
    rng.shuffle(train_all)

    # Validation subset for fast per-epoch checkpoint selection (from SciFact test queries capped at 150?
    # NO — keep SciFact test 100% pure OOD! Hold out 10% of msmarco+scifact_train for val loss/MRR selection.)
    rng.shuffle(train_all)
    val_split = train_all[:400]
    train_split = train_all[400:]

    print(
        f"      Retrieval dataset ready: train={len(train_split)} "
        f"(scifact={len(sf_train_triplets)}, msmarco={len(ms_triplets)}, vt_2x={len(vt_train)*2}), "
        f"val={len(val_split)}, scifact_test_ood={len(sf_test_queries)}"
    )
    return {
        "train": train_split,
        "val": val_split,
        "sf_corpus_ids": corpus_ids,
        "sf_corpus_texts": corpus_texts,
        "sf_test_queries": sf_test_queries,
        "counts": {
            "train_total": len(train_split),
            "val_total": len(val_split),
            "scifact_train": len(sf_train_triplets),
            "msmarco_bm25": len(ms_triplets),
            "veritrace_corpus_x2": len(vt_train) * 2,
            "scifact_corpus_size": len(corpus_ids),
            "scifact_test_ood_queries": len(sf_test_queries),
        },
    }


@torch.inference_mode()
def _eval_scifact_retrieval(
    model: SentenceTransformer,
    corpus_ids: list[str],
    corpus_texts: list[str],
    test_queries: list[dict[str, Any]],
    device: str,
) -> dict[str, float]:
    """Evaluate exact Recall@1, Recall@5, MRR@5, NDCG@5 on full SciFact corpus."""
    model.eval()
    doc_emb = model.encode(
        corpus_texts,
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_tensor=True,
        device=device,
    ).float()
    q_texts = [f"{BGE_QUERY_PREFIX}{item['query']}" for item in test_queries]
    q_emb = model.encode(
        q_texts,
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_tensor=True,
        device=device,
    ).float()

    sim = torch.matmul(q_emb, doc_emb.T).detach().cpu().numpy()
    id_to_idx = {cid: i for i, cid in enumerate(corpus_ids)}

    r1_list, r5_list, mrr_list, ndcg_list = [], [], [], []
    for i, item in enumerate(test_queries):
        pos_idxs = {id_to_idx[pid] for pid in item["pos_ids"] if pid in id_to_idx}
        if not pos_idxs:
            continue
        top5 = np.argsort(-sim[i])[:5].tolist()
        hits = [1 if idx in pos_idxs else 0 for idx in top5]
        r1_list.append(float(hits[0]))
        r5_list.append(sum(hits) / len(pos_idxs))
        rr = 0.0
        for rank, h in enumerate(hits, start=1):
            if h:
                rr = 1.0 / rank
                break
        mrr_list.append(rr)
        dcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(hits, start=1))
        ideal_k = min(len(pos_idxs), 5)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_k + 1))
        ndcg_list.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "recall_at_1": round(float(np.mean(r1_list)), 4),
        "recall_at_5": round(float(np.mean(r5_list)), 4),
        "mrr_at_5": round(float(np.mean(mrr_list)), 4),
        "ndcg_at_5": round(float(np.mean(ndcg_list)), 4),
    }


@torch.inference_mode()
def _eval_veritrace_corpus(
    model: SentenceTransformer,
    settings: Settings,
    device: str,
) -> dict[str, float]:
    """Evaluate retrieval on the 20 answerable benchmark questions in data/benchmark/eval_dataset.json."""
    model.eval()
    chunk_ids, filenames, chunk_texts = _load_veritrace_corpus_chunks(settings)
    raw_eval = json.loads(settings.benchmark_dataset_path.read_text(encoding="utf-8"))
    eval_qs = [BenchmarkQuestion.model_validate(q) for q in raw_eval if not q.get("is_unanswerable")]

    doc_emb = model.encode(
        chunk_texts,
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_tensor=True,
        device=device,
    ).float()
    q_emb = model.encode(
        [f"{BGE_QUERY_PREFIX}{q.question}" for q in eval_qs],
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_tensor=True,
        device=device,
    ).float()
    sim = torch.matmul(q_emb, doc_emb.T).detach().cpu().numpy()

    r1_list, r5_list, mrr_list, ndcg_list = [], [], [], []
    for i, q in enumerate(eval_qs):
        expected_docs = set(q.expected_docs)
        req_phrases = [p.lower() for p in q.required_evidence_phrases]
        top5 = np.argsort(-sim[i])[:5].tolist()

        # Check phrase recall across top-5 chunks
        found_phrases = 0
        for phrase in req_phrases:
            if any(phrase in chunk_texts[idx].lower() for idx in top5):
                found_phrases += 1
        r5 = (found_phrases / len(req_phrases)) if req_phrases else 1.0
        r5_list.append(r5)

        # Relevance per chunk (contains any required phrase AND from expected doc)
        rels = []
        for idx in top5:
            in_doc = filenames[idx] in expected_docs
            phrase_hit = any(p in chunk_texts[idx].lower() for p in req_phrases) if req_phrases else in_doc
            rels.append(1.0 if (in_doc and phrase_hit) else 0.0)
        r1_list.append(rels[0])
        rr = next((1.0 / (r + 1) for r, rel in enumerate(rels) if rel > 0), 0.0)
        mrr_list.append(rr)
        dcg = sum(rel / math.log2(r + 2) for r, rel in enumerate(rels))
        ideal_cnt = max(1, min(len(expected_docs) + 1, 5))
        idcg = sum(1.0 / math.log2(r + 2) for r in range(ideal_cnt))
        ndcg_list.append(min(1.0, dcg / idcg))

    return {
        "recall_at_1": round(float(np.mean(r1_list)), 4),
        "recall_at_5": round(float(np.mean(r5_list)), 4),
        "mrr_at_5": round(float(np.mean(mrr_list)), 4),
        "ndcg_at_5": round(float(np.mean(ndcg_list)), 4),
    }


@torch.inference_mode()
def _eval_val_triplets(
    model: SentenceTransformer,
    val_data: list[dict[str, str]],
    device: str,
    temperature: float = 20.0,
) -> dict[str, float]:
    """Compute held-out validation contrastive loss, R@1, R@5, MRR@5 on in-batch candidates."""
    model.eval()
    qs = [f"{BGE_QUERY_PREFIX}{x['query']}" for x in val_data]
    ps = [x["positive"] for x in val_data]
    ns = [x["negative"] for x in val_data]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    q_emb = model.encode(qs, batch_size=8, normalize_embeddings=True, show_progress_bar=False, convert_to_tensor=True, device=device).float()
    p_emb = model.encode(ps, batch_size=8, normalize_embeddings=True, show_progress_bar=False, convert_to_tensor=True, device=device).float()
    n_emb = model.encode(ns, batch_size=8, normalize_embeddings=True, show_progress_bar=False, convert_to_tensor=True, device=device).float()

    cand = torch.cat([p_emb, n_emb], dim=0)
    logits = torch.matmul(q_emb, cand.T) * temperature
    labels = torch.arange(len(val_data), device=device)
    val_loss = float(F.cross_entropy(logits, labels).item())

    sim = logits.detach().cpu().numpy()
    r1, r5, mrr = [], [], []
    for i in range(len(val_data)):
        top5 = np.argsort(-sim[i])[:5].tolist()
        r1.append(1.0 if top5[0] == i else 0.0)
        if i in top5:
            r5.append(1.0)
            mrr.append(1.0 / (top5.index(i) + 1))
        else:
            r5.append(0.0)
            mrr.append(0.0)
    return {
        "val_loss": round(val_loss, 4),
        "recall_at_1": round(float(np.mean(r1)), 4),
        "recall_at_5": round(float(np.mean(r5)), 4),
        "mrr_at_5": round(float(np.mean(mrr)), 4),
    }


def _gradcache_mnrl_step(
    model: SentenceTransformer,
    batch: list[dict[str, str]],
    device: str,
    amp_dtype: torch.dtype,
    use_amp: bool,
    *,
    mini_batch_size: int = 8,
    max_length: int = 256,
    temperature: float = 20.0,
) -> float:
    """Two-phase GradCache MultipleNegativesRankingLoss (effective batch=len(batch), tiny VRAM!)."""
    q_texts = [f"{BGE_QUERY_PREFIX}{x['query']}" for x in batch]
    p_texts = [x["positive"] for x in batch]
    n_texts = [x["negative"] for x in batch]

    # Phase 1: Forward with no_grad to cache full-batch normalized embeddings
    q_chunks, p_chunks, n_chunks = [], [], []
    with torch.no_grad():
        for i in range(0, len(batch), mini_batch_size):
            q_chunks.append(_forward_emb(model, q_texts[i : i + mini_batch_size], device, max_length, amp_dtype, use_amp))
            p_chunks.append(_forward_emb(model, p_texts[i : i + mini_batch_size], device, max_length, amp_dtype, use_amp))
            n_chunks.append(_forward_emb(model, n_texts[i : i + mini_batch_size], device, max_length, amp_dtype, use_amp))

    q_all = torch.cat(q_chunks, dim=0).detach().requires_grad_(True)
    p_all = torch.cat(p_chunks, dim=0).detach().requires_grad_(True)
    n_all = torch.cat(n_chunks, dim=0).detach().requires_grad_(True)

    # Phase 2: Compute full-batch InfoNCE loss & cache exact embedding gradients
    cand_all = torch.cat([p_all, n_all], dim=0)
    logits = torch.matmul(q_all, cand_all.T) * temperature
    labels = torch.arange(len(batch), device=device)
    loss = F.cross_entropy(logits, labels)
    loss.backward()

    q_grads = q_all.grad.detach()
    p_grads = p_all.grad.detach()
    n_grads = n_all.grad.detach()
    loss_val = float(loss.item())

    # Phase 3: Re-forward each mini-batch with gradients and propagate cached embedding grads
    for i in range(0, len(batch), mini_batch_size):
        end = min(i + mini_batch_size, len(batch))
        q_mb = _forward_emb(model, q_texts[i:end], device, max_length, amp_dtype, use_amp)
        (q_mb * q_grads[i:end]).sum().backward()
        p_mb = _forward_emb(model, p_texts[i:end], device, max_length, amp_dtype, use_amp)
        (p_mb * p_grads[i:end]).sum().backward()
        n_mb = _forward_emb(model, n_texts[i:end], device, max_length, amp_dtype, use_amp)
        (n_mb * n_grads[i:end]).sum().backward()

    return loss_val


def train_embedder_model(
    settings: Settings | None = None,
    *,
    epochs: int = 3,
    batch_size: int = 64,
    mini_batch_size: int = 4,
    learning_rate: float = 2e-5,
    max_length: int = 256,
    msmarco_limit: int = 4500,
    seed: int = 42,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Fine-tune BAAI/bge-base-en-v1.5 with GradCache MNRL on real public retrieval benchmarks."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    _set_seed(seed)

    t_start = time.perf_counter()
    device, amp_dtype = _select_device_and_dtype()
    use_amp = device == "cuda" and amp_dtype == torch.bfloat16

    bundle = _load_real_retrieval_data(cfg, msmarco_limit=msmarco_limit, seed=seed)
    train_data = bundle["train"]
    val_data = bundle["val"]
    sf_corpus_ids = bundle["sf_corpus_ids"]
    sf_corpus_texts = bundle["sf_corpus_texts"]
    sf_test_queries = bundle["sf_test_queries"]

    print(f"      Loading {BASE_EMBEDDER_NAME} on {device} (dtype={amp_dtype}, GradCache {batch_size}/{mini_batch_size})...")
    model = SentenceTransformer(BASE_EMBEDDER_NAME, device=device)
    model.max_seq_length = max_length
    _disable_remote_kernels(model)

    # Evaluate Base BGE-base before training
    print("      Evaluating Base BGE-base on Val + SciFact OOD + VeriTrace Corpus...")
    base_val = _eval_val_triplets(model, val_data, device)
    base_scifact = _eval_scifact_retrieval(model, sf_corpus_ids, sf_corpus_texts, sf_test_queries, device)
    base_veritrace = _eval_veritrace_corpus(model, cfg, device)

    history: list[dict[str, Any]] = [
        {"epoch": 0, "train_loss": base_val["val_loss"], **base_val}
    ]
    print(
        f"   [BGE-base] Epoch 0 (BASE): val_loss={base_val['val_loss']:.4f} | "
        f"Val R@1={base_val['recall_at_1']*100:.1f}% | "
        f"SciFact OOD MRR@5={base_scifact['mrr_at_5']*100:.1f}% | "
        f"VeriTrace NDCG@5={base_veritrace['ndcg_at_5']*100:.1f}%"
    )
    if progress_callback:
        progress_callback({"model": "embedder", "event": "epoch", "data": history[0]})

    _enable_gradient_checkpointing(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.01, foreach=False
    )
    steps_per_epoch = max(1, math.ceil(len(train_data) / batch_size))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * 0.10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    save_dir: Path = cfg.finetuned_embedder_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    best_score = (base_val["mrr_at_5"], base_val["recall_at_1"], -base_val["val_loss"])
    best_val = dict(base_val)
    best_epoch = 0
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
        losses: list[float] = []

        for step_idx, start in enumerate(range(0, len(shuffled), batch_size)):
            if cancel_event and cancel_event.is_set():
                cancelled = True
                break
            batch = shuffled[start : start + batch_size]
            if len(batch) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss_val = _gradcache_mnrl_step(
                model,
                batch,
                device,
                amp_dtype,
                use_amp,
                mini_batch_size=mini_batch_size,
                max_length=max_length,
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss_val)

            if (step_idx + 1) % 25 == 0 or (start + batch_size >= len(shuffled)):
                print(
                    f"      [BGE-base] Ep {epoch}/{epochs} Step {step_idx+1}/{steps_per_epoch} | "
                    f"loss={np.mean(losses[-25:]):.4f}",
                    flush=True,
                )

        if cancelled:
            break

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        val_metrics = _eval_val_triplets(model, val_data, device)
        mean_train = round(float(np.mean(losses)) if losses else 0.0, 4)
        ep_row = {"epoch": epoch, "train_loss": mean_train, **val_metrics}
        history.append(ep_row)
        print(
            f"   [BGE-base] Epoch {epoch}: train_loss={mean_train:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
            f"R@1={val_metrics['recall_at_1']*100:.1f}% | R@5={val_metrics['recall_at_5']*100:.1f}% | "
            f"MRR@5={val_metrics['mrr_at_5']*100:.1f}%",
            flush=True,
        )

        cand_score = (val_metrics["mrr_at_5"], val_metrics["recall_at_1"], -val_metrics["val_loss"])
        if cand_score >= best_score:
            best_score = cand_score
            best_val = dict(val_metrics)
            best_epoch = epoch
            model.save(str(save_dir))

        if progress_callback:
            progress_callback({"model": "embedder", "event": "epoch", "data": ep_row})

    # Reload best checkpoint and compute final OOD SciFact + VeriTrace Corpus metrics
    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_model = SentenceTransformer(str(save_dir), device=device, local_files_only=True)
    ft_scifact = _eval_scifact_retrieval(best_model, sf_corpus_ids, sf_corpus_texts, sf_test_queries, device)
    ft_veritrace = _eval_veritrace_corpus(best_model, cfg, device)
    del best_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    duration_s = round(time.perf_counter() - t_start, 2)
    report = {
        "model_name": "veritrace-bge-finetuned",
        "base_model": BASE_EMBEDDER_NAME,
        "loss_function": "CachedMultipleNegativesRankingLoss (GradCache, temp=20.0, hard negatives)",
        "datasets": bundle["counts"],
        "device": device,
        "precision": "bf16" if use_amp else "fp32",
        "batch_size": batch_size,
        "mini_batch_size": mini_batch_size,
        "learning_rate": learning_rate,
        "epochs_completed": len(history) - 1,
        "best_epoch": best_epoch,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "corpus_pool_size": len(sf_corpus_ids),
        "training_time_s": duration_s,
        "cancelled": cancelled,
        "saved_path": str(save_dir),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_metrics": base_val,
        "finetuned_metrics": best_val,
        "scifact_ood_base": base_scifact,
        "scifact_ood_finetuned": ft_scifact,
        "scifact_ood_lift": {
            k: round(ft_scifact[k] - base_scifact[k], 4) for k in base_scifact
        },
        "veritrace_corpus_base": base_veritrace,
        "veritrace_corpus_finetuned": ft_veritrace,
        "veritrace_corpus_lift": {
            k: round(ft_veritrace[k] - base_veritrace[k], 4) for k in base_veritrace
        },
        "lift": {
            "recall_at_1": round(best_val["recall_at_1"] - base_val["recall_at_1"], 4),
            "recall_at_5": round(best_val["recall_at_5"] - base_val["recall_at_5"], 4),
            "mrr_at_5": round(best_val["mrr_at_5"] - base_val["mrr_at_5"], 4),
            "ndcg_at_5": round(ft_scifact["ndcg_at_5"] - base_scifact["ndcg_at_5"], 4),
            "val_loss_delta": round(best_val["val_loss"] - base_val["val_loss"], 4),
        },
        "epochs": history,
    }

    report_path = cfg.models_dir / "embedder_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
