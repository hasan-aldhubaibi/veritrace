"""Hybrid Retriever: Dense (BGE-small), Sparse (BM25Okapi), RRF (k=60), and Cross-Encoder Reranker."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from app.schemas.documents import (
    Chunk,
    ChunkingStrategy,
    RetrievedChunk,
    RetrieverCompareEntry,
    RetrieverCompareResponse,
)
from app.schemas.pipeline import PipelineConfig
from app.services.chunker import tokenize_technical
from app.services.document_store import DocumentStore


def sigmoid(logit: float) -> float:
    """Numerically stable logistic sigmoid converting cross-encoder logits into [0.0, 1.0]."""
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


@dataclass(slots=True)
class RankedHit:
    """Single-signal retrieval hit (chunk_id + raw similarity/BM25 score)."""

    chunk_id: str
    score: float


@dataclass(slots=True)
class FusedCandidate:
    """Fused candidate retaining per-signal scores and 1-based ranks for glass-box UI."""

    chunk_id: str
    rrf_score: float
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None


def reciprocal_rank_fusion(
    dense_hits: list[RankedHit],
    bm25_hits: list[RankedHit],
    *,
    k: int = 60,
) -> list[FusedCandidate]:
    """Exact Reciprocal Rank Fusion (Cormack et al., 2009):

    RRF(d) = sum_{r in {dense, bm25}} 1 / (k + rank_r(d)), with 1-based ranks and k=60.
    """
    merged: dict[str, FusedCandidate] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        score_contrib = 1.0 / (k + rank)
        cand = merged.get(hit.chunk_id)
        if cand is None:
            merged[hit.chunk_id] = FusedCandidate(
                chunk_id=hit.chunk_id,
                rrf_score=score_contrib,
                dense_score=hit.score,
                dense_rank=rank,
            )
        else:
            cand.rrf_score += score_contrib
            cand.dense_score = hit.score
            cand.dense_rank = rank

    for rank, hit in enumerate(bm25_hits, start=1):
        score_contrib = 1.0 / (k + rank)
        cand = merged.get(hit.chunk_id)
        if cand is None:
            merged[hit.chunk_id] = FusedCandidate(
                chunk_id=hit.chunk_id,
                rrf_score=score_contrib,
                bm25_score=hit.score,
                bm25_rank=rank,
            )
        else:
            cand.rrf_score += score_contrib
            cand.bm25_score = hit.score
            cand.bm25_rank = rank

    return sorted(
        merged.values(),
        key=lambda c: (
            c.rrf_score,
            c.dense_score if c.dense_score is not None else -1.0,
            c.bm25_score if c.bm25_score is not None else -1.0,
        ),
        reverse=True,
    )


class HybridRetriever:
    """Executes Stage 2 (Dense + BM25 + RRF) and Stage 3 (Cross-Encoder Reranking)."""

    def __init__(self, store: DocumentStore) -> None:
        self.store = store

    def search_dense(
        self,
        query: str,
        *,
        strategy: ChunkingStrategy = "semantic",
        top_k: int = 20,
        embedding_source: str = "base",
    ) -> list[RankedHit]:
        """Dense cosine search via ChromaDB using base or fine-tuned BGE asymmetric embeddings."""
        use_ft = (
            embedding_source == "finetuned"
            and strategy == "semantic"
            and self.store.models.has_finetuned_embedder
        )
        if use_ft:
            self.store.ensure_finetuned_collection_indexed()
            collection = self.store.get_finetuned_collection()
            query_embedding = self.store.models.embed_query_finetuned(query)
        else:
            collection = self.store.get_collection(strategy)
            query_embedding = self.store.models.embed_query(query)

        total_items = collection.count()
        if total_items == 0:
            return []

        n_results = min(top_k, total_items)
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[RankedHit] = []
        for chunk_id, dist in zip(ids, distances):
            # Chroma cosine distance = 1 - cosine_similarity
            cosine_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append(RankedHit(chunk_id=str(chunk_id), score=cosine_sim))
        return hits

    def search_bm25(
        self,
        query: str,
        *,
        strategy: ChunkingStrategy = "semantic",
        top_k: int = 20,
    ) -> list[RankedHit]:
        """Sparse BM25Okapi search using technical tokenizer."""
        index_bundle = self.store.get_bm25_index(strategy)
        bm25 = index_bundle.get("bm25")
        chunk_ids: list[str] = index_bundle.get("chunk_ids", [])
        if bm25 is None or not chunk_ids:
            return []

        query_tokens = tokenize_technical(query)
        if not query_tokens:
            return []

        scores = bm25.get_scores(query_tokens)
        ranked_pairs = [
            (chunk_ids[i], float(scores[i]))
            for i in range(len(chunk_ids))
            if float(scores[i]) > 0.0
        ]
        ranked_pairs.sort(key=lambda x: x[1], reverse=True)
        return [RankedHit(chunk_id=cid, score=sc) for cid, sc in ranked_pairs[:top_k]]

    def _hydrate_candidates(
        self,
        candidates: list[FusedCandidate],
        matched_map: dict[str, list[str]] | None = None,
    ) -> list[RetrievedChunk]:
        chunk_map: dict[str, Chunk] = self.store.get_chunks_by_ids(
            [c.chunk_id for c in candidates]
        )
        retrieved: list[RetrievedChunk] = []
        for rank, cand in enumerate(candidates, start=1):
            chunk = chunk_map.get(cand.chunk_id)
            if chunk is None:
                continue
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    title=chunk.title,
                    section_heading=chunk.section_heading,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    rank=rank,
                    dense_score=round(cand.dense_score, 4) if cand.dense_score is not None else None,
                    dense_rank=cand.dense_rank,
                    bm25_score=round(cand.bm25_score, 4) if cand.bm25_score is not None else None,
                    bm25_rank=cand.bm25_rank,
                    rrf_score=round(cand.rrf_score, 6),
                    rrf_rank=rank,
                    rerank_score=None,
                    matched_sub_queries=matched_map.get(chunk.chunk_id, []) if matched_map else [],
                )
            )
        return retrieved

    def retrieve_candidates(
        self,
        sub_queries: list[str],
        config: PipelineConfig,
        *,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Stage 2: Execute dense (+ optional BM25 + RRF) across all sub-queries and merge."""
        aggregated: dict[str, FusedCandidate] = {}
        matched_sub_queries: dict[str, list[str]] = {}

        for sq in sub_queries:
            dense_hits = self.search_dense(
                sq,
                strategy=config.chunking_strategy,
                top_k=config.top_k_retrieve,
                embedding_source=config.embedding_source,
            )
            bm25_hits = (
                self.search_bm25(
                    sq, strategy=config.chunking_strategy, top_k=config.top_k_retrieve
                )
                if config.use_bm25
                else []
            )
            fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=rrf_k)

            for cand in fused[: config.top_k_retrieve]:
                matched_sub_queries.setdefault(cand.chunk_id, [])
                if sq not in matched_sub_queries[cand.chunk_id]:
                    matched_sub_queries[cand.chunk_id].append(sq)

                existing = aggregated.get(cand.chunk_id)
                if existing is None:
                    aggregated[cand.chunk_id] = FusedCandidate(
                        chunk_id=cand.chunk_id,
                        rrf_score=cand.rrf_score,
                        dense_score=cand.dense_score,
                        dense_rank=cand.dense_rank,
                        bm25_score=cand.bm25_score,
                        bm25_rank=cand.bm25_rank,
                    )
                else:
                    # Reward passages surfaced by multiple decomposed sub-queries
                    existing.rrf_score += cand.rrf_score
                    if cand.dense_score is not None and (
                        existing.dense_score is None or cand.dense_score > existing.dense_score
                    ):
                        existing.dense_score = cand.dense_score
                        existing.dense_rank = cand.dense_rank
                    if cand.bm25_score is not None and (
                        existing.bm25_score is None or cand.bm25_score > existing.bm25_score
                    ):
                        existing.bm25_score = cand.bm25_score
                        existing.bm25_rank = cand.bm25_rank

        ranked_all = sorted(
            aggregated.values(),
            key=lambda c: (
                c.rrf_score,
                c.dense_score if c.dense_score is not None else -1.0,
            ),
            reverse=True,
        )[: config.top_k_retrieve]

        return self._hydrate_candidates(ranked_all, matched_map=matched_sub_queries)

    def rerank_candidates(
        self,
        original_query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k_final: int = 5,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        """Stage 3: Cross-encoder reranking with sigmoid normalization into [0.0, 1.0]."""
        if not candidates:
            return []

        if not use_reranker:
            trimmed = [c.model_copy(deep=True) for c in candidates[:top_k_final]]
            for idx, item in enumerate(trimmed, start=1):
                item.rank = idx
            return trimmed

        # Include title & section context for optimal cross-encoder matching
        passages = [
            f"[{c.title} | {c.section_heading}]\n{c.text}"
            for c in candidates
        ]
        logits = self.store.models.rerank_logits(original_query, passages)

        scored: list[RetrievedChunk] = []
        for cand, logit in zip(candidates, logits):
            copy = cand.model_copy(deep=True)
            copy.rerank_score = round(sigmoid(logit), 4)
            scored.append(copy)

        scored.sort(
            key=lambda c: (
                c.rerank_score if c.rerank_score is not None else 0.0,
                c.rrf_score if c.rrf_score is not None else 0.0,
            ),
            reverse=True,
        )
        final = scored[:top_k_final]
        for idx, item in enumerate(final, start=1):
            item.rank = idx
        return final

    def compare_retrievers(
        self,
        query: str,
        *,
        strategy: ChunkingStrategy = "semantic",
        top_k: int = 8,
    ) -> RetrieverCompareResponse:
        """Side-by-side Dense vs BM25 vs Hybrid RRF vs Hybrid+Rerank for Retrieval Explorer."""
        pool_k = max(20, top_k)
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        dense_hits = self.search_dense(
            query, strategy=strategy, top_k=pool_k, embedding_source="base"
        )
        timings["dense_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        ft_available = strategy == "semantic" and self.store.models.has_finetuned_embedder
        ft_hits: list[RankedHit] = []
        if ft_available:
            t_ft = time.perf_counter()
            ft_hits = self.search_dense(
                query, strategy=strategy, top_k=pool_k, embedding_source="finetuned"
            )
            timings["finetuned_dense_ms"] = round((time.perf_counter() - t_ft) * 1000.0, 2)

        t1 = time.perf_counter()
        bm25_hits = self.search_bm25(query, strategy=strategy, top_k=pool_k)
        timings["bm25_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

        t2 = time.perf_counter()
        fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=60)
        timings["rrf_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

        dense_rank_map = {h.chunk_id: idx for idx, h in enumerate(dense_hits, start=1)}
        bm25_rank_map = {h.chunk_id: idx for idx, h in enumerate(bm25_hits, start=1)}

        dense_candidates = [
            FusedCandidate(
                chunk_id=h.chunk_id,
                rrf_score=1.0 / (60 + idx),
                dense_score=h.score,
                dense_rank=idx,
            )
            for idx, h in enumerate(dense_hits[:top_k], start=1)
        ]
        ft_candidates = [
            FusedCandidate(
                chunk_id=h.chunk_id,
                rrf_score=1.0 / (60 + idx),
                dense_score=h.score,
                dense_rank=idx,
            )
            for idx, h in enumerate(ft_hits[:top_k], start=1)
        ]
        bm25_candidates = [
            FusedCandidate(
                chunk_id=h.chunk_id,
                rrf_score=1.0 / (60 + idx),
                bm25_score=h.score,
                bm25_rank=idx,
            )
            for idx, h in enumerate(bm25_hits[:top_k], start=1)
        ]

        dense_hydrated = self._hydrate_candidates(dense_candidates)
        ft_hydrated = self._hydrate_candidates(ft_candidates)
        bm25_hydrated = self._hydrate_candidates(bm25_candidates)
        rrf_pool_hydrated = self._hydrate_candidates(fused[:pool_k])

        t3 = time.perf_counter()
        reranked_hydrated = self.rerank_candidates(
            query, rrf_pool_hydrated, top_k_final=top_k, use_reranker=True
        )
        timings["rerank_ms"] = round((time.perf_counter() - t3) * 1000.0, 2)

        def _wrap(chunks: list[RetrievedChunk]) -> list[RetrieverCompareEntry]:
            entries: list[RetrieverCompareEntry] = []
            for ch in chunks:
                d_rank = dense_rank_map.get(ch.chunk_id)
                b_rank = bm25_rank_map.get(ch.chunk_id)
                entries.append(
                    RetrieverCompareEntry(
                        chunk=ch,
                        rank_shift_vs_dense=(d_rank - ch.rank) if d_rank is not None else None,
                        rank_shift_vs_bm25=(b_rank - ch.rank) if b_rank is not None else None,
                    )
                )
            return entries

        return RetrieverCompareResponse(
            query=query,
            strategy=strategy,
            dense_only=_wrap(dense_hydrated),
            finetuned_dense=_wrap(ft_hydrated),
            finetuned_available=ft_available,
            bm25_only=_wrap(bm25_hydrated),
            hybrid_rrf=_wrap(rrf_pool_hydrated[:top_k]),
            hybrid_reranked=_wrap(reranked_hydrated),
            timings_ms=timings,
        )
