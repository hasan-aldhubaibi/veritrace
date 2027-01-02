"""End-to-end 7-stage VeriTrace Agentic RAG Orchestrator with live SSE TraceEvents."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from datetime import datetime, timezone

from app.schemas.documents import RetrievedChunk
from app.schemas.pipeline import (
    AuditReport,
    CragEvaluation,
    PipelineConfig,
    QueryPlan,
    QueryRequest,
    QueryResponse,
    SelfCorrectionDiffData,
    StageTrace,
    TokenUsage,
    TraceEvent,
)
from app.services.claim_auditor import ClaimAuditor
from app.services.crag_grader import CragGrader
from app.services.generator import AnswerGenerator, detect_abstention
from app.services.llm_client import GeminiClient, LLMCallMetrics
from app.services.local_nli import LocalNliVerifier
from app.services.query_planner import QueryPlanner
from app.services.retriever import HybridRetriever


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record_usage(usage: TokenUsage, metrics: LLMCallMetrics | None) -> None:
    if metrics is not None:
        usage.add(metrics.prompt_tokens, metrics.completion_tokens, metrics.total_tokens)


def _merge_reranked_chunks(
    primary: list[RetrievedChunk],
    secondary: list[RetrievedChunk],
    top_k_final: int,
) -> list[RetrievedChunk]:
    """Merge high-scoring chunks across initial and CRAG-rewritten retrieval passes."""
    by_id: dict[str, RetrievedChunk] = {}
    for ch in primary + secondary:
        existing = by_id.get(ch.chunk_id)
        if existing is None:
            by_id[ch.chunk_id] = ch.model_copy(deep=True)
        else:
            existing_score = existing.rerank_score if existing.rerank_score is not None else (existing.rrf_score or 0.0)
            cand_score = ch.rerank_score if ch.rerank_score is not None else (ch.rrf_score or 0.0)
            if cand_score > existing_score:
                by_id[ch.chunk_id] = ch.model_copy(deep=True)

    merged = sorted(
        by_id.values(),
        key=lambda c: (
            c.rerank_score if c.rerank_score is not None else -1.0,
            c.rrf_score if c.rrf_score is not None else 0.0,
        ),
        reverse=True,
    )[:top_k_final]

    for idx, ch in enumerate(merged, start=1):
        ch.rank = idx
    return merged


class VeriTraceOrchestrator:
    """Executes all 7 stages of VeriTrace while streaming real-time TraceEvents."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: GeminiClient,
        local_nli: LocalNliVerifier | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm_client
        self.planner = QueryPlanner(llm_client)
        self.crag = CragGrader(llm_client)
        self.generator = AnswerGenerator(llm_client)
        self.local_nli = local_nli or LocalNliVerifier()
        self.auditor = ClaimAuditor(llm_client, local_nli=self.local_nli)

    async def stream_query(
        self,
        request: QueryRequest,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncGenerator[TraceEvent, None]:
        """Run the configured pipeline and yield structured SSE TraceEvents at every stage."""
        async def _aborted() -> bool:
            if is_disconnected is None:
                return False
            try:
                return await is_disconnected()
            except Exception:  # noqa: BLE001
                return False

        overall_start = time.perf_counter()
        query = request.query.strip()
        resolved_query: str | None = None
        config: PipelineConfig = request.config
        token_usage = TokenUsage()
        stages: list[StageTrace] = []

        query_plan: QueryPlan | None = None
        final_chunks: list[RetrievedChunk] = []
        crag_eval: CragEvaluation | None = None
        initial_draft = ""
        final_answer = ""
        initial_audit: AuditReport | None = None
        final_audit: AuditReport | None = None
        self_correction_diff: SelfCorrectionDiffData | None = None
        outside_kb = False

        try:
            # ------------------------------------------------------------------
            # PLAIN LLM MODE (No Retrieval Baseline)
            # ------------------------------------------------------------------
            if await _aborted():
                return
            if config.mode == "plain_llm":
                stage_key = "generator"
                yield TraceEvent(
                    type="stage_start",
                    stage=stage_key,
                    label="Plain LLM Generator (No Retrieval)",
                    timestamp=_now_iso(),
                )
                t0 = time.perf_counter()
                initial_draft, gen_metrics = await self.generator.generate_plain(query)
                _record_usage(token_usage, gen_metrics)
                dur = round((time.perf_counter() - t0) * 1000.0, 2)
                final_answer = initial_draft

                trace = StageTrace(
                    stage=stage_key,
                    label="Plain LLM Generator (No Retrieval)",
                    status="completed",
                    duration_ms=dur,
                    summary=f"Generated ungrounded response using {self.llm.fast_model} ({gen_metrics.total_tokens} tokens).",
                    payload={"mode": "plain_llm", "tokens": gen_metrics.total_tokens},
                )
                stages.append(trace)
                yield TraceEvent(
                    type="stage_complete",
                    stage=stage_key,
                    label=trace.label,
                    duration_ms=dur,
                    summary=trace.summary,
                    payload=trace.payload,
                )

                total_ms = round((time.perf_counter() - overall_start) * 1000.0, 2)
                response = QueryResponse(
                    query=query,
                    config=config,
                    query_plan=None,
                    retrieved_chunks=[],
                    crag_evaluation=None,
                    initial_draft=initial_draft,
                    final_answer=final_answer,
                    initial_audit=None,
                    final_audit=None,
                    self_correction=None,
                    is_abstention=detect_abstention(final_answer),
                    stages=stages,
                    total_latency_ms=total_ms,
                    token_usage=token_usage,
                    model_used=self.llm.fast_model,
                )
                yield TraceEvent(type="final_response", response=response)
                return

            # ------------------------------------------------------------------
            # STAGE 1: ADAPTIVE QUERY ROUTER & MULTI-HOP DECOMPOSER
            # ------------------------------------------------------------------
            if await _aborted():
                return
            effective_query = query
            if request.use_coreference_rewrite and request.conversation_history:
                rewritten_cf, cf_metrics = await self.planner.resolve_coreference(
                    query, request.conversation_history
                )
                _record_usage(token_usage, cf_metrics)
                if rewritten_cf and rewritten_cf.lower() != query.lower():
                    resolved_query = rewritten_cf
                    effective_query = rewritten_cf

            yield TraceEvent(
                type="stage_start",
                stage="query_planner",
                label="Adaptive Query Router & Decomposer",
                timestamp=_now_iso(),
            )
            t1 = time.perf_counter()
            query_plan, plan_metrics = await self.planner.plan(effective_query, config)
            _record_usage(token_usage, plan_metrics)
            dur1 = round((time.perf_counter() - t1) * 1000.0, 2)

            plan_summary = (
                f"Routed as {query_plan.query_type} with {len(query_plan.sub_queries)} "
                f"sub-quer{'y' if len(query_plan.sub_queries) == 1 else 'ies'}."
                if config.use_query_decomposition
                else "Bypassed decomposition (direct single query)."
            )
            trace1 = StageTrace(
                stage="query_planner",
                label="Adaptive Query Router & Decomposer",
                status="completed" if config.use_query_decomposition else "skipped",
                duration_ms=dur1,
                summary=plan_summary,
                payload=query_plan.model_dump(),
            )
            stages.append(trace1)
            yield TraceEvent(
                type="stage_complete",
                stage="query_planner",
                label=trace1.label,
                duration_ms=dur1,
                summary=plan_summary,
                payload=trace1.payload,
            )

            # ------------------------------------------------------------------
            # STAGE 2: HYBRID RETRIEVAL & RECIPROCAL RANK FUSION (RRF)
            # ------------------------------------------------------------------
            if await _aborted():
                return
            retrieval_label = (
                "Hybrid Retrieval (Dense + BM25 + RRF)"
                if config.use_bm25
                else "Dense Vector Retrieval"
            )
            yield TraceEvent(
                type="stage_start",
                stage="retriever",
                label=retrieval_label,
                timestamp=_now_iso(),
            )
            t2 = time.perf_counter()
            candidates = await asyncio.to_thread(
                self.retriever.retrieve_candidates,
                query_plan.sub_queries,
                config,
            )
            dur2 = round((time.perf_counter() - t2) * 1000.0, 2)
            docs_hit = sorted({c.filename for c in candidates})
            ret_summary = (
                f"Retrieved {len(candidates)} candidate chunks across {len(docs_hit)} document(s) "
                f"using {config.chunking_strategy} chunking."
            )
            trace2 = StageTrace(
                stage="retriever",
                label=retrieval_label,
                status="completed",
                duration_ms=dur2,
                summary=ret_summary,
                payload={
                    "candidate_count": len(candidates),
                    "documents_hit": docs_hit,
                    "strategy": config.chunking_strategy,
                    "use_bm25": config.use_bm25,
                },
            )
            stages.append(trace2)
            yield TraceEvent(
                type="stage_complete",
                stage="retriever",
                label=retrieval_label,
                duration_ms=dur2,
                summary=ret_summary,
                payload=trace2.payload,
            )

            # ------------------------------------------------------------------
            # STAGE 3: CROSS-ENCODER NEURAL RERANKING
            # ------------------------------------------------------------------
            if await _aborted():
                return
            yield TraceEvent(
                type="stage_start",
                stage="reranker",
                label="Cross-Encoder Neural Reranker",
                timestamp=_now_iso(),
            )
            t3 = time.perf_counter()
            final_chunks = await asyncio.to_thread(
                self.retriever.rerank_candidates,
                effective_query,
                candidates,
                top_k_final=config.top_k_final,
                use_reranker=config.use_reranker,
            )
            dur3 = round((time.perf_counter() - t3) * 1000.0, 2)
            top_rerank = final_chunks[0].rerank_score if final_chunks else None
            rerank_summary = (
                f"Reranked {len(candidates)} -> top {len(final_chunks)} chunks "
                f"(top probability: {top_rerank:.2f})."
                if config.use_reranker and top_rerank is not None
                else f"Reranker disabled; kept top {len(final_chunks)} first-stage chunks."
            )
            trace3 = StageTrace(
                stage="reranker",
                label="Cross-Encoder Neural Reranker",
                status="completed" if config.use_reranker else "skipped",
                duration_ms=dur3,
                summary=rerank_summary,
                payload={
                    "selected_count": len(final_chunks),
                    "top_rerank_score": top_rerank,
                    "reranked_docs": [c.filename for c in final_chunks],
                },
            )
            stages.append(trace3)
            yield TraceEvent(
                type="stage_complete",
                stage="reranker",
                label=trace3.label,
                duration_ms=dur3,
                summary=rerank_summary,
                payload=trace3.payload,
            )

            # ------------------------------------------------------------------
            # STAGE 4: CORRECTIVE RAG (CRAG) RELEVANCE GRADER & REWRITE LOOP
            # ------------------------------------------------------------------
            if await _aborted():
                return
            if config.use_crag:
                yield TraceEvent(
                    type="stage_start",
                    stage="crag_grader",
                    label="Corrective RAG (CRAG) Grader",
                    timestamp=_now_iso(),
                )
                t4 = time.perf_counter()
                crag_eval, crag_metrics = await self.crag.grade_chunks(query, final_chunks)
                _record_usage(token_usage, crag_metrics)

                retry_count = 0
                rewritten_query: str | None = None
                initial_sufficiency = crag_eval.evidence_sufficiency_score

                if (
                    crag_eval.evidence_sufficiency_score < config.crag_threshold
                    and retry_count < config.max_crag_retries
                    and final_chunks
                ):
                    if await _aborted():
                        return
                    retry_count += 1
                    rewritten_query, rw_metrics = await self.crag.rewrite_query(
                        query, final_chunks, crag_eval
                    )
                    _record_usage(token_usage, rw_metrics)

                    yield TraceEvent(
                        type="crag_rewrite",
                        stage="crag_grader",
                        original_query=query,
                        rewritten_query=rewritten_query,
                        initial_sufficiency=initial_sufficiency,
                    )

                    retry_candidates = await asyncio.to_thread(
                        self.retriever.retrieve_candidates,
                        [rewritten_query],
                        config,
                    )
                    retry_reranked = await asyncio.to_thread(
                        self.retriever.rerank_candidates,
                        rewritten_query,
                        retry_candidates,
                        top_k_final=config.top_k_final,
                        use_reranker=config.use_reranker,
                    )
                    final_chunks = _merge_reranked_chunks(
                        final_chunks, retry_reranked, config.top_k_final
                    )
                    crag_eval, crag_metrics2 = await self.crag.grade_chunks(query, final_chunks)
                    _record_usage(token_usage, crag_metrics2)
                    crag_eval.triggered_rewrite = True
                    crag_eval.rewritten_query = rewritten_query

                dur4 = round((time.perf_counter() - t4) * 1000.0, 2)
                crag_summary = (
                    f"Sufficiency {crag_eval.evidence_sufficiency_score:.0%} "
                    f"({crag_eval.relevant_count} relevant, {crag_eval.ambiguous_count} ambiguous, "
                    f"{crag_eval.irrelevant_count} irrelevant)"
                    + (f" after CRAG rewrite." if crag_eval.triggered_rewrite else ".")
                    + (" Insufficient evidence flagged." if crag_eval.insufficient_evidence else "")
                )
                trace4 = StageTrace(
                    stage="crag_grader",
                    label="Corrective RAG (CRAG) Grader",
                    status="completed",
                    duration_ms=dur4,
                    summary=crag_summary,
                    payload=crag_eval.model_dump(),
                )
                stages.append(trace4)
                yield TraceEvent(
                    type="stage_complete",
                    stage="crag_grader",
                    label=trace4.label,
                    duration_ms=dur4,
                    summary=crag_summary,
                    payload=trace4.payload,
                )

            # ------------------------------------------------------------------
            # STAGE 5: GROUNDED CITED ANSWER GENERATION (or HYBRID ASSISTANT)
            # ------------------------------------------------------------------
            if await _aborted():
                return
            yield TraceEvent(
                type="stage_start",
                stage="generator",
                label="Grounded Cited Answer Generator",
                timestamp=_now_iso(),
            )
            t5 = time.perf_counter()
            insufficient_flag = bool(crag_eval and crag_eval.insufficient_evidence)
            is_out_of_scope_hybrid = (
                config.grounding_mode == "hybrid_assistant"
                and (
                    insufficient_flag
                    or (query_plan is not None and query_plan.query_type == "OUT_OF_SCOPE")
                    or len(final_chunks) == 0
                )
            )

            if is_out_of_scope_hybrid:
                outside_kb = True
                initial_draft, gen_metrics = await self.generator.generate_hybrid_assistant(effective_query)
                gen_summary = "Outside Knowledge Base — answered using general LLM assistant mode."
            else:
                initial_draft, gen_metrics = await self.generator.generate_grounded(
                    effective_query,
                    final_chunks,
                    insufficient_evidence=insufficient_flag,
                )
                gen_summary = (
                    "Generated calibrated abstention (insufficient corpus evidence)."
                    if detect_abstention(initial_draft)
                    else f"Generated grounded cited draft ({len(initial_draft.split())} words, {gen_metrics.total_tokens} tokens)."
                )
            _record_usage(token_usage, gen_metrics)
            dur5 = round((time.perf_counter() - t5) * 1000.0, 2)
            final_answer = initial_draft

            trace5 = StageTrace(
                stage="generator",
                label=(
                    "Hybrid Assistant Generator (Outside KB)"
                    if outside_kb
                    else "Grounded Cited Answer Generator"
                ),
                status="completed",
                duration_ms=dur5,
                summary=gen_summary,
                payload={
                    "word_count": len(initial_draft.split()),
                    "insufficient_evidence": insufficient_flag,
                    "outside_knowledge_base": outside_kb,
                    "is_abstention": False if outside_kb else detect_abstention(initial_draft),
                },
            )
            stages.append(trace5)
            yield TraceEvent(
                type="stage_complete",
                stage="generator",
                label=trace5.label,
                duration_ms=dur5,
                summary=gen_summary,
                payload=trace5.payload,
            )

            # ------------------------------------------------------------------
            # STAGE 6: ATOMIC CLAIM DECOMPOSITION & HALLUCINATION AUDITOR
            # ------------------------------------------------------------------
            if await _aborted():
                return
            if config.use_claim_verification and not outside_kb:
                auditor_label = {
                    "selective_uncertainty": "Selective Uncertainty Auditor (DeBERTa-v3 MC Dropout)",
                    "dual_consensus": "Dual-Verifier Consensus Auditor (Gemini + Local DeBERTa)",
                    "local_nli": "Local Trained DeBERTa-v3 NLI Auditor (Zero API)",
                    "gemini_llm": "Atomic Claim Decomposition & Auditor",
                }.get(config.auditor_mode, "Atomic Claim Decomposition & Auditor")
                yield TraceEvent(
                    type="stage_start",
                    stage="claim_auditor",
                    label=auditor_label,
                    timestamp=_now_iso(),
                )
                t6 = time.perf_counter()
                initial_audit, audit_metrics = await self.auditor.audit(
                    effective_query,
                    initial_draft,
                    final_chunks,
                    auditor_mode=config.auditor_mode,
                )
                _record_usage(token_usage, audit_metrics)
                dur6 = round((time.perf_counter() - t6) * 1000.0, 2)
                final_audit = initial_audit

                yield TraceEvent(
                    type="audit_complete",
                    stage="claim_auditor",
                    phase="initial",
                    audit=initial_audit,
                )

                kappa_suffix = (
                    f" | κ={initial_audit.cohens_kappa:.2f}"
                    if initial_audit.cohens_kappa is not None
                    else ""
                )
                esc_suffix = (
                    f" | API saved {initial_audit.api_calls_saved_pct:.0f}% "
                    f"({initial_audit.local_verified_count} local / {initial_audit.escalated_count} escalated)"
                    if initial_audit.auditor_mode == "selective_uncertainty"
                    and initial_audit.api_calls_saved_pct is not None
                    else ""
                )
                audit_summary = (
                    "Verified clean abstention (0 fabricated claims, 100% faithfulness)."
                    if initial_audit.is_abstention
                    else (
                        f"Audited {len(initial_audit.claims)} claims via {initial_audit.auditor_mode}: "
                        f"{initial_audit.supported_count} supported, "
                        f"{initial_audit.partially_supported_count} partial, "
                        f"{initial_audit.unsupported_count} unsupported "
                        f"(Faith {initial_audit.faithfulness_score:.0%}{kappa_suffix}{esc_suffix})."
                    )
                )
                trace6 = StageTrace(
                    stage="claim_auditor",
                    label=auditor_label,
                    status="completed",
                    duration_ms=dur6,
                    summary=audit_summary,
                    payload={
                        "auditor_mode": initial_audit.auditor_mode,
                        "total_claims": len(initial_audit.claims),
                        "supported_count": initial_audit.supported_count,
                        "partially_supported_count": initial_audit.partially_supported_count,
                        "unsupported_count": initial_audit.unsupported_count,
                        "faithfulness_score": initial_audit.faithfulness_score,
                        "hallucination_rate": initial_audit.hallucination_rate,
                        "cohens_kappa": initial_audit.cohens_kappa,
                        "agreement_rate": initial_audit.agreement_rate,
                        "local_nli_latency_ms": initial_audit.local_nli_latency_ms,
                        "local_verified_count": initial_audit.local_verified_count,
                        "escalated_count": initial_audit.escalated_count,
                        "api_calls_saved_pct": initial_audit.api_calls_saved_pct,
                        "mean_epistemic_uncertainty": initial_audit.mean_epistemic_uncertainty,
                        "calibration_temperature": initial_audit.calibration_temperature,
                    },
                )
                stages.append(trace6)
                yield TraceEvent(
                    type="stage_complete",
                    stage="claim_auditor",
                    label=trace6.label,
                    duration_ms=dur6,
                    summary=audit_summary,
                    payload=trace6.payload,
                )

                # --------------------------------------------------------------
                # STAGE 7: SELF-CORRECTION REGENERATION LOOP
                # --------------------------------------------------------------
                should_correct = (
                    config.use_self_correction
                    and not initial_audit.is_abstention
                    and (
                        initial_audit.hallucination_rate > config.hallucination_threshold
                        or initial_audit.unsupported_count > 0
                    )
                )

                if should_correct:
                    if await _aborted():
                        return
                    yield TraceEvent(
                        type="self_correction_triggered",
                        stage="self_corrector",
                        unsupported_count=initial_audit.unsupported_count,
                        initial_hallucination_rate=initial_audit.hallucination_rate,
                    )
                    yield TraceEvent(
                        type="stage_start",
                        stage="self_corrector",
                        label="Self-Correction Regeneration & Re-Audit",
                        timestamp=_now_iso(),
                    )
                    t7 = time.perf_counter()
                    corrected_answer, sc_metrics = await self.auditor.self_correct(
                        effective_query, final_chunks, initial_draft, initial_audit
                    )
                    _record_usage(token_usage, sc_metrics)

                    re_audit, re_audit_metrics = await self.auditor.audit(
                        effective_query,
                        corrected_answer,
                        final_chunks,
                        auditor_mode=config.auditor_mode,
                    )
                    _record_usage(token_usage, re_audit_metrics)
                    dur7 = round((time.perf_counter() - t7) * 1000.0, 2)

                    final_answer = corrected_answer
                    final_audit = re_audit

                    yield TraceEvent(
                        type="audit_complete",
                        stage="self_corrector",
                        phase="final",
                        audit=final_audit,
                    )

                    hallucination_delta = round(
                        initial_audit.hallucination_rate - final_audit.hallucination_rate, 4
                    )
                    fixed_claims = max(
                        0, initial_audit.unsupported_count - final_audit.unsupported_count
                    )
                    self_correction_diff = SelfCorrectionDiffData(
                        triggered=True,
                        initial_draft=initial_draft,
                        final_answer=final_answer,
                        initial_audit=initial_audit,
                        final_audit=final_audit,
                        hallucination_reduction=hallucination_delta,
                        initial_unsupported_claims=initial_audit.unsupported_count,
                        final_unsupported_claims=final_audit.unsupported_count,
                        removed_or_fixed_claims=fixed_claims,
                    )

                    sc_summary = (
                        f"Self-corrected answer: hallucination rate "
                        f"{initial_audit.hallucination_rate:.0%} -> {final_audit.hallucination_rate:.0%} "
                        f"(faithfulness {final_audit.faithfulness_score:.0%})."
                    )
                    trace7 = StageTrace(
                        stage="self_corrector",
                        label="Self-Correction Regeneration & Re-Audit",
                        status="completed",
                        duration_ms=dur7,
                        summary=sc_summary,
                        payload={
                            "initial_hallucination_rate": initial_audit.hallucination_rate,
                            "final_hallucination_rate": final_audit.hallucination_rate,
                            "hallucination_reduction": hallucination_delta,
                            "removed_or_fixed_claims": fixed_claims,
                        },
                    )
                    stages.append(trace7)
                    yield TraceEvent(
                        type="stage_complete",
                        stage="self_corrector",
                        label=trace7.label,
                        duration_ms=dur7,
                        summary=sc_summary,
                        payload=trace7.payload,
                    )
                else:
                    self_correction_diff = SelfCorrectionDiffData(
                        triggered=False,
                        initial_draft=initial_draft,
                        final_answer=final_answer,
                        initial_audit=initial_audit,
                        final_audit=final_audit,
                        hallucination_reduction=0.0,
                        initial_unsupported_claims=initial_audit.unsupported_count,
                        final_unsupported_claims=initial_audit.unsupported_count,
                        removed_or_fixed_claims=0,
                    )

            total_ms = round((time.perf_counter() - overall_start) * 1000.0, 2)
            is_abs_final = (
                final_audit.is_abstention
                if final_audit is not None
                else detect_abstention(final_answer)
            )

            response = QueryResponse(
                query=query,
                resolved_query=resolved_query,
                config=config,
                query_plan=query_plan,
                retrieved_chunks=final_chunks,
                crag_evaluation=crag_eval,
                initial_draft=initial_draft,
                final_answer=final_answer,
                initial_audit=initial_audit,
                final_audit=final_audit,
                self_correction=self_correction_diff,
                is_abstention=False if outside_kb else is_abs_final,
                outside_knowledge_base=outside_kb,
                stages=stages,
                total_latency_ms=total_ms,
                token_usage=token_usage,
                model_used=self.llm.fast_model,
            )
            yield TraceEvent(type="final_response", response=response)

        except Exception as exc:  # noqa: BLE001
            yield TraceEvent(type="error", message=str(exc))

    async def run_query(self, request: QueryRequest) -> QueryResponse:
        """Synchronous convenience wrapper returning the final QueryResponse."""
        final_response: QueryResponse | None = None
        last_error: str | None = None
        async for event in self.stream_query(request):
            if event.type == "final_response" and event.response is not None:
                final_response = event.response
            elif event.type == "error":
                last_error = event.message or "Unknown pipeline execution error."

        if final_response is not None:
            return final_response
        raise RuntimeError(last_error or "Pipeline completed without producing a final response.")
