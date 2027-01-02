"""5-Configuration Ablation Benchmark Runner with persistent SQLite caching & SSE progress."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings, get_settings
from app.evaluation.judge import EvaluationJudge
from app.evaluation.metrics import (
    compute_cosine_similarity,
    compute_rouge_l,
    compute_token_f1,
    evaluate_retrieval_for_question,
)
from app.schemas.evaluation import (
    AblationReport,
    BenchmarkQuestion,
    ConfigSummary,
    DatasetInfoResponse,
    EvalConfigName,
    EvalRunRequest,
    QuestionResult,
    RetrievalMetrics,
)
from app.schemas.pipeline import PipelineConfig, QueryRequest
from app.services.document_store import DocumentStore
from app.services.llm_client import GeminiClient
from app.services.orchestrator import VeriTraceOrchestrator


@dataclass(frozen=True, slots=True)
class AblationPreset:
    """Definition of one benchmark ablation configuration."""

    name: EvalConfigName
    display_name: str
    description: str
    pipeline_config: PipelineConfig


ABLATION_PRESETS: dict[EvalConfigName, AblationPreset] = {
    "plain_llm": AblationPreset(
        name="plain_llm",
        display_name="Plain LLM",
        description="Zero retrieval; raw Gemini parametric knowledge baseline.",
        pipeline_config=PipelineConfig(
            mode="plain_llm",
            chunking_strategy="fixed",
            use_bm25=False,
            use_reranker=False,
            use_query_decomposition=False,
            use_crag=False,
            use_claim_verification=False,
            use_self_correction=False,
        ),
    ),
    "naive_rag": AblationPreset(
        name="naive_rag",
        display_name="Naive RAG",
        description="Fixed 1000-char chunks + Dense vector search only (no BM25, no reranker, no verification).",
        pipeline_config=PipelineConfig(
            mode="rag",
            chunking_strategy="fixed",
            use_bm25=False,
            use_reranker=False,
            use_query_decomposition=False,
            use_crag=False,
            use_claim_verification=False,
            use_self_correction=False,
        ),
    ),
    "hybrid_rerank_rag": AblationPreset(
        name="hybrid_rerank_rag",
        display_name="Hybrid + Rerank",
        description="Semantic structure-aware chunks + Dense & BM25 RRF (k=60) + Cross-Encoder Reranker.",
        pipeline_config=PipelineConfig(
            mode="rag",
            chunking_strategy="semantic",
            use_bm25=True,
            use_reranker=True,
            use_query_decomposition=False,
            use_crag=False,
            use_claim_verification=False,
            use_self_correction=False,
        ),
    ),
    "crag_rag": AblationPreset(
        name="crag_rag",
        display_name="CRAG + Audit",
        description="Hybrid + Rerank + Multi-Hop Query Decomposition + CRAG Self-Retry + Claim Audit (no Stage 7 rewrite).",
        pipeline_config=PipelineConfig(
            mode="rag",
            chunking_strategy="semantic",
            use_bm25=True,
            use_reranker=True,
            use_query_decomposition=True,
            use_crag=True,
            use_claim_verification=True,
            use_self_correction=False,
        ),
    ),
    "veritrace_full": AblationPreset(
        name="veritrace_full",
        display_name="VeriTrace Full",
        description="Full 7-stage pipeline: Semantic + Hybrid RRF + Cross-Encoder + Decomp + CRAG + Claim Auditor + Self-Correction.",
        pipeline_config=PipelineConfig(
            mode="rag",
            chunking_strategy="semantic",
            embedding_source="base",
            auditor_mode="gemini_llm",
            grounding_mode="strict",
            use_bm25=True,
            use_reranker=True,
            use_query_decomposition=True,
            use_crag=True,
            use_claim_verification=True,
            use_self_correction=True,
        ),
    ),
    "veritrace_finetuned": AblationPreset(
        name="veritrace_finetuned",
        display_name="VeriTrace + FT",
        description="Full 7-stage pipeline + Fine-Tuned BGE-base Embeddings + Calibrated DeBERTa-v3 MC Dropout Selective Uncertainty Escalation.",
        pipeline_config=PipelineConfig(
            mode="rag",
            chunking_strategy="semantic",
            embedding_source="finetuned",
            auditor_mode="selective_uncertainty",
            grounding_mode="strict",
            use_bm25=True,
            use_reranker=True,
            use_query_decomposition=True,
            use_crag=True,
            use_claim_verification=True,
            use_self_correction=True,
        ),
    ),
}

ORDERED_CONFIG_NAMES: list[EvalConfigName] = [
    "plain_llm",
    "naive_rag",
    "hybrid_rerank_rag",
    "crag_rag",
    "veritrace_full",
    "veritrace_finetuned",
]


def load_benchmark_questions(settings: Settings | None = None) -> list[BenchmarkQuestion]:
    """Load the 25 gold-standard QA items from data/benchmark/eval_dataset.json."""
    cfg = settings or get_settings()
    raw = json.loads(cfg.benchmark_dataset_path.read_text(encoding="utf-8"))
    return [BenchmarkQuestion.model_validate(item) for item in raw]


def get_dataset_info(settings: Settings | None = None) -> DatasetInfoResponse:
    questions = load_benchmark_questions(settings)
    counts: dict[str, int] = {}
    for q in questions:
        counts[q.category] = counts.get(q.category, 0) + 1
    return DatasetInfoResponse(
        total=len(questions),
        category_counts=counts,
        questions=questions,
    )


def select_stratified_questions(
    questions: list[BenchmarkQuestion], max_questions: int
) -> list[BenchmarkQuestion]:
    """Select a balanced stratified subset across all 4 categories when max_questions < len(questions)."""
    if max_questions >= len(questions):
        return list(questions)

    by_cat: dict[str, list[BenchmarkQuestion]] = {}
    for q in questions:
        by_cat.setdefault(q.category, []).append(q)

    categories = ["single_hop", "numerical_exact", "multi_hop", "unanswerable_trap"]
    selected: list[BenchmarkQuestion] = []
    idx = 0
    while len(selected) < max_questions:
        progressed = False
        for cat in categories:
            bucket = by_cat.get(cat, [])
            if idx < len(bucket) and len(selected) < max_questions:
                selected.append(bucket[idx])
                progressed = True
        if not progressed:
            break
        idx += 1

    # Preserve original dataset ID ordering (Q01..Q25)
    id_order = {q.id: i for i, q in enumerate(questions)}
    selected.sort(key=lambda q: id_order.get(q.id, 999))
    return selected


def compute_config_hash(
    config_name: EvalConfigName,
    pipeline_config: PipelineConfig,
    fast_model: str,
    strong_model: str,
) -> str:
    """Deterministic cache key hash for (config, model versions)."""
    payload = {
        "config_name": config_name,
        "pipeline_config": pipeline_config.model_dump(),
        "fast_model": fast_model,
        "strong_model": strong_model,
        "schema_version": "v1",
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


class EvalDiskCache:
    """SQLite cache keyed by (config_hash, question_id) so interrupted runs resume seamlessly."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_cache (
                    config_hash TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (config_hash, question_id)
                )
                """
            )

    def get(
        self,
        config_hash: str,
        question_id: str,
        config_name: EvalConfigName | None = None,
    ) -> QuestionResult | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM eval_cache WHERE config_hash = ? AND question_id = ?",
                (config_hash, question_id),
            ).fetchone()
            if row is None and config_name is not None:
                # Fallback lookup by (config_name, question_id) so mid-run model fallback resumes cleanly
                rows = conn.execute(
                    "SELECT result_json FROM eval_cache WHERE question_id = ? ORDER BY updated_at DESC",
                    (question_id,),
                ).fetchall()
                for cand in rows:
                    try:
                        parsed = QuestionResult.model_validate_json(cand[0])
                        if parsed.config_name == config_name:
                            parsed.from_cache = True
                            return parsed
                    except Exception:  # noqa: BLE001
                        continue
        if row is None:
            return None
        res = QuestionResult.model_validate_json(row[0])
        res.from_cache = True
        return res

    def put(self, config_hash: str, result: QuestionResult) -> None:
        now = datetime.now(timezone.utc).isoformat()
        to_store = result.model_copy(update={"from_cache": False})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO eval_cache (config_hash, question_id, result_json, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (config_hash, result.question_id, to_store.model_dump_json(), now),
            )


def _mean_or_zero(vals: list[float]) -> float:
    return round(float(np.mean(vals)), 4) if vals else 0.0


def _std_or_zero(vals: list[float]) -> float:
    return round(float(np.std(vals)), 4) if len(vals) > 1 else 0.0


def aggregate_ablation_report(
    *,
    results: list[QuestionResult],
    configs_evaluated: list[EvalConfigName],
    dataset_size: int,
    model_fast: str,
    model_strong: str,
    run_id: str | None = None,
) -> AblationReport:
    """Aggregate per-question records into ConfigSummaries and headline KPI deltas."""
    ordered_configs = [c for c in ORDERED_CONFIG_NAMES if c in configs_evaluated]
    for c in configs_evaluated:
        if c not in ordered_configs:
            ordered_configs.append(c)

    summaries: list[ConfigSummary] = []

    for cfg_name in ordered_configs:
        preset = ABLATION_PRESETS[cfg_name]
        cfg_rows = [r for r in results if r.config_name == cfg_name]
        answerable = [r for r in cfg_rows if not r.is_unanswerable]
        unanswerable = [r for r in cfg_rows if r.is_unanswerable]

        recalls = [r.retrieval_metrics.recall_at_5 for r in answerable if r.retrieval_metrics.recall_at_5 is not None]
        precs = [r.retrieval_metrics.precision_at_5 for r in answerable if r.retrieval_metrics.precision_at_5 is not None]
        mrrs = [r.retrieval_metrics.mrr for r in answerable if r.retrieval_metrics.mrr is not None]
        ndcgs = [r.retrieval_metrics.ndcg_at_5 for r in answerable if r.retrieval_metrics.ndcg_at_5 is not None]

        token_f1s = [r.token_f1 for r in answerable if r.token_f1 is not None]
        rouge_ls = [r.rouge_l_f1 for r in answerable if r.rouge_l_f1 is not None]
        sem_sims = [r.semantic_similarity for r in answerable if r.semantic_similarity is not None]
        accs = [r.answer_accuracy for r in answerable if r.answer_accuracy is not None]

        faiths = [r.faithfulness_score for r in cfg_rows]
        halls = [r.hallucination_rate for r in cfg_rows]

        abs_flags = [1.0 if r.abstention_correct else 0.0 for r in unanswerable if r.abstention_correct is not None]
        abstention_acc = _mean_or_zero(abs_flags) if abs_flags else None

        # Self-correction recovery rate across triggered runs
        sc_rows = [r for r in cfg_rows if r.self_correction_triggered]
        init_unsup = sum(r.initial_unsupported_claims for r in sc_rows)
        final_unsup = sum(r.final_unsupported_claims for r in sc_rows)
        recovery_rate = (
            round(max(0.0, (init_unsup - final_unsup) / init_unsup), 4)
            if init_unsup > 0
            else None
        )

        latencies = [r.latency_s for r in cfg_rows]
        tokens = [float(r.total_tokens) for r in cfg_rows]
        mean_lat = round(float(np.mean(latencies)), 3) if latencies else 0.0
        p95_lat = round(float(np.percentile(latencies, 95)), 3) if latencies else 0.0
        mean_tok = round(float(np.mean(tokens)), 1) if tokens else 0.0

        kappas = [r.cohens_kappa for r in cfg_rows if r.cohens_kappa is not None]
        agrees = [r.verifier_agreement_rate for r in cfg_rows if r.verifier_agreement_rate is not None]
        api_saved = [r.api_calls_saved_pct for r in cfg_rows if r.api_calls_saved_pct is not None]
        sigmas = [r.mean_epistemic_uncertainty for r in cfg_rows if r.mean_epistemic_uncertainty is not None]
        mean_kappa = _mean_or_zero(kappas) if kappas else None
        mean_agree = _mean_or_zero(agrees) if agrees else None
        mean_api_saved = round(float(np.mean(api_saved)), 1) if api_saved else None
        mean_sigma = _mean_or_zero(sigmas) if sigmas else None

        # Per-category accuracy breakdown
        cat_acc: dict[str, float] = {}
        for cat in ("single_hop", "numerical_exact", "multi_hop", "unanswerable_trap"):
            bucket = [r for r in cfg_rows if r.category == cat]
            if not bucket:
                continue
            if cat == "unanswerable_trap":
                scores = [1.0 if r.abstention_correct else 0.0 for r in bucket if r.abstention_correct is not None]
            else:
                scores = [r.answer_accuracy for r in bucket if r.answer_accuracy is not None]
            cat_acc[cat] = _mean_or_zero(scores)

        summaries.append(
            ConfigSummary(
                config_name=cfg_name,
                display_name=preset.display_name,
                description=preset.description,
                question_count=len(cfg_rows),
                answerable_count=len(answerable),
                unanswerable_count=len(unanswerable),
                recall_at_5=_mean_or_zero(recalls) if recalls else None,
                precision_at_5=_mean_or_zero(precs) if precs else None,
                mrr=_mean_or_zero(mrrs) if mrrs else None,
                ndcg_at_5=_mean_or_zero(ndcgs) if ndcgs else None,
                token_f1=_mean_or_zero(token_f1s),
                rouge_l_f1=_mean_or_zero(rouge_ls),
                semantic_similarity=_mean_or_zero(sem_sims),
                answer_accuracy=_mean_or_zero(accs),
                answer_accuracy_std=_std_or_zero(accs),
                faithfulness_score=_mean_or_zero(faiths),
                faithfulness_std=_std_or_zero(faiths),
                hallucination_rate=_mean_or_zero(halls),
                hallucination_std=_std_or_zero(halls),
                abstention_accuracy=abstention_acc,
                self_correction_recovery_rate=recovery_rate,
                self_correction_triggers=len(sc_rows),
                crag_rewrite_triggers=sum(1 for r in cfg_rows if r.crag_rewrite_triggered),
                mean_latency_s=mean_lat,
                p95_latency_s=p95_lat,
                mean_tokens_per_query=mean_tok,
                mean_cohens_kappa=mean_kappa,
                mean_verifier_agreement=mean_agree,
                mean_api_calls_saved_pct=mean_api_saved,
                mean_epistemic_uncertainty=mean_sigma,
                category_accuracy=cat_acc,
            )
        )

    by_name = {s.config_name: s for s in summaries}
    deltas: dict[str, float] = {}
    full = by_name.get("veritrace_finetuned") or by_name.get("veritrace_full")
    naive = by_name.get("naive_rag")
    plain = by_name.get("plain_llm")

    if full and naive:
        deltas["accuracy_lift_vs_naive_rag"] = round(full.answer_accuracy - naive.answer_accuracy, 4)
        deltas["hallucination_reduction_vs_naive_rag"] = round(
            naive.hallucination_rate - full.hallucination_rate, 4
        )
        if full.mrr is not None and naive.mrr is not None:
            deltas["mrr_gain_vs_naive_rag"] = round(full.mrr - naive.mrr, 4)
        if full.recall_at_5 is not None and naive.recall_at_5 is not None:
            deltas["recall_gain_vs_naive_rag"] = round(full.recall_at_5 - naive.recall_at_5, 4)
    if full and plain:
        deltas["accuracy_lift_vs_plain_llm"] = round(full.answer_accuracy - plain.answer_accuracy, 4)
        deltas["hallucination_reduction_vs_plain_llm"] = round(
            plain.hallucination_rate - full.hallucination_rate, 4
        )
        if full.abstention_accuracy is not None and plain.abstention_accuracy is not None:
            deltas["abstention_gain_vs_plain_llm"] = round(
                full.abstention_accuracy - plain.abstention_accuracy, 4
            )

    return AblationReport(
        run_id=run_id or f"run_{uuid.uuid4().hex[:10]}",
        created_at=datetime.now(timezone.utc).isoformat(),
        dataset_size=dataset_size,
        configs_evaluated=ordered_configs,
        model_fast=model_fast,
        model_strong=model_strong,
        summaries=summaries,
        results=results,
        deltas=deltas,
    )


class AblationRunner:
    """Runs 1..5 ablation configurations over up to 25 questions with caching & SSE telemetry."""

    def __init__(
        self,
        *,
        store: DocumentStore,
        orchestrator: VeriTraceOrchestrator,
        llm_client: GeminiClient,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.store = store
        self.orchestrator = orchestrator
        self.llm = llm_client
        self.judge = EvaluationJudge(llm_client)
        self.cache = EvalDiskCache(self.settings.eval_cache_db_path)

    @property
    def latest_report_path(self) -> Path:
        return self.settings.eval_runs_dir / "latest_report.json"

    def load_latest_report(self) -> AblationReport | None:
        if not self.latest_report_path.exists():
            return None
        try:
            return AblationReport.model_validate_json(
                self.latest_report_path.read_text(encoding="utf-8")
            )
        except Exception:  # noqa: BLE001
            return None

    def save_latest_report(self, report: AblationReport) -> None:
        self.latest_report_path.parent.mkdir(parents=True, exist_ok=True)
        self.latest_report_path.write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )

    async def _evaluate_single(
        self,
        config_name: EvalConfigName,
        question: BenchmarkQuestion,
        *,
        use_cache: bool,
    ) -> QuestionResult:
        preset = ABLATION_PRESETS[config_name]
        cfg_hash = compute_config_hash(
            config_name,
            preset.pipeline_config,
            self.llm.fast_model,
            self.llm.strong_model,
        )

        if use_cache:
            cached = self.cache.get(cfg_hash, question.id, config_name=config_name)
            if cached is not None:
                return cached

        response = await self.orchestrator.run_query(
            QueryRequest(
                query=question.question,
                config=preset.pipeline_config,
                record_history=False,
            )
        )

        # Deterministic retrieval metrics for RAG configs
        if preset.pipeline_config.mode == "rag":
            ret_metrics = evaluate_retrieval_for_question(
                question, response.retrieved_chunks, k=preset.pipeline_config.top_k_final
            )
        else:
            ret_metrics = RetrievalMetrics()

        # Deterministic lexical & embedding generation metrics on answerable questions
        token_f1: float | None = None
        rouge_l: float | None = None
        sem_sim: float | None = None
        if not question.is_unanswerable:
            token_f1 = compute_token_f1(response.final_answer, question.ground_truth_answer)
            rouge_l = compute_rouge_l(response.final_answer, question.ground_truth_answer)
            vecs = await asyncio.to_thread(
                self.store.models.embed_texts_symmetric,
                [response.final_answer, question.ground_truth_answer],
            )
            if vecs.shape[0] == 2:
                sem_sim = compute_cosine_similarity(vecs[0], vecs[1])

        # Uniform external LLM-as-a-Judge evaluation across ALL 5 configs
        judge_score, _judge_metrics = await self.judge.grade(
            question=question,
            generated_answer=response.final_answer,
            retrieved_chunks=response.retrieved_chunks,
            is_plain_llm=(preset.pipeline_config.mode == "plain_llm"),
        )

        sc_triggered = bool(response.self_correction and response.self_correction.triggered)
        init_unsup = (
            response.self_correction.initial_unsupported_claims
            if response.self_correction
            else (response.initial_audit.unsupported_count if response.initial_audit else 0)
        )
        final_unsup = (
            response.self_correction.final_unsupported_claims
            if response.self_correction
            else (response.final_audit.unsupported_count if response.final_audit else judge_score.unsupported_claims)
        )

        result = QuestionResult(
            question_id=question.id,
            category=question.category,
            question=question.question,
            ground_truth_answer=question.ground_truth_answer,
            is_unanswerable=question.is_unanswerable,
            config_name=config_name,
            generated_answer=response.final_answer,
            initial_draft=response.initial_draft,
            is_abstention=response.is_abstention or judge_score.abstention_detected,
            self_correction_triggered=sc_triggered,
            crag_rewrite_triggered=bool(
                response.crag_evaluation and response.crag_evaluation.triggered_rewrite
            ),
            retrieval_metrics=ret_metrics,
            token_f1=token_f1,
            rouge_l_f1=rouge_l,
            semantic_similarity=sem_sim,
            answer_accuracy=None if question.is_unanswerable else judge_score.answer_accuracy,
            accuracy_reasoning=judge_score.accuracy_reasoning,
            faithfulness_score=judge_score.faithfulness_score,
            hallucination_rate=judge_score.hallucination_rate,
            abstention_correct=judge_score.abstention_correct,
            initial_unsupported_claims=init_unsup,
            final_unsupported_claims=final_unsup,
            latency_s=round(response.total_latency_ms / 1000.0, 3),
            total_tokens=response.token_usage.total_tokens,
            prompt_tokens=response.token_usage.prompt_tokens,
            completion_tokens=response.token_usage.completion_tokens,
            retrieved_doc_names=[c.filename for c in response.retrieved_chunks],
            cohens_kappa=response.final_audit.cohens_kappa if response.final_audit else None,
            verifier_agreement_rate=response.final_audit.agreement_rate if response.final_audit else None,
            api_calls_saved_pct=response.final_audit.api_calls_saved_pct if response.final_audit else None,
            local_verified_count=response.final_audit.local_verified_count if response.final_audit else 0,
            escalated_count=response.final_audit.escalated_count if response.final_audit else 0,
            mean_epistemic_uncertainty=(
                response.final_audit.mean_epistemic_uncertainty if response.final_audit else None
            ),
            from_cache=False,
        )

        self.cache.put(cfg_hash, result)
        return result

    async def stream_ablation(
        self, request: EvalRunRequest
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Execute ablation suite while streaming live progress events over SSE."""
        all_questions = load_benchmark_questions(self.settings)
        selected_questions = select_stratified_questions(all_questions, request.max_questions)

        configs = [c for c in ORDERED_CONFIG_NAMES if c in request.configs]
        if not configs:
            yield {"type": "error", "message": "No valid ablation configurations selected."}
            return

        # Ensure benchmark corpus is indexed before running RAG configs
        if any(c != "plain_llm" for c in configs):
            await asyncio.to_thread(self.store.load_benchmark_corpus, False)

        total_tasks = len(configs) * len(selected_questions)
        completed_tasks = 0
        start_time = time.perf_counter()
        all_results: list[QuestionResult] = []

        yield {
            "type": "eval_start",
            "total_tasks": total_tasks,
            "configs": configs,
            "question_count": len(selected_questions),
        }

        try:
            sem = asyncio.Semaphore(max(1, self.settings.max_concurrency))

            for cfg_name in configs:
                preset = ABLATION_PRESETS[cfg_name]
                queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

                async def _worker(q_idx: int, question: BenchmarkQuestion) -> None:
                    async with sem:
                        await queue.put(
                            (
                                "start",
                                {
                                    "type": "question_start",
                                    "config_name": cfg_name,
                                    "display_name": preset.display_name,
                                    "question_id": question.id,
                                    "question_index": q_idx,
                                    "question_total": len(selected_questions),
                                    "completed": completed_tasks,
                                    "total_tasks": total_tasks,
                                },
                            )
                        )
                        try:
                            res = await self._evaluate_single(
                                cfg_name, question, use_cache=request.use_cache
                            )
                            await queue.put(("done", (question, res)))
                        except Exception as worker_exc:  # noqa: BLE001
                            await queue.put(("error", worker_exc))

                tasks = [
                    asyncio.create_task(_worker(q_idx, question))
                    for q_idx, question in enumerate(selected_questions, start=1)
                ]

                finished_for_cfg = 0
                try:
                    while finished_for_cfg < len(selected_questions):
                        kind, payload = await queue.get()
                        if kind == "start":
                            yield payload
                        elif kind == "error":
                            for t in tasks:
                                t.cancel()
                            await asyncio.gather(*tasks, return_exceptions=True)
                            raise payload
                        elif kind == "done":
                            _question, res = payload
                            all_results.append(res)
                            finished_for_cfg += 1
                            completed_tasks += 1

                            elapsed_s = time.perf_counter() - start_time
                            avg_per_item = elapsed_s / max(1, completed_tasks)
                            eta_s = round(avg_per_item * (total_tasks - completed_tasks), 1)

                            yield {
                                "type": "question_complete",
                                "config_name": cfg_name,
                                "display_name": preset.display_name,
                                "question_id": res.question_id,
                                "category": res.category,
                                "completed": completed_tasks,
                                "total_tasks": total_tasks,
                                "elapsed_s": round(elapsed_s, 1),
                                "eta_s": eta_s,
                                "from_cache": res.from_cache,
                                "answer_accuracy": res.answer_accuracy,
                                "faithfulness_score": res.faithfulness_score,
                                "hallucination_rate": res.hallucination_rate,
                                "abstention_correct": res.abstention_correct,
                            }
                finally:
                    await asyncio.gather(*tasks, return_exceptions=True)

                all_results.sort(
                    key=lambda r: (ORDERED_CONFIG_NAMES.index(r.config_name), r.question_id)
                )
                partial_report = aggregate_ablation_report(
                    results=all_results,
                    configs_evaluated=[c for c in configs if any(r.config_name == c for r in all_results)],
                    dataset_size=len(selected_questions),
                    model_fast=self.llm.fast_model,
                    model_strong=self.llm.strong_model,
                )
                yield {
                    "type": "config_complete",
                    "config_name": cfg_name,
                    "display_name": preset.display_name,
                    "summary": next(
                        s.model_dump() for s in partial_report.summaries if s.config_name == cfg_name
                    ),
                }

            all_results.sort(
                key=lambda r: (ORDERED_CONFIG_NAMES.index(r.config_name), r.question_id)
            )
            final_report = aggregate_ablation_report(
                results=all_results,
                configs_evaluated=configs,
                dataset_size=len(selected_questions),
                model_fast=self.llm.fast_model,
                model_strong=self.llm.strong_model,
            )
            self.save_latest_report(final_report)
            yield {
                "type": "eval_complete",
                "report": final_report.model_dump(),
            }
        except Exception as exc:  # noqa: BLE001
            yield {"type": "error", "message": str(exc)}
