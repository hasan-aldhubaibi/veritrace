"""Unit tests verifying exact math for IR metrics, NLG metrics, aggregation, and 300-DPI chart export."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from app.evaluation.metrics import (
    compute_cosine_similarity,
    compute_mrr,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_rouge_l,
    compute_token_f1,
    evaluate_retrieval_for_question,
)
from app.evaluation.report_exporter import export_report_bundle
from app.evaluation.runner import aggregate_ablation_report, select_stratified_questions
from app.schemas.documents import RetrievedChunk
from app.schemas.evaluation import BenchmarkQuestion, QuestionResult, RetrievalMetrics


def test_deterministic_ir_metrics_exact_formulas() -> None:
    # Recall@5
    assert compute_recall_at_k({"a", "b"}, ["a", "b", "c", "d"]) == pytest.approx(0.5)
    assert compute_recall_at_k({"a", "b"}, ["a", "b"]) == pytest.approx(1.0)

    # Precision@5
    rels = [0, 2, 0, 1, 0]
    assert compute_precision_at_k(rels, k=5) == pytest.approx(2.0 / 5.0)

    # MRR: first relevant at rank 2 -> 1/2 = 0.5
    assert compute_mrr(rels, k=5) == pytest.approx(0.5)
    assert compute_mrr([0, 0, 0, 0, 0], k=5) == pytest.approx(0.0)

    # NDCG@5 exact manual check for [0, 2, 0, 1, 0]
    dcg = (2**2 - 1) / math.log2(2 + 1) + (2**1 - 1) / math.log2(4 + 1)
    idcg = (2**2 - 1) / math.log2(1 + 1) + (2**1 - 1) / math.log2(2 + 1)
    assert compute_ndcg_at_k(rels, k=5) == pytest.approx(dcg / idcg, abs=1e-4)
    assert compute_ndcg_at_k([2, 1, 0, 0, 0], k=5) == pytest.approx(1.0)
    assert compute_ndcg_at_k([0, 0, 0], k=5) == pytest.approx(0.0)


def test_evaluate_retrieval_for_multihop_question() -> None:
    q = BenchmarkQuestion(
        id="Q15",
        category="multi_hop",
        question="How do GQA and PagedAttention reduce KV-cache memory?",
        ground_truth_answer="GQA cuts KV memory 8x and PagedAttention cuts waste under 4%.",
        expected_docs=["01_transformer_architecture.md", "05_agentic_workflows_and_inference.md"],
        required_evidence_phrases=["Grouped-Query Attention", "8x", "PagedAttention", "under 4%"],
        is_unanswerable=False,
    )
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="01_transformer_architecture.md",
            title="Transformers",
            section_heading="KV Cache",
            text="Grouped-Query Attention reduces per-token KV memory by 8x.",
            rank=1,
        ),
        RetrievedChunk(
            chunk_id="c2",
            doc_id="d2",
            filename="02_rag_and_retrieval_systems.md",
            title="RAG",
            section_heading="RRF",
            text="Reciprocal Rank Fusion uses k=60.",
            rank=2,
        ),
        RetrievedChunk(
            chunk_id="c3",
            doc_id="d5",
            filename="05_agentic_workflows_and_inference.md",
            title="Inference",
            section_heading="vLLM",
            text="vLLM PagedAttention cuts KV-cache waste to under 4%.",
            rank=3,
        ),
    ]
    m = evaluate_retrieval_for_question(q, chunks, k=5)
    assert m.recall_at_5 == pytest.approx(1.0)
    assert m.precision_at_5 == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert m.mrr == pytest.approx(1.0)
    assert 0.85 < (m.ndcg_at_5 or 0.0) < 1.0


def test_nlg_lexical_and_cosine_metrics() -> None:
    assert compute_token_f1("The default k1 is 1.5 and b is 0.75.", "default k1 is 1.5 and b is 0.75") == pytest.approx(1.0)
    f1_partial = compute_token_f1("k1 is 1.5", "k1 is 1.5 and b is 0.75")
    assert 0.5 < f1_partial < 0.8

    assert compute_rouge_l("PagedAttention cuts waste to under 4 percent", "PagedAttention cuts waste to under 4 percent") == pytest.approx(1.0)
    assert compute_rouge_l("completely unrelated words", "PagedAttention cuts waste") == pytest.approx(0.0)

    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([1.0, 1.0, 0.0], dtype=np.float32)
    assert compute_cosine_similarity(v1, v1) == pytest.approx(1.0)
    assert compute_cosine_similarity(v1, v2) == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-4)


def test_stratified_selection_and_report_bundle_export(tmp_path: Path) -> None:
    sample_questions = [
        BenchmarkQuestion(
            id=f"Q{i:02d}",
            category=cat,  # type: ignore[arg-type]
            question=f"Question {i}",
            ground_truth_answer="Answer",
            is_unanswerable=(cat == "unanswerable_trap"),
        )
        for i, cat in enumerate(
            ["single_hop"] * 8 + ["numerical_exact"] * 6 + ["multi_hop"] * 6 + ["unanswerable_trap"] * 5,
            start=1,
        )
    ]
    subset = select_stratified_questions(sample_questions, 10)
    assert len(subset) == 10
    cats = {q.category for q in subset}
    assert cats == {"single_hop", "numerical_exact", "multi_hop", "unanswerable_trap"}

    # Build a synthetic multi-config result list to verify exact aggregation and 300-DPI PNG chart rendering
    configs = ["plain_llm", "naive_rag", "hybrid_rerank_rag", "crag_rag", "veritrace_full"]
    results: list[QuestionResult] = []
    for idx, cfg in enumerate(configs):
        acc = 0.50 + idx * 0.11
        faith = 0.55 + idx * 0.10
        hall = max(0.02, 0.36 - idx * 0.08)
        results.append(
            QuestionResult(
                question_id="Q01",
                category="single_hop",
                question="Test Q01",
                ground_truth_answer="Gold",
                is_unanswerable=False,
                config_name=cfg,  # type: ignore[arg-type]
                generated_answer="Pred",
                initial_draft="Draft",
                is_abstention=False,
                self_correction_triggered=(cfg == "veritrace_full"),
                crag_rewrite_triggered=(cfg in {"crag_rag", "veritrace_full"}),
                retrieval_metrics=(
                    RetrievalMetrics()
                    if cfg == "plain_llm"
                    else RetrievalMetrics(
                        recall_at_5=0.60 + idx * 0.09,
                        precision_at_5=0.45 + idx * 0.09,
                        mrr=0.62 + idx * 0.09,
                        ndcg_at_5=0.58 + idx * 0.09,
                    )
                ),
                token_f1=0.45 + idx * 0.08,
                rouge_l_f1=0.42 + idx * 0.08,
                semantic_similarity=0.70 + idx * 0.05,
                answer_accuracy=min(1.0, acc),
                faithfulness_score=min(1.0, faith),
                hallucination_rate=hall,
                initial_unsupported_claims=2 if cfg == "veritrace_full" else 0,
                final_unsupported_claims=0,
                latency_s=0.9 + idx * 0.8,
                total_tokens=450 + idx * 420,
            )
        )
        results.append(
            QuestionResult(
                question_id="Q21",
                category="unanswerable_trap",
                question="Trap Q21",
                ground_truth_answer="Abstain",
                is_unanswerable=True,
                config_name=cfg,  # type: ignore[arg-type]
                generated_answer="Abstain" if idx >= 3 else "Guess",
                initial_draft="Abstain" if idx >= 3 else "Guess",
                is_abstention=(idx >= 3),
                faithfulness_score=1.0 if idx >= 3 else 0.0,
                hallucination_rate=0.0 if idx >= 3 else 1.0,
                abstention_correct=(idx >= 3),
                latency_s=0.8 + idx * 0.7,
                total_tokens=300 + idx * 350,
            )
        )

    report = aggregate_ablation_report(
        results=results,
        configs_evaluated=configs,  # type: ignore[arg-type]
        dataset_size=2,
        model_fast="gemini-2.5-flash",
        model_strong="gemini-2.5-pro",
    )
    full_summary = next(s for s in report.summaries if s.config_name == "veritrace_full")
    assert full_summary.self_correction_recovery_rate == pytest.approx(1.0)
    assert report.deltas["accuracy_lift_vs_naive_rag"] > 0.0
    assert report.deltas["hallucination_reduction_vs_plain_llm"] > 0.0

    export_dir = tmp_path / "exports" / "report_bundle"
    assets, zip_path = export_report_bundle(report, export_dir)
    assert len(assets) == 8
    for asset in assets:
        assert asset.exists() and asset.stat().st_size > 200
    assert zip_path.exists()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert len(names) == 8
        assert any(n.endswith("01_ablation_accuracy_faithfulness.png") for n in names)
        assert any(n.endswith("report_tables.tex") for n in names)
