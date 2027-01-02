"""Schemas for the quantitative evaluation engine and 5-config ablation lab."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

QuestionCategory = Literal["single_hop", "numerical_exact", "multi_hop", "unanswerable_trap"]
EvalConfigName = Literal[
    "plain_llm",
    "naive_rag",
    "hybrid_rerank_rag",
    "crag_rag",
    "veritrace_full",
    "veritrace_finetuned",
]


class BenchmarkQuestion(BaseModel):
    """Single gold-standard question from data/benchmark/eval_dataset.json."""

    id: str
    category: QuestionCategory
    question: str
    ground_truth_answer: str
    expected_docs: list[str] = Field(default_factory=list)
    required_evidence_phrases: list[str] = Field(default_factory=list)
    is_unanswerable: bool = False


class DatasetInfoResponse(BaseModel):
    """Overview of the loaded benchmark dataset."""

    total: int
    category_counts: dict[str, int]
    questions: list[BenchmarkQuestion]


class EvalRunRequest(BaseModel):
    """Request to execute a multi-configuration ablation study."""

    configs: list[EvalConfigName] = Field(
        default_factory=lambda: [
            "plain_llm",
            "naive_rag",
            "hybrid_rerank_rag",
            "crag_rag",
            "veritrace_full",
            "veritrace_finetuned",
        ]
    )
    max_questions: int = Field(default=25, ge=1, le=25)
    use_cache: bool = True


class RetrievalMetrics(BaseModel):
    """Deterministic IR metrics computed against expected docs & evidence phrases."""

    recall_at_5: float | None = None
    precision_at_5: float | None = None
    mrr: float | None = None
    ndcg_at_5: float | None = None


class JudgeScore(BaseModel):
    """LLM-as-a-Judge structured grading output for apples-to-apples comparison."""

    answer_accuracy: float = Field(..., ge=0.0, le=1.0)
    accuracy_reasoning: str
    abstention_detected: bool
    abstention_correct: bool | None = None
    faithfulness_score: float = Field(..., ge=0.0, le=1.0)
    hallucination_rate: float = Field(..., ge=0.0, le=1.0)
    supported_claims: int = 0
    partially_supported_claims: int = 0
    unsupported_claims: int = 0
    total_claims: int = 0


class QuestionResult(BaseModel):
    """Full evaluation record for one (config_name, question_id) pair."""

    question_id: str
    category: QuestionCategory
    question: str
    ground_truth_answer: str
    is_unanswerable: bool
    config_name: EvalConfigName
    generated_answer: str
    initial_draft: str
    is_abstention: bool
    self_correction_triggered: bool = False
    crag_rewrite_triggered: bool = False
    retrieval_metrics: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    token_f1: float | None = None
    rouge_l_f1: float | None = None
    semantic_similarity: float | None = None
    answer_accuracy: float | None = None
    accuracy_reasoning: str = ""
    faithfulness_score: float = 0.0
    hallucination_rate: float = 0.0
    abstention_correct: bool | None = None
    initial_unsupported_claims: int = 0
    final_unsupported_claims: int = 0
    latency_s: float = 0.0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieved_doc_names: list[str] = Field(default_factory=list)
    cohens_kappa: float | None = None
    verifier_agreement_rate: float | None = None
    api_calls_saved_pct: float | None = None
    local_verified_count: int = 0
    escalated_count: int = 0
    mean_epistemic_uncertainty: float | None = None
    from_cache: bool = False


class ConfigSummary(BaseModel):
    """Aggregated quantitative metrics across all evaluated questions for one config."""

    config_name: EvalConfigName
    display_name: str
    description: str
    question_count: int
    answerable_count: int
    unanswerable_count: int
    recall_at_5: float | None = None
    precision_at_5: float | None = None
    mrr: float | None = None
    ndcg_at_5: float | None = None
    token_f1: float = 0.0
    rouge_l_f1: float = 0.0
    semantic_similarity: float = 0.0
    answer_accuracy: float = 0.0
    answer_accuracy_std: float = 0.0
    faithfulness_score: float = 0.0
    faithfulness_std: float = 0.0
    hallucination_rate: float = 0.0
    hallucination_std: float = 0.0
    abstention_accuracy: float | None = None
    self_correction_recovery_rate: float | None = None
    self_correction_triggers: int = 0
    crag_rewrite_triggers: int = 0
    mean_latency_s: float = 0.0
    p95_latency_s: float = 0.0
    mean_tokens_per_query: float = 0.0
    mean_cohens_kappa: float | None = None
    mean_verifier_agreement: float | None = None
    mean_api_calls_saved_pct: float | None = None
    mean_epistemic_uncertainty: float | None = None
    category_accuracy: dict[str, float] = Field(default_factory=dict)


class AblationReport(BaseModel):
    """Complete ablation benchmark report returned by API and cached to disk."""

    run_id: str
    created_at: str
    dataset_size: int
    configs_evaluated: list[EvalConfigName]
    model_fast: str
    model_strong: str
    summaries: list[ConfigSummary] = Field(default_factory=list)
    results: list[QuestionResult] = Field(default_factory=list)
    deltas: dict[str, float] = Field(default_factory=dict)
