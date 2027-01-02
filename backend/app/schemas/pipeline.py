"""Schemas for the 7-stage VeriTrace agentic RAG pipeline and SSE trace events."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.documents import CragGradeLabel, RetrievedChunk

EmbeddingSource = Literal["base", "finetuned"]
AuditorMode = Literal["selective_uncertainty", "dual_consensus", "local_nli", "gemini_llm"]
GroundingMode = Literal["strict", "hybrid_assistant"]


class ConversationTurn(BaseModel):
    """Compact previous turn stored/passed for optional multi-turn coreference rewriting."""

    query: str
    answer_summary: str


class PipelineConfig(BaseModel):
    """Runtime feature flags shared by the Query Workbench, Arena, and Ablation Lab."""

    mode: Literal["plain_llm", "rag"] = "rag"
    chunking_strategy: Literal["semantic", "fixed"] = "semantic"
    embedding_source: EmbeddingSource = "base"
    auditor_mode: AuditorMode = "selective_uncertainty"
    grounding_mode: GroundingMode = "strict"
    use_bm25: bool = True
    use_reranker: bool = True
    use_query_decomposition: bool = True
    use_crag: bool = True
    use_claim_verification: bool = True
    use_self_correction: bool = True
    top_k_retrieve: int = Field(default=20, ge=1, le=50)
    top_k_final: int = Field(default=5, ge=1, le=15)
    crag_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    hallucination_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    max_crag_retries: int = Field(default=1, ge=0, le=3)


class QueryRequest(BaseModel):
    """User query payload with runtime pipeline configuration."""

    query: str = Field(..., min_length=1, max_length=2000)
    config: PipelineConfig = Field(default_factory=PipelineConfig)
    conversation_history: list[ConversationTurn] = Field(default_factory=list)
    use_coreference_rewrite: bool = False
    record_history: bool = True


class QueryPlan(BaseModel):
    """Stage 1 structured output for adaptive routing and multi-hop decomposition."""

    query_type: Literal["SIMPLE_FACT", "MULTI_HOP_REASONING", "COMPARISON", "OUT_OF_SCOPE"]
    reasoning: str
    sub_queries: list[str] = Field(..., min_length=1, max_length=4)


class ChunkGrade(BaseModel):
    """Per-chunk relevance grade produced by the CRAG grader."""

    chunk_index: int = Field(..., ge=1)
    grade: CragGradeLabel
    reason: str


class CragEvaluation(BaseModel):
    """Stage 4 Corrective RAG assessment and rewrite state."""

    grades: list[ChunkGrade] = Field(default_factory=list)
    evidence_sufficiency_score: float = Field(..., ge=0.0, le=1.0)
    relevant_count: int = 0
    ambiguous_count: int = 0
    irrelevant_count: int = 0
    triggered_rewrite: bool = False
    rewritten_query: str | None = None
    insufficient_evidence: bool = False


class VerifiedClaim(BaseModel):
    """Single atomic factual claim verified against retrieved context chunks."""

    claim_id: int
    claim_text: str
    verdict: Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    supporting_chunk_index: int | None = None
    supporting_quote: str | None = None
    explanation: str
    # v2.0 dual-verifier consensus telemetry
    gemini_verdict: Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"] | None = None
    gemini_confidence: float | None = None
    local_nli_verdict: Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"] | None = None
    local_nli_confidence: float | None = None
    verifiers_agree: bool | None = None
    # v2.5 MC Dropout epistemic uncertainty & selective escalation telemetry
    epistemic_uncertainty: float | None = None
    predictive_entropy: float | None = None
    escalated_to_gemini: bool | None = None
    verified_by: Literal[
        "local_deberta", "gemini_escalated", "dual_consensus", "gemini_llm", "local_nli"
    ] | None = None


class AuditReport(BaseModel):
    """Stage 6 atomic claim decomposition and hallucination audit summary."""

    claims: list[VerifiedClaim] = Field(default_factory=list)
    supported_count: int = 0
    partially_supported_count: int = 0
    unsupported_count: int = 0
    faithfulness_score: float = Field(default=1.0, ge=0.0, le=1.0)
    hallucination_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    is_abstention: bool = False
    auditor_mode: str = "gemini_llm"
    cohens_kappa: float | None = None
    agreement_rate: float | None = None
    local_nli_latency_ms: float | None = None
    local_verified_count: int = 0
    escalated_count: int = 0
    api_calls_saved_pct: float | None = None
    mean_epistemic_uncertainty: float | None = None
    calibration_temperature: float | None = None


class TokenUsage(BaseModel):
    """Aggregated Gemini token consumption for a pipeline execution."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0

    def add(self, prompt_tokens: int, completion_tokens: int, total_tokens: int | None = None) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        computed_total = total_tokens if total_tokens is not None else prompt_tokens + completion_tokens
        self.total_tokens += computed_total
        self.llm_calls += 1


class StageTrace(BaseModel):
    """Completed trace entry for a single pipeline stage."""

    stage: str
    label: str
    status: Literal["completed", "skipped", "cancelled", "error"] = "completed"
    duration_ms: float = 0.0
    summary: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class SelfCorrectionDiffData(BaseModel):
    """Before-vs-after comparison payload when Stage 7 self-correction executes."""

    triggered: bool = False
    initial_draft: str
    final_answer: str
    initial_audit: AuditReport | None = None
    final_audit: AuditReport | None = None
    hallucination_reduction: float = 0.0
    initial_unsupported_claims: int = 0
    final_unsupported_claims: int = 0
    removed_or_fixed_claims: int = 0


class QueryResponse(BaseModel):
    """Complete glass-box output of a VeriTrace query execution."""

    query: str
    resolved_query: str | None = None
    config: PipelineConfig
    query_plan: QueryPlan | None = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    crag_evaluation: CragEvaluation | None = None
    initial_draft: str
    final_answer: str
    initial_audit: AuditReport | None = None
    final_audit: AuditReport | None = None
    self_correction: SelfCorrectionDiffData | None = None
    is_abstention: bool = False
    outside_knowledge_base: bool = False
    history_id: str | None = None
    stages: list[StageTrace] = Field(default_factory=list)
    total_latency_ms: float
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    model_used: str


# Alias matching specification nomenclature
FinalAnswer = QueryResponse


class TraceEvent(BaseModel):
    """Server-Sent Event emitted during live query execution."""

    type: Literal[
        "stage_start",
        "stage_complete",
        "crag_rewrite",
        "audit_complete",
        "self_correction_triggered",
        "final_response",
        "error",
    ]
    stage: str | None = None
    label: str | None = None
    timestamp: str | None = None
    duration_ms: float | None = None
    summary: str | None = None
    payload: dict[str, Any] | None = None
    original_query: str | None = None
    rewritten_query: str | None = None
    initial_sufficiency: float | None = None
    phase: Literal["initial", "final"] | None = None
    audit: AuditReport | None = None
    unsupported_count: int | None = None
    initial_hallucination_rate: float | None = None
    response: QueryResponse | None = None
    message: str | None = None
