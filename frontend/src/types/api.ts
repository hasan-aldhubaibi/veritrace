/** Complete strict TypeScript contracts mirroring VeriTrace backend Pydantic v2 schemas. */

export type ChunkingStrategy = 'semantic' | 'fixed';
export type FileType = 'pdf' | 'md' | 'txt';
export type CragGradeLabel = 'RELEVANT' | 'AMBIGUOUS' | 'IRRELEVANT';
export type ClaimVerdict = 'SUPPORTED' | 'PARTIALLY_SUPPORTED' | 'UNSUPPORTED';
export type QuestionCategory =
  | 'single_hop'
  | 'numerical_exact'
  | 'multi_hop'
  | 'unanswerable_trap';
export type EvalConfigName =
  | 'plain_llm'
  | 'naive_rag'
  | 'hybrid_rerank_rag'
  | 'crag_rag'
  | 'veritrace_full';

export interface HealthResponse {
  status: string;
  embedding_model: string;
  reranker_model: string;
  device: string;
  models_loaded: boolean;
  gemini_fast_model: string;
  gemini_strong_model: string;
  api_key_configured: boolean;
  document_count: number;
  semantic_chunk_count: number;
  fixed_chunk_count: number;
}

export interface Chunk {
  chunk_id: string;
  doc_id: string;
  filename: string;
  title: string;
  strategy: ChunkingStrategy;
  chunk_index: number;
  page_number: number | null;
  section_heading: string;
  text: string;
  context_text: string;
  word_count: number;
  char_count: number;
  token_estimate: number;
}

export interface DocumentMetadata {
  doc_id: string;
  filename: string;
  title: string;
  file_type: FileType;
  size_bytes: number;
  semantic_chunk_count: number;
  fixed_chunk_count: number;
  page_count: number;
  uploaded_at: string;
  corpus_tag: string;
  sha256: string;
}

export interface UploadResponse {
  document: DocumentMetadata;
  preview_chunks: Chunk[];
  skipped: boolean;
  message: string;
}

export interface LoadCorpusResponse {
  loaded_count: number;
  skipped_count: number;
  documents: DocumentMetadata[];
  message: string;
}

export interface DocumentChunksResponse {
  document: DocumentMetadata;
  strategy: ChunkingStrategy;
  chunks: Chunk[];
}

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  filename: string;
  title: string;
  section_heading: string;
  page_number: number | null;
  chunk_index: number;
  text: string;
  rank: number;
  dense_score: number | null;
  dense_rank: number | null;
  bm25_score: number | null;
  bm25_rank: number | null;
  rrf_score: number | null;
  rrf_rank: number | null;
  rerank_score: number | null;
  crag_grade: CragGradeLabel | null;
  crag_reason: string | null;
  matched_sub_queries: string[];
}

export interface RetrieverCompareEntry {
  chunk: RetrievedChunk;
  rank_shift_vs_dense: number | null;
  rank_shift_vs_bm25: number | null;
}

export interface RetrieverCompareResponse {
  query: string;
  strategy: ChunkingStrategy;
  dense_only: RetrieverCompareEntry[];
  bm25_only: RetrieverCompareEntry[];
  hybrid_rrf: RetrieverCompareEntry[];
  hybrid_reranked: RetrieverCompareEntry[];
  timings_ms: Record<string, number>;
}

export interface PipelineConfig {
  mode: 'plain_llm' | 'rag';
  chunking_strategy: ChunkingStrategy;
  use_bm25: boolean;
  use_reranker: boolean;
  use_query_decomposition: boolean;
  use_crag: boolean;
  use_claim_verification: boolean;
  use_self_correction: boolean;
  top_k_retrieve: number;
  top_k_final: number;
  crag_threshold: number;
  hallucination_threshold: number;
  max_crag_retries: number;
}

export const DEFAULT_PIPELINE_CONFIG: PipelineConfig = {
  mode: 'rag',
  chunking_strategy: 'semantic',
  use_bm25: true,
  use_reranker: true,
  use_query_decomposition: true,
  use_crag: true,
  use_claim_verification: true,
  use_self_correction: true,
  top_k_retrieve: 20,
  top_k_final: 5,
  crag_threshold: 0.6,
  hallucination_threshold: 0.15,
  max_crag_retries: 1,
};

export interface QueryPlan {
  query_type: 'SIMPLE_FACT' | 'MULTI_HOP_REASONING' | 'COMPARISON' | 'OUT_OF_SCOPE';
  reasoning: string;
  sub_queries: string[];
}

export interface ChunkGrade {
  chunk_index: number;
  grade: CragGradeLabel;
  reason: string;
}

export interface CragEvaluation {
  grades: ChunkGrade[];
  evidence_sufficiency_score: number;
  relevant_count: number;
  ambiguous_count: number;
  irrelevant_count: number;
  triggered_rewrite: boolean;
  rewritten_query: string | null;
  insufficient_evidence: boolean;
}

export interface VerifiedClaim {
  claim_id: number;
  claim_text: string;
  verdict: ClaimVerdict;
  confidence: number;
  supporting_chunk_index: number | null;
  supporting_quote: string | null;
  explanation: string;
}

export interface AuditReport {
  claims: VerifiedClaim[];
  supported_count: number;
  partially_supported_count: number;
  unsupported_count: number;
  faithfulness_score: number;
  hallucination_rate: number;
  is_abstention: boolean;
}

export interface TokenUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  llm_calls: number;
}

export interface StageTrace {
  stage: string;
  label: string;
  status: 'completed' | 'skipped' | 'error';
  duration_ms: number;
  summary: string;
  payload: Record<string, unknown>;
}

export interface SelfCorrectionDiffData {
  triggered: boolean;
  initial_draft: string;
  final_answer: string;
  initial_audit: AuditReport | null;
  final_audit: AuditReport | null;
  hallucination_reduction: number;
  initial_unsupported_claims: number;
  final_unsupported_claims: number;
  removed_or_fixed_claims: number;
}

export interface QueryResponse {
  query: string;
  config: PipelineConfig;
  query_plan: QueryPlan | null;
  retrieved_chunks: RetrievedChunk[];
  crag_evaluation: CragEvaluation | null;
  initial_draft: string;
  final_answer: string;
  initial_audit: AuditReport | null;
  final_audit: AuditReport | null;
  self_correction: SelfCorrectionDiffData | null;
  is_abstention: boolean;
  stages: StageTrace[];
  total_latency_ms: number;
  token_usage: TokenUsage;
  model_used: string;
}

export interface TraceEvent {
  type:
    | 'stage_start'
    | 'stage_complete'
    | 'crag_rewrite'
    | 'audit_complete'
    | 'self_correction_triggered'
    | 'final_response'
    | 'error';
  stage?: string;
  label?: string;
  timestamp?: string;
  duration_ms?: number;
  summary?: string;
  payload?: Record<string, unknown>;
  original_query?: string;
  rewritten_query?: string;
  initial_sufficiency?: number;
  phase?: 'initial' | 'final';
  audit?: AuditReport;
  unsupported_count?: number;
  initial_hallucination_rate?: number;
  response?: QueryResponse;
  message?: string;
}

export interface BenchmarkQuestion {
  id: string;
  category: QuestionCategory;
  question: string;
  ground_truth_answer: string;
  expected_docs: string[];
  required_evidence_phrases: string[];
  is_unanswerable: boolean;
}

export interface DatasetInfoResponse {
  total: number;
  category_counts: Record<string, number>;
  questions: BenchmarkQuestion[];
}

export interface RetrievalMetrics {
  recall_at_5: number | null;
  precision_at_5: number | null;
  mrr: number | null;
  ndcg_at_5: number | null;
}

export interface QuestionResult {
  question_id: string;
  category: QuestionCategory;
  question: string;
  ground_truth_answer: string;
  is_unanswerable: boolean;
  config_name: EvalConfigName;
  generated_answer: string;
  initial_draft: string;
  is_abstention: boolean;
  self_correction_triggered: boolean;
  crag_rewrite_triggered: boolean;
  retrieval_metrics: RetrievalMetrics;
  token_f1: number | null;
  rouge_l_f1: number | null;
  semantic_similarity: number | null;
  answer_accuracy: number | null;
  accuracy_reasoning: string;
  faithfulness_score: number;
  hallucination_rate: number;
  abstention_correct: boolean | null;
  initial_unsupported_claims: number;
  final_unsupported_claims: number;
  latency_s: number;
  total_tokens: number;
  prompt_tokens: number;
  completion_tokens: number;
  retrieved_doc_names: string[];
  from_cache: boolean;
}

export interface ConfigSummary {
  config_name: EvalConfigName;
  display_name: string;
  description: string;
  question_count: number;
  answerable_count: number;
  unanswerable_count: number;
  recall_at_5: number | null;
  precision_at_5: number | null;
  mrr: number | null;
  ndcg_at_5: number | null;
  token_f1: number;
  rouge_l_f1: number;
  semantic_similarity: number;
  answer_accuracy: number;
  answer_accuracy_std: number;
  faithfulness_score: number;
  faithfulness_std: number;
  hallucination_rate: number;
  hallucination_std: number;
  abstention_accuracy: number | null;
  self_correction_recovery_rate: number | null;
  self_correction_triggers: number;
  crag_rewrite_triggers: number;
  mean_latency_s: number;
  p95_latency_s: number;
  mean_tokens_per_query: number;
  category_accuracy: Record<string, number>;
}

export interface AblationReport {
  run_id: string;
  created_at: string;
  dataset_size: number;
  configs_evaluated: EvalConfigName[];
  model_fast: string;
  model_strong: string;
  summaries: ConfigSummary[];
  results: QuestionResult[];
  deltas: Record<string, number>;
}

export interface EvalStreamEvent {
  type:
    | 'eval_start'
    | 'question_start'
    | 'question_complete'
    | 'config_complete'
    | 'eval_complete'
    | 'error';
  total_tasks?: number;
  configs?: EvalConfigName[];
  question_count?: number;
  config_name?: EvalConfigName;
  display_name?: string;
  question_id?: string;
  question_index?: number;
  question_total?: number;
  category?: QuestionCategory;
  completed?: number;
  elapsed_s?: number;
  eta_s?: number;
  from_cache?: boolean;
  answer_accuracy?: number | null;
  faithfulness_score?: number;
  hallucination_rate?: number;
  abstention_correct?: boolean | null;
  summary?: ConfigSummary;
  report?: AblationReport;
  message?: string;
}
