/** Complete strict TypeScript contracts mirroring VeriTrace v2.0 backend Pydantic v2 schemas. */

export type ChunkingStrategy = 'semantic' | 'fixed';
export type EmbeddingSource = 'base' | 'finetuned';
export type AuditorMode = 'selective_uncertainty' | 'dual_consensus' | 'local_nli' | 'gemini_llm';
export type GroundingMode = 'strict' | 'hybrid_assistant';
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
  | 'veritrace_full'
  | 'veritrace_finetuned';

export interface HealthResponse {
  status: string;
  version?: string;
  embedding_model: string;
  reranker_model: string;
  finetuned_embedder_ready?: boolean;
  local_nli_ready?: boolean;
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
  finetuned_dense: RetrieverCompareEntry[];
  finetuned_available: boolean;
  bm25_only: RetrieverCompareEntry[];
  hybrid_rrf: RetrieverCompareEntry[];
  hybrid_reranked: RetrieverCompareEntry[];
  timings_ms: Record<string, number>;
}

export interface ConversationTurn {
  query: string;
  answer_summary: string;
}

export interface PipelineConfig {
  mode: 'plain_llm' | 'rag';
  chunking_strategy: ChunkingStrategy;
  embedding_source: EmbeddingSource;
  auditor_mode: AuditorMode;
  grounding_mode: GroundingMode;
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
  embedding_source: 'finetuned',
  auditor_mode: 'selective_uncertainty',
  grounding_mode: 'strict',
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
  gemini_verdict?: ClaimVerdict | null;
  gemini_confidence?: number | null;
  local_nli_verdict?: ClaimVerdict | null;
  local_nli_confidence?: number | null;
  verifiers_agree?: boolean | null;
  epistemic_uncertainty?: number | null;
  predictive_entropy?: number | null;
  escalated_to_gemini?: boolean | null;
  verified_by?: 'local_deberta' | 'gemini_escalated' | 'dual_consensus' | 'gemini_llm' | 'local_nli' | null;
}

export interface AuditReport {
  claims: VerifiedClaim[];
  supported_count: number;
  partially_supported_count: number;
  unsupported_count: number;
  faithfulness_score: number;
  hallucination_rate: number;
  is_abstention: boolean;
  auditor_mode?: string;
  cohens_kappa?: number | null;
  agreement_rate?: number | null;
  local_nli_latency_ms?: number | null;
  local_verified_count?: number;
  escalated_count?: number;
  api_calls_saved_pct?: number | null;
  mean_epistemic_uncertainty?: number | null;
  calibration_temperature?: number | null;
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
  status: 'completed' | 'skipped' | 'cancelled' | 'error';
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
  resolved_query?: string | null;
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
  outside_knowledge_base?: boolean;
  history_id?: string | null;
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

export interface HistorySummaryItem {
  history_id: string;
  created_at: string;
  query: string;
  mode: string;
  embedding_source: string;
  auditor_mode: string;
  grounding_mode: string;
  faithfulness_score: number | null;
  hallucination_rate: number | null;
  cohens_kappa: number | null;
  total_latency_ms: number;
  total_tokens: number;
  is_abstention: boolean;
  outside_knowledge_base: boolean;
}

export interface EmbedderEpochMetric {
  epoch: number;
  train_loss: number;
  val_loss: number;
  recall_at_1: number;
  recall_at_5: number;
  mrr_at_5: number;
  ndcg_at_5?: number;
}

export interface EmbedderTrainingReport {
  model_name: string;
  base_model: string;
  loss_function: string;
  device: string;
  fp16_amp?: boolean;
  precision?: string;
  batch_size: number;
  mini_batch_size?: number;
  learning_rate: number;
  epochs_completed: number;
  best_epoch: number;
  train_samples: number;
  val_samples: number;
  corpus_pool_size: number;
  training_time_s: number;
  created_at: string;
  base_metrics: Record<string, number>;
  finetuned_metrics: Record<string, number>;
  scifact_ood_base?: Record<string, number>;
  scifact_ood_finetuned?: Record<string, number>;
  scifact_ood_lift?: Record<string, number>;
  veritrace_corpus_base?: Record<string, number>;
  veritrace_corpus_finetuned?: Record<string, number>;
  veritrace_corpus_lift?: Record<string, number>;
  lift: Record<string, number>;
  epochs: EmbedderEpochMetric[];
}

export interface NliEpochMetric {
  epoch: number;
  train_loss: number;
  val_loss: number;
  val_accuracy: number;
  val_macro_f1: number;
  val_binary_auroc?: number;
}

export interface ReliabilityBin {
  bin_center: number;
  confidence: number;
  accuracy: number;
  count: number;
}

export interface CalibrationReport {
  temperature: number;
  nll_before: number;
  nll_after: number;
  ece_before: number;
  ece_after: number;
  ece_reduction: number;
  brier_before: number;
  brier_after: number;
  reliability_bins_before: ReliabilityBin[];
  reliability_bins_after: ReliabilityBin[];
}

export interface NliBenchmarkMetrics {
  n_samples: number;
  accuracy: number;
  three_class_accuracy: number;
  macro_f1: number;
  binary_hallucination_f1: number;
  binary_hallucination_auroc: number;
  ece: number;
  brier_score: number;
  confusion_matrix: number[][];
}

export interface NliTrainingReport {
  model_name: string;
  base_model: string;
  training_method?: string;
  trainable_params?: number;
  total_params?: number;
  loss_function: string;
  labels: ClaimVerdict[];
  device: string;
  fp16_amp?: boolean;
  precision?: string;
  batch_size: number;
  micro_batch_size?: number;
  learning_rate: number;
  epochs_completed: number;
  best_epoch: number;
  train_samples: number;
  val_samples: number;
  training_time_s: number;
  created_at: string;
  best_accuracy: number;
  best_macro_f1: number;
  best_val_loss: number;
  confusion_matrix: number[][];
  per_class: Record<string, { precision: number; recall: number; f1: number; support: number }>;
  calibration?: CalibrationReport;
  benchmarks?: {
    zero_shot_ragtruth_baseline?: NliBenchmarkMetrics;
    zero_shot_halueval_baseline?: NliBenchmarkMetrics;
    ragtruth_test: NliBenchmarkMetrics;
    scifact_ood: NliBenchmarkMetrics;
    halueval_ood: NliBenchmarkMetrics;
  };
  epochs: NliEpochMetric[];
}

export interface DatasetManifest {
  created_at: string;
  seed: number;
  corpus_chunk_count: number;
  eval_questions_checked: number;
  zero_leakage_verified: boolean;
  retrieval_triplets: {
    total: number;
    train: number;
    val: number;
    rejected_for_leakage: number;
    max_eval_similarity: number;
  };
  nli_claims: {
    total: number;
    train: number;
    val: number;
    class_counts: Record<string, number>;
    perturbation_counts: Record<string, number>;
    rejected_for_leakage: number;
    max_eval_similarity: number;
  };
}

export interface TrainingStatusResponse {
  finetuned_embedder_ready: boolean;
  local_nli_ready: boolean;
  dataset_manifest: DatasetManifest | null;
  embedder_report: EmbedderTrainingReport | null;
  nli_report: NliTrainingReport | null;
}

export interface NliPredictResponse {
  verdict: ClaimVerdict;
  confidence: number;
  epistemic_uncertainty?: number;
  predictive_entropy?: number;
  should_escalate?: boolean;
  calibration_temperature?: number;
  mc_passes?: number;
  probabilities: Record<ClaimVerdict, number>;
  latency_ms: number;
  device: string;
}

export interface TrainingStreamEvent {
  type: 'stage' | 'dataset_ready' | 'epoch' | 'model_complete' | 'training_complete' | 'cancelled' | 'error';
  stage?: string;
  message?: string;
  model?: 'embedder' | 'nli';
  data?: EmbedderEpochMetric | NliEpochMetric;
  manifest?: DatasetManifest;
  report?: EmbedderTrainingReport | NliTrainingReport;
  dataset_manifest?: DatasetManifest;
  embedder_report?: EmbedderTrainingReport;
  nli_report?: NliTrainingReport;
}

export interface GraphNodeChunk {
  chunk_id: string;
  filename: string;
  section_heading: string;
  snippet: string;
}

export interface GraphNode {
  id: string;
  label: string;
  category: string;
  primary_doc: string;
  documents: string[];
  color: string;
  is_bridge: boolean;
  mention_count: number;
  degree: number;
  x: number;
  y: number;
  chunks: GraphNodeChunk[];
}

export interface GraphEdge {
  source: string;
  target: string;
  weight: number;
  shared_chunks: number;
  shared_docs: string[];
  cross_document: boolean;
}

export interface KnowledgeGraphResponse {
  created_at: string;
  document_count: number;
  node_count: number;
  edge_count: number;
  cross_doc_edge_count: number;
  documents: { filename: string; color: string }[];
  nodes: GraphNode[];
  edges: GraphEdge[];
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
  cohens_kappa?: number | null;
  verifier_agreement_rate?: number | null;
  api_calls_saved_pct?: number | null;
  local_verified_count?: number;
  escalated_count?: number;
  mean_epistemic_uncertainty?: number | null;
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
  mean_cohens_kappa?: number | null;
  mean_verifier_agreement?: number | null;
  mean_api_calls_saved_pct?: number | null;
  mean_epistemic_uncertainty?: number | null;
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
