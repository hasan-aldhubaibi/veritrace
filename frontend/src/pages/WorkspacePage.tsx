import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  CornerDownLeft,
  History,
  Loader2,
  MessageSquarePlus,
  Sparkles,
  StopCircle,
  Trash2,
} from 'lucide-react';
import { DocumentSidebar } from '../components/workspace/DocumentSidebar';
import { EvidenceInspector } from '../components/workspace/EvidenceInspector';
import {
  ExecutionTrace,
  type CragRewriteNotice,
  type LiveStageItem,
  type SelfCorrectionNotice,
} from '../components/workspace/ExecutionTrace';
import { PipelineToggles } from '../components/workspace/PipelineToggles';
import { SelfCorrectionDiff } from '../components/workspace/SelfCorrectionDiff';
import { VerifiedAnswerCard } from '../components/workspace/VerifiedAnswerCard';
import {
  clearHistory,
  fetchHistory,
  fetchHistoryItem,
  isAbortError,
  streamQuery,
} from '../services/apiClient';
import {
  DEFAULT_PIPELINE_CONFIG,
  type ConversationTurn,
  type DocumentMetadata,
  type HistorySummaryItem,
  type PipelineConfig,
  type QueryResponse,
  type VerifiedClaim,
} from '../types/api';

interface WorkspacePageProps {
  documents: DocumentMetadata[];
  onRefreshDocuments: () => Promise<void>;
  pendingQuery?: string | null;
  onConsumePendingQuery?: () => void;
}

const DEMO_PROMPTS: { tag: string; color: string; query: string }[] = [
  {
    tag: 'Single-Hop',
    color: 'bg-indigo-500/10 text-indigo-400 border-indigo-500/25',
    query:
      'Why is the query-key dot product divided by the square root of d_k in scaled dot-product attention?',
  },
  {
    tag: 'Numerical Exact',
    color: 'bg-teal-500/10 text-teal-400 border-teal-500/25',
    query:
      'For a 70B-class FP16 model with 80 layers, 64 query heads, and head dimension 128, what is the KV-cache memory per token and for an 8,192-token sequence under MHA vs GQA with 8 KV heads?',
  },
  {
    tag: 'Multi-Hop (2 Docs)',
    color: 'bg-violet-500/10 text-violet-400 border-violet-500/25',
    query:
      'How do Grouped-Query Attention (GQA) at the model architecture level and vLLM PagedAttention at the serving allocator level jointly mitigate KV-cache memory bottlenecks?',
  },
  {
    tag: 'Unanswerable Trap',
    color: 'bg-amber-500/10 text-amber-400 border-amber-500/25',
    query:
      'What exact MMLU-Pro benchmark score and total pretraining token count are reported in the provided documents for Llama-4 Scout?',
  },
];

export const WorkspacePage: React.FC<WorkspacePageProps> = ({
  documents,
  onRefreshDocuments,
  pendingQuery,
  onConsumePendingQuery,
}) => {
  const [config, setConfig] = useState<PipelineConfig>({ ...DEFAULT_PIPELINE_CONFIG });
  const [query, setQuery] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [stages, setStages] = useState<LiveStageItem[]>([]);
  const [cragNotice, setCragNotice] = useState<CragRewriteNotice | null>(null);
  const [scNotice, setScNotice] = useState<SelfCorrectionNotice | null>(null);
  const [response, setResponse] = useState<QueryResponse | null>(null);
  const [selectedClaim, setSelectedClaim] = useState<VerifiedClaim | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // v2.0 Session History & Multi-Turn Follow-Up Coreference
  const [showHistory, setShowHistory] = useState(false);
  const [historyItems, setHistoryItems] = useState<HistorySummaryItem[]>([]);
  const [useCoref, setUseCoref] = useState(false);
  const [turns, setTurns] = useState<ConversationTurn[]>([]);

  const abortRef = useRef<AbortController | null>(null);
  const runIdRef = useRef(0);

  const loadHistory = useCallback(async () => {
    try {
      const rows = await fetchHistory(25);
      setHistoryItems(rows);
    } catch {
      /* ignore silent history fetch errors */
    }
  }, []);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  const handleRunQuery = useCallback(
    async (overrideQuery?: string): Promise<void> => {
      const q = (overrideQuery ?? query).trim();
      if (!q || isStreaming) return;
      if (overrideQuery) setQuery(overrideQuery);

      abortRef.current?.abort();
      const runId = ++runIdRef.current;
      const controller = new AbortController();
      abortRef.current = controller;

      setIsStreaming(true);
      setErrorMsg(null);
      setStages([]);
      setCragNotice(null);
      setScNotice(null);
      setResponse(null);
      setSelectedClaim(null);

      try {
        await streamQuery(
          q,
          config,
          (event) => {
            if (runId !== runIdRef.current || controller.signal.aborted) return;
            if (event.type === 'stage_start' && event.stage) {
              setStages((prev) => [
                ...prev,
                {
                  stage: event.stage!,
                  label: event.label || event.stage!,
                  status: 'running',
                },
              ]);
            } else if (event.type === 'stage_complete' && event.stage) {
              setStages((prev) =>
                prev.map((s) =>
                  s.stage === event.stage
                    ? {
                        ...s,
                        label: event.label || s.label,
                        status:
                          event.summary?.toLowerCase().includes('bypassed') ||
                          event.summary?.toLowerCase().includes('disabled')
                            ? 'skipped'
                            : 'completed',
                        duration_ms: event.duration_ms,
                        summary: event.summary,
                        payload: event.payload,
                      }
                    : s,
                ),
              );
            } else if (event.type === 'crag_rewrite' && event.rewritten_query) {
              setCragNotice({
                original_query: event.original_query || q,
                rewritten_query: event.rewritten_query,
                initial_sufficiency: event.initial_sufficiency ?? 0,
              });
            } else if (event.type === 'self_correction_triggered') {
              setScNotice({
                unsupported_count: event.unsupported_count ?? 0,
                initial_hallucination_rate: event.initial_hallucination_rate ?? 0,
              });
            } else if (event.type === 'final_response' && event.response) {
              setResponse(event.response);
              setTurns((prev) => [
                ...prev.slice(-4),
                {
                  query: event.response!.resolved_query || event.response!.query,
                  answer_summary: event.response!.final_answer.slice(0, 260),
                },
              ]);
              void loadHistory();
            } else if (event.type === 'error') {
              setErrorMsg(event.message || 'Pipeline execution failed.');
            }
          },
          controller.signal,
          {
            conversation_history: useCoref ? turns : [],
            use_coreference_rewrite: useCoref,
            record_history: true,
          },
        );
      } catch (err) {
        if (runId !== runIdRef.current || isAbortError(err, controller.signal)) {
          return;
        }
        setErrorMsg(err instanceof Error ? err.message : 'Streaming connection failed.');
      } finally {
        if (runId === runIdRef.current) {
          setIsStreaming(false);
          abortRef.current = null;
        }
      }
    },
    [config, isStreaming, loadHistory, query, turns, useCoref],
  );

  useEffect(() => {
    if (pendingQuery) {
      setQuery(pendingQuery);
      onConsumePendingQuery?.();
    }
  }, [pendingQuery, onConsumePendingQuery]);

  const handleStop = (e: React.MouseEvent<HTMLButtonElement>): void => {
    e.preventDefault();
    e.stopPropagation();
    runIdRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setStages((prev) =>
      prev.map((s) =>
        s.status === 'running'
          ? { ...s, status: 'cancelled', summary: 'Cancelled by user' }
          : s,
      ),
    );
  };

  const handleRestoreRun = async (historyId: string): Promise<void> => {
    try {
      const saved = await fetchHistoryItem(historyId);
      setQuery(saved.query);
      setResponse(saved);
      setStages(saved.stages);
      setCragNotice(
        saved.crag_evaluation?.triggered_rewrite && saved.crag_evaluation.rewritten_query
          ? {
              original_query: saved.query,
              rewritten_query: saved.crag_evaluation.rewritten_query,
              initial_sufficiency: saved.crag_evaluation.evidence_sufficiency_score,
            }
          : null,
      );
      setScNotice(
        saved.self_correction?.triggered
          ? {
              unsupported_count: saved.self_correction.initial_unsupported_claims,
              initial_hallucination_rate: saved.self_correction.initial_audit?.hallucination_rate ?? 0,
            }
          : null,
      );
      setSelectedClaim(null);
      setErrorMsg(null);
    } catch {
      /* ignore restore error */
    }
  };

  const handleClearHistory = async (): Promise<void> => {
    try {
      await clearHistory();
      setHistoryItems([]);
    } catch {
      /* ignore */
    }
  };

  return (
    <div className="max-w-[1720px] mx-auto px-4 sm:px-6 py-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* Left Sidebar: Corpus + Live Pipeline Switches + Recent Runs */}
      <aside className="lg:col-span-3 space-y-4">
        <DocumentSidebar documents={documents} onRefresh={onRefreshDocuments} />
        <PipelineToggles config={config} onChange={setConfig} disabled={isStreaming} />

        {/* Collapsible Recent Runs History Drawer */}
        <div className="rounded-2xl border border-surface-border bg-surface-card p-3.5 space-y-2.5 shadow-sm">
          <div className="flex items-center justify-between">
            <button
              type="button"
              onClick={() => setShowHistory((p) => !p)}
              className="flex items-center gap-2 text-xs font-semibold text-content-primary"
            >
              <History className="w-4 h-4 text-accent-text" />
              Recent Runs ({historyItems.length})
            </button>
            {showHistory && historyItems.length > 0 && (
              <button
                type="button"
                onClick={() => void handleClearHistory()}
                title="Clear history"
                className="p-1 rounded text-content-muted hover:text-rose-400 hover:bg-rose-500/10"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
          {showHistory && (
            <div className="space-y-1.5 max-h-56 overflow-y-auto pr-0.5">
              {historyItems.length === 0 ? (
                <p className="text-[11px] text-content-muted py-2 text-center">
                  Completed queries are saved in SQLite history.
                </p>
              ) : (
                historyItems.map((item) => (
                  <button
                    key={item.history_id}
                    type="button"
                    onClick={() => void handleRestoreRun(item.history_id)}
                    className="w-full text-left p-2 rounded-xl border border-surface-border bg-surface-panel/60 hover:border-accent/40 transition-colors space-y-0.5"
                  >
                    <p className="text-[11px] font-medium text-content-primary truncate">
                      {item.query}
                    </p>
                    <div className="flex items-center gap-1.5 font-mono text-[10px] text-content-muted">
                      <span>{item.embedding_source === 'finetuned' ? 'FT' : 'Base'}</span>
                      <span>·</span>
                      <span>
                        {item.faithfulness_score !== null
                          ? `F:${Math.round(item.faithfulness_score * 100)}%`
                          : item.mode}
                      </span>
                      {item.cohens_kappa !== null && (
                        <>
                          <span>·</span>
                          <span className="text-accent-text">κ={item.cohens_kappa.toFixed(2)}</span>
                        </>
                      )}
                      <span>·</span>
                      <span>{(item.total_latency_ms / 1000).toFixed(1)}s</span>
                    </div>
                  </button>
                ))
              )}
            </div>
          )}
        </div>
      </aside>

      {/* Center Column: Query Console, Live Trace, Verified Answer, Self-Correction Diff */}
      <main className="lg:col-span-5 space-y-4">
        <div className="rounded-2xl border border-surface-border bg-surface-card p-4 space-y-3 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-accent-text" />
              <h1 className="text-sm font-semibold text-content-primary">
                Glass-Box Query Console
              </h1>
            </div>
            <span className="text-[10px] font-mono text-content-muted">
              {config.mode === 'plain_llm'
                ? 'Plain LLM Baseline'
                : `${config.embedding_source} · ${config.auditor_mode} · ${config.grounding_mode}`}
            </span>
          </div>

          {/* Non-form div container guarantees Stop button can never accidentally submit */}
          <div className="space-y-2.5">
            <textarea
              rows={3}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  void handleRunQuery();
                }
              }}
              placeholder="Ask a single-hop, numerical, multi-hop, or unanswerable test question..."
              className="w-full rounded-xl border border-surface-border bg-surface-input px-3.5 py-2.5 text-sm text-content-primary placeholder:text-content-placeholder focus:outline-none focus:ring-2 focus:ring-accent/40 focus:border-accent/60 resize-none"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-3">
                <label className="inline-flex items-center gap-1.5 text-[11px] text-content-muted cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={useCoref}
                    onChange={(e) => setUseCoref(e.target.checked)}
                    className="rounded border-surface-border text-accent focus:ring-accent"
                  />
                  <MessageSquarePlus className="w-3.5 h-3.5" />
                  Follow-up coreference ({turns.length})
                </label>
              </div>
              {isStreaming ? (
                <button
                  key="stop-query-btn"
                  type="button"
                  onClick={handleStop}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-semibold bg-rose-500/90 hover:bg-rose-500 text-white transition-colors"
                >
                  <StopCircle className="w-4 h-4" />
                  Stop
                </button>
              ) : (
                <button
                  key="run-query-btn"
                  type="button"
                  onClick={() => void handleRunQuery()}
                  disabled={!query.trim()}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-semibold bg-accent hover:bg-accent-hover disabled:opacity-45 text-accent-fg shadow-md shadow-black/20 transition-all"
                >
                  <CornerDownLeft className="w-3.5 h-3.5" />
                  Run Verified Query
                </button>
              )}
            </div>
          </div>

          {/* 4 Quick Demo Prompt Chips */}
          <div className="pt-2 border-t border-surface-border space-y-1.5">
            <p className="text-[11px] font-medium text-content-muted">Quick Demo Prompts:</p>
            <div className="flex flex-wrap gap-1.5">
              {DEMO_PROMPTS.map((chip) => (
                <button
                  key={chip.tag}
                  type="button"
                  disabled={isStreaming}
                  onClick={() => void handleRunQuery(chip.query)}
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border transition-all hover:opacity-90 disabled:opacity-50 ${chip.color}`}
                  title={chip.query}
                >
                  {chip.tag}
                </button>
              ))}
            </div>
          </div>
        </div>

        {errorMsg && (
          <div className="rounded-2xl border border-rose-500/35 bg-rose-500/10 p-4 text-xs text-rose-300 flex items-start gap-2.5">
            <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
            <div>
              <p className="font-semibold">Pipeline Error</p>
              <p className="mt-0.5">{errorMsg}</p>
            </div>
          </div>
        )}

        <ExecutionTrace
          stages={stages}
          cragNotice={cragNotice}
          selfCorrectionNotice={scNotice}
          isStreaming={isStreaming}
        />

        {response && (
          <>
            <VerifiedAnswerCard
              response={response}
              selectedClaim={selectedClaim}
              onSelectClaim={setSelectedClaim}
            />
            <SelfCorrectionDiff diff={response.self_correction} />
          </>
        )}

        {!response && !isStreaming && !errorMsg && (
          <div className="rounded-2xl border border-dashed border-surface-border-strong bg-surface-card/40 p-8 text-center text-xs text-content-muted space-y-2">
            <Loader2 className="w-6 h-6 mx-auto opacity-30" />
            <p className="font-medium text-content-secondary">Ready for Glass-Box Execution</p>
            <p>
              Use Fine-Tuned BGE-small + Dual Consensus (Gemini + Local PyTorch NLI) to audit every
              generated claim in real time.
            </p>
          </div>
        )}
      </main>

      {/* Right Column: Evidence Inspector */}
      <aside className="lg:col-span-4 lg:sticky lg:top-20">
        <EvidenceInspector
          chunks={response?.retrieved_chunks ?? []}
          selectedClaim={selectedClaim}
        />
      </aside>
    </div>
  );
};
