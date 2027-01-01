import React, { useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Columns3,
  Loader2,
  Play,
  StopCircle,
} from 'lucide-react';
import { MathMarkdown } from '../components/common/MathMarkdown';
import { isAbortError, streamQuery } from '../services/apiClient';
import {
  DEFAULT_PIPELINE_CONFIG,
  type PipelineConfig,
  type QueryResponse,
} from '../types/api';

interface ArenaLaneSpec {
  id: 'plain' | 'naive' | 'veritrace_ft';
  title: string;
  subtitle: string;
  badgeColor: string;
  config: PipelineConfig;
}

const ARENA_LANES: ArenaLaneSpec[] = [
  {
    id: 'plain',
    title: 'Plain LLM',
    subtitle: 'No Retrieval · Raw Parametric Knowledge',
    badgeColor: 'bg-rose-500/15 text-rose-400 border-rose-500/25',
    config: {
      ...DEFAULT_PIPELINE_CONFIG,
      mode: 'plain_llm',
      embedding_source: 'base',
      auditor_mode: 'gemini_llm',
      use_bm25: false,
      use_reranker: false,
      use_query_decomposition: false,
      use_crag: false,
      use_claim_verification: false,
      use_self_correction: false,
    },
  },
  {
    id: 'naive',
    title: 'Naive RAG',
    subtitle: 'Fixed 1000-char Chunks · Dense Only',
    badgeColor: 'bg-amber-500/15 text-amber-400 border-amber-500/25',
    config: {
      ...DEFAULT_PIPELINE_CONFIG,
      mode: 'rag',
      chunking_strategy: 'fixed',
      embedding_source: 'base',
      auditor_mode: 'gemini_llm',
      use_bm25: false,
      use_reranker: false,
      use_query_decomposition: false,
      use_crag: false,
      use_claim_verification: false,
      use_self_correction: false,
    },
  },
  {
    id: 'veritrace_ft',
    title: 'VeriTrace Full + Fine-Tuned',
    subtitle: 'FT BGE-small + RRF + Rerank + CRAG + Dual Consensus',
    badgeColor: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/25',
    config: {
      ...DEFAULT_PIPELINE_CONFIG,
      mode: 'rag',
      chunking_strategy: 'semantic',
      embedding_source: 'finetuned',
      auditor_mode: 'dual_consensus',
      use_bm25: true,
      use_reranker: true,
      use_query_decomposition: true,
      use_crag: true,
      use_claim_verification: true,
      use_self_correction: true,
    },
  },
];

const ARENA_PRESETS = [
  'How do Grouped-Query Attention (GQA) and vLLM PagedAttention jointly reduce KV-cache memory?',
  'What exact MMLU-Pro score and pretraining token count are reported in the documents for Llama-4 Scout?',
  'By how many bits/param does QLoRA Double Quantization reduce metadata overhead on a 65B model?',
];

interface LaneState {
  status: 'idle' | 'running' | 'done' | 'cancelled' | 'error';
  activeStage: string;
  completedCount: number;
  response: QueryResponse | null;
  error: string | null;
}

const initialLaneState = (): LaneState => ({
  status: 'idle',
  activeStage: '',
  completedCount: 0,
  response: null,
  error: null,
});

export const ArenaPage: React.FC = () => {
  const [query, setQuery] = useState(ARENA_PRESETS[0]);
  const [running, setRunning] = useState(false);
  const [lanes, setLanes] = useState<Record<string, LaneState>>({
    plain: initialLaneState(),
    naive: initialLaneState(),
    veritrace_ft: initialLaneState(),
  });

  const abortRefs = useRef<AbortController[]>([]);
  const runIdRef = useRef(0);

  const handleStopAll = (e?: React.MouseEvent<HTMLButtonElement>): void => {
    if (e) {
      e.preventDefault();
      e.stopPropagation();
    }
    runIdRef.current += 1;
    for (const ctrl of abortRefs.current) {
      ctrl.abort();
    }
    abortRefs.current = [];
    setRunning(false);
    setLanes((prev) => {
      const next: Record<string, LaneState> = { ...prev };
      for (const key of Object.keys(next)) {
        if (next[key].status === 'running') {
          next[key] = { ...next[key], status: 'cancelled', activeStage: 'Cancelled by user' };
        }
      }
      return next;
    });
  };

  const handleRunArena = async (overrideQuery?: string): Promise<void> => {
    const q = (overrideQuery ?? query).trim();
    if (!q || running) return;
    if (overrideQuery) setQuery(overrideQuery);

    handleStopAll();
    const runId = ++runIdRef.current;
    const controllers = ARENA_LANES.map(() => new AbortController());
    abortRefs.current = controllers;

    setRunning(true);
    setLanes({
      plain: { ...initialLaneState(), status: 'running', activeStage: 'Starting...' },
      naive: { ...initialLaneState(), status: 'running', activeStage: 'Starting...' },
      veritrace_ft: { ...initialLaneState(), status: 'running', activeStage: 'Starting...' },
    });

    await Promise.allSettled(
      ARENA_LANES.map(async (lane, idx) => {
        const ctrl = controllers[idx];
        try {
          await streamQuery(
            q,
            lane.config,
            (ev) => {
              if (runId !== runIdRef.current || ctrl.signal.aborted) return;
              if (ev.type === 'stage_start') {
                setLanes((prev) => ({
                  ...prev,
                  [lane.id]: {
                    ...prev[lane.id],
                    activeStage: ev.label || ev.stage || 'Working...',
                  },
                }));
              } else if (ev.type === 'stage_complete') {
                setLanes((prev) => ({
                  ...prev,
                  [lane.id]: {
                    ...prev[lane.id],
                    completedCount: prev[lane.id].completedCount + 1,
                  },
                }));
              } else if (ev.type === 'final_response' && ev.response) {
                setLanes((prev) => ({
                  ...prev,
                  [lane.id]: {
                    ...prev[lane.id],
                    status: 'done',
                    activeStage: 'Completed',
                    response: ev.response!,
                  },
                }));
              } else if (ev.type === 'error') {
                setLanes((prev) => ({
                  ...prev,
                  [lane.id]: {
                    ...prev[lane.id],
                    status: 'error',
                    error: ev.message || 'Pipeline failed',
                  },
                }));
              }
            },
            ctrl.signal,
            { record_history: lane.id === 'veritrace_ft' },
          );
        } catch (err) {
          if (runId !== runIdRef.current || isAbortError(err, ctrl.signal)) return;
          setLanes((prev) => ({
            ...prev,
            [lane.id]: {
              ...prev[lane.id],
              status: 'error',
              error: err instanceof Error ? err.message : 'Stream failed',
            },
          }));
        }
      }),
    );

    if (runId === runIdRef.current) {
      setRunning(false);
      abortRefs.current = [];
    }
  };

  return (
    <div className="max-w-[1720px] mx-auto px-4 sm:px-6 py-5 space-y-5">
      {/* Arena Header & Controls */}
      <div className="rounded-2xl border border-surface-border bg-surface-card p-5 space-y-3.5 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h1 className="text-base font-bold text-content-primary flex items-center gap-2">
              <Columns3 className="w-5 h-5 text-accent-text" />
              Side-by-Side Live Arena
            </h1>
            <p className="text-xs text-content-muted mt-0.5">
              Stream <strong>Plain LLM</strong>, <strong>Naive RAG</strong>, and{' '}
              <strong>VeriTrace Full + Fine-Tuned Models (Dual Consensus)</strong> simultaneously on
              the exact same prompt.
            </p>
          </div>
          {running ? (
            <button
              key="arena-stop-btn"
              type="button"
              onClick={handleStopAll}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-rose-500/90 hover:bg-rose-500 text-white transition-colors"
            >
              <StopCircle className="w-4 h-4" />
              Stop All
            </button>
          ) : (
            <button
              key="arena-run-btn"
              type="button"
              disabled={!query.trim()}
              onClick={() => void handleRunArena()}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-accent hover:bg-accent-hover disabled:opacity-45 text-accent-fg shadow-md shadow-black/20 transition-all"
            >
              <Play className="w-3.5 h-3.5" />
              Run 3-Way Arena
            </button>
          )}
        </div>

        <textarea
          rows={2}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              void handleRunArena();
            }
          }}
          placeholder="Enter a question to compare Plain LLM vs Naive RAG vs VeriTrace+FT side-by-side..."
          className="w-full rounded-xl border border-surface-border bg-surface-input px-3.5 py-2.5 text-sm text-content-primary placeholder:text-content-placeholder focus:outline-none focus:ring-2 focus:ring-accent/40 resize-none"
        />

        <div className="flex flex-wrap gap-1.5 items-center">
          <span className="text-[11px] text-content-muted mr-1">Arena Presets:</span>
          {ARENA_PRESETS.map((p) => (
            <button
              key={p}
              type="button"
              disabled={running}
              onClick={() => void handleRunArena(p)}
              className="px-2.5 py-1 rounded-lg border border-surface-border bg-surface-panel text-[11px] text-content-secondary hover:border-accent/50 disabled:opacity-50 truncate max-w-md"
            >
              {p}
            </button>
          ))}
        </div>
      </div>

      {/* 3 Concurrent Columns */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 items-stretch">
        {ARENA_LANES.map((lane) => {
          const st = lanes[lane.id];
          const resp = st.response;
          const audit = resp?.final_audit;
          const citationsCount = resp
            ? new Set((resp.final_answer.match(/\[\d+\]/g) ?? [])).size
            : 0;

          return (
            <div
              key={lane.id}
              className="rounded-2xl border border-surface-border bg-surface-card flex flex-col overflow-hidden shadow-sm"
            >
              <div className="p-4 border-b border-surface-border bg-surface-panel/70 space-y-2.5">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <span className={`inline-flex px-2 py-0.5 rounded-md border text-[11px] font-semibold ${lane.badgeColor}`}>
                      {lane.title}
                    </span>
                    <p className="text-[11px] text-content-muted mt-1">{lane.subtitle}</p>
                  </div>
                  {st.status === 'running' && (
                    <Loader2 className="w-4 h-4 text-accent-text animate-spin shrink-0 mt-1" />
                  )}
                  {st.status === 'done' && (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-1" />
                  )}
                  {st.status === 'error' && (
                    <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-1" />
                  )}
                </div>

                {/* Live KPI Strip */}
                <div className="grid grid-cols-4 gap-1.5 text-center font-mono text-[10px]">
                  <div className="rounded-lg bg-surface-card border border-surface-border py-1.5">
                    <div className="text-content-muted">Faith</div>
                    <div className="font-bold text-content-primary">
                      {audit ? `${Math.round(audit.faithfulness_score * 100)}%` : '—'}
                    </div>
                  </div>
                  <div className="rounded-lg bg-surface-card border border-surface-border py-1.5">
                    <div className="text-content-muted">Halluc</div>
                    <div className="font-bold text-content-primary">
                      {audit ? `${Math.round(audit.hallucination_rate * 100)}%` : '—'}
                    </div>
                  </div>
                  <div className="rounded-lg bg-surface-card border border-surface-border py-1.5">
                    <div className="text-content-muted">Latency</div>
                    <div className="font-bold text-content-primary">
                      {resp ? `${(resp.total_latency_ms / 1000).toFixed(1)}s` : '—'}
                    </div>
                  </div>
                  <div className="rounded-lg bg-surface-card border border-surface-border py-1.5">
                    <div className="text-content-muted">Cites / κ</div>
                    <div className="font-bold text-accent-text">
                      {audit?.cohens_kappa !== null && audit?.cohens_kappa !== undefined
                        ? audit.cohens_kappa.toFixed(2)
                        : citationsCount > 0
                          ? citationsCount
                          : '—'}
                    </div>
                  </div>
                </div>
              </div>

              <div className="p-4 flex-1 space-y-3">
                {st.status === 'idle' && (
                  <p className="text-xs text-content-muted text-center py-10">
                    Click <strong>Run 3-Way Arena</strong> to stream this column.
                  </p>
                )}

                {st.status === 'running' && (
                  <div className="rounded-xl border border-accent/25 bg-accent/5 p-3 text-xs text-accent-text flex items-center gap-2">
                    <Loader2 className="w-4 h-4 animate-spin shrink-0" />
                    <span className="truncate">{st.activeStage} ({st.completedCount} stages done)</span>
                  </div>
                )}

                {st.status === 'cancelled' && (
                  <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 p-3 text-xs text-amber-400">
                    Cancelled by user.
                  </div>
                )}

                {st.status === 'error' && (
                  <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-400">
                    {st.error}
                  </div>
                )}

                {resp && (
                  <div className="space-y-3">
                    {resp.is_abstention && (
                      <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-[11px] font-semibold text-amber-400">
                        Calibrated Abstention Detected
                      </div>
                    )}
                    <div className="text-xs leading-relaxed text-content-primary">
                      <MathMarkdown content={resp.final_answer} />
                    </div>
                    {audit && audit.claims.length > 0 && (
                      <div className="pt-2 border-t border-surface-border flex flex-wrap gap-1.5 font-mono text-[10px]">
                        <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-400">
                          {audit.supported_count} supported
                        </span>
                        <span className="px-2 py-0.5 rounded bg-amber-500/15 text-amber-400">
                          {audit.partially_supported_count} partial
                        </span>
                        <span className="px-2 py-0.5 rounded bg-rose-500/15 text-rose-400">
                          {audit.unsupported_count} unsupported
                        </span>
                        {audit.agreement_rate !== null && audit.agreement_rate !== undefined && (
                          <span className="px-2 py-0.5 rounded bg-accent/15 text-accent-text">
                            NLI↔Gemini {Math.round(audit.agreement_rate * 100)}%
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
