import React, { useRef, useState } from 'react';
import { AlertCircle, CornerDownLeft, Loader2, Sparkles, StopCircle } from 'lucide-react';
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
import { streamQuery } from '../services/apiClient';
import {
  DEFAULT_PIPELINE_CONFIG,
  type DocumentMetadata,
  type PipelineConfig,
  type QueryResponse,
  type VerifiedClaim,
} from '../types/api';

interface WorkspacePageProps {
  documents: DocumentMetadata[];
  onRefreshDocuments: () => Promise<void>;
}

const DEMO_PROMPTS: { tag: string; color: string; query: string }[] = [
  {
    tag: 'Single-Hop',
    color: 'bg-blue-500/10 text-blue-600 dark:text-blue-400 border-blue-500/25',
    query:
      'Why is the query-key dot product divided by the square root of d_k in scaled dot-product attention?',
  },
  {
    tag: 'Numerical Exact',
    color: 'bg-teal-500/10 text-teal-600 dark:text-teal-400 border-teal-500/25',
    query:
      'For a 70B-class FP16 model with 80 layers, 64 query heads, and head dimension 128, what is the KV-cache memory per token and for an 8,192-token sequence under MHA vs GQA with 8 KV heads?',
  },
  {
    tag: 'Multi-Hop (2 Docs)',
    color: 'bg-purple-500/10 text-purple-600 dark:text-purple-400 border-purple-500/25',
    query:
      'How do Grouped-Query Attention (GQA) at the model architecture level and vLLM PagedAttention at the serving allocator level jointly mitigate KV-cache memory bottlenecks?',
  },
  {
    tag: 'Unanswerable Trap',
    color: 'bg-amber-500/10 text-amber-600 dark:text-amber-400 border-amber-500/25',
    query:
      'What exact MMLU-Pro benchmark score and total pretraining token count are reported in the provided documents for Llama-4 Scout?',
  },
];

export const WorkspacePage: React.FC<WorkspacePageProps> = ({
  documents,
  onRefreshDocuments,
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
  const abortRef = useRef<AbortController | null>(null);

  const handleRunQuery = async (overrideQuery?: string): Promise<void> => {
    const q = (overrideQuery ?? query).trim();
    if (!q || isStreaming) return;
    if (overrideQuery) setQuery(overrideQuery);

    abortRef.current?.abort();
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
          } else if (event.type === 'error') {
            setErrorMsg(event.message || 'Pipeline execution failed.');
          }
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setErrorMsg(err instanceof Error ? err.message : 'Streaming connection failed.');
      }
    } finally {
      setIsStreaming(false);
    }
  };

  const handleStop = (): void => {
    abortRef.current?.abort();
    setIsStreaming(false);
  };

  return (
    <div className="max-w-[1680px] mx-auto px-4 sm:px-6 py-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
      {/* Left Sidebar: Corpus + Live Pipeline Switches */}
      <aside className="lg:col-span-3 space-y-4">
        <DocumentSidebar documents={documents} onRefresh={onRefreshDocuments} />
        <PipelineToggles config={config} onChange={setConfig} disabled={isStreaming} />
      </aside>

      {/* Center Column: Query Input, Live Trace, Verified Answer, Self-Correction Diff */}
      <main className="lg:col-span-5 xl:col-span-5 space-y-4">
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-lab-900 p-4 space-y-3 shadow-sm">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-blue-500" />
              <h1 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                Glass-Box Query Console
              </h1>
            </div>
            <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
              {config.mode === 'plain_llm'
                ? 'Plain LLM Baseline'
                : `${config.chunking_strategy} · ${config.use_bm25 ? 'RRF' : 'Dense'}${config.use_reranker ? ' + Rerank' : ''}${config.use_crag ? ' + CRAG' : ''}${config.use_self_correction ? ' + Self-Correct' : ''}`}
            </span>
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleRunQuery();
            }}
            className="space-y-2.5"
          >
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
              className="w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-lab-950 px-3.5 py-2.5 text-sm text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-500/50 resize-none"
            />
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] text-slate-500 dark:text-slate-400">
                Press <kbd className="px-1 py-0.5 rounded bg-slate-200 dark:bg-slate-800 font-mono">Enter</kbd> to trace live
              </span>
              {isStreaming ? (
                <button
                  type="button"
                  onClick={handleStop}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white transition-colors"
                >
                  <StopCircle className="w-4 h-4" />
                  Stop
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!query.trim()}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-semibold bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white shadow-md shadow-blue-600/20 transition-all"
                >
                  <CornerDownLeft className="w-3.5 h-3.5" />
                  Run Verified Query
                </button>
              )}
            </div>
          </form>

          {/* 4 Quick Demo Prompt Chips */}
          <div className="pt-2 border-t border-slate-200/70 dark:border-slate-800 space-y-1.5">
            <p className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
              Quick Demo Prompts:
            </p>
            <div className="flex flex-wrap gap-1.5">
              {DEMO_PROMPTS.map((chip) => (
                <button
                  key={chip.tag}
                  type="button"
                  disabled={isStreaming}
                  onClick={() => void handleRunQuery(chip.query)}
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border transition-all hover:scale-[1.01] disabled:opacity-50 ${chip.color}`}
                  title={chip.query}
                >
                  {chip.tag}
                </button>
              ))}
            </div>
          </div>
        </div>

        {errorMsg && (
          <div className="rounded-2xl border border-rose-500/35 bg-rose-500/10 p-4 text-xs text-rose-700 dark:text-rose-300 flex items-start gap-2.5">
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
          <div className="rounded-2xl border border-dashed border-slate-300 dark:border-slate-800 p-8 text-center text-xs text-slate-500 dark:text-slate-400 space-y-2">
            <Loader2 className="w-6 h-6 mx-auto opacity-30" />
            <p className="font-medium text-slate-700 dark:text-slate-300">
              Ready for Glass-Box Execution
            </p>
            <p>
              Load the 5-doc academic corpus on the left, pick a quick demo prompt above, and watch
              all 7 stages stream in real time.
            </p>
          </div>
        )}
      </main>

      {/* Right Column: Evidence Inspector */}
      <aside className="lg:col-span-4 xl:col-span-4 lg:sticky lg:top-20">
        <EvidenceInspector
          chunks={response?.retrieved_chunks ?? []}
          selectedClaim={selectedClaim}
        />
      </aside>
    </div>
  );
};
