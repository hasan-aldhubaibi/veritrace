import React, { useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  GitBranch,
  Loader2,
  RefreshCw,
  ShieldAlert,
  SkipForward,
  Sparkles,
} from 'lucide-react';

export interface LiveStageItem {
  stage: string;
  label: string;
  status: 'running' | 'completed' | 'skipped' | 'error';
  duration_ms?: number;
  summary?: string;
  payload?: Record<string, unknown>;
}

export interface CragRewriteNotice {
  original_query: string;
  rewritten_query: string;
  initial_sufficiency: number;
}

export interface SelfCorrectionNotice {
  unsupported_count: number;
  initial_hallucination_rate: number;
}

interface ExecutionTraceProps {
  stages: LiveStageItem[];
  cragNotice: CragRewriteNotice | null;
  selfCorrectionNotice: SelfCorrectionNotice | null;
  isStreaming: boolean;
}

export const ExecutionTrace: React.FC<ExecutionTraceProps> = ({
  stages,
  cragNotice,
  selfCorrectionNotice,
  isStreaming,
}) => {
  const [expandedStage, setExpandedStage] = useState<string | null>(null);

  if (stages.length === 0 && !isStreaming) return null;

  return (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-lab-900 p-4 space-y-3 shadow-sm">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <GitBranch className="w-4 h-4 text-blue-500" />
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Live Agentic Execution Trace
          </h3>
        </div>
        {isStreaming && (
          <span className="inline-flex items-center gap-1.5 text-xs font-mono text-blue-600 dark:text-blue-400">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            Streaming SSE...
          </span>
        )}
      </div>

      {/* CRAG Rewrite Highlight Banner */}
      {cragNotice && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs space-y-1">
          <div className="flex items-center gap-1.5 font-semibold text-amber-700 dark:text-amber-300">
            <RefreshCw className="w-3.5 h-3.5" />
            Corrective RAG Rewrite Triggered (Initial Sufficiency:{' '}
            {(cragNotice.initial_sufficiency * 100).toFixed(0)}%)
          </div>
          <p className="text-slate-700 dark:text-slate-300 font-mono text-[11px]">
            Rewritten Query: &ldquo;{cragNotice.rewritten_query}&rdquo;
          </p>
        </div>
      )}

      {/* Stage 7 Self-Correction Trigger Banner */}
      {selfCorrectionNotice && (
        <div className="rounded-xl border border-purple-500/30 bg-purple-500/10 p-3 text-xs flex items-center gap-2 text-purple-700 dark:text-purple-300">
          <Sparkles className="w-4 h-4 shrink-0" />
          <span>
            <strong>Stage 7 Self-Correction Activated:</strong> Detected{' '}
            {selfCorrectionNotice.unsupported_count} unsupported claim(s) (
            {(selfCorrectionNotice.initial_hallucination_rate * 100).toFixed(1)}% hallucination
            rate) — regenerating strictly grounded response &amp; re-auditing.
          </span>
        </div>
      )}

      {/* Vertical Stepper */}
      <div className="space-y-1.5">
        {stages.map((item, idx) => {
          const isExpanded = expandedStage === item.stage;
          const hasDetails = Boolean(item.payload && Object.keys(item.payload).length > 0);
          return (
            <div
              key={`${item.stage}-${idx}`}
              className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-lab-950/60 overflow-hidden"
            >
              <button
                type="button"
                onClick={() =>
                  hasDetails ? setExpandedStage(isExpanded ? null : item.stage) : undefined
                }
                className="w-full flex items-center justify-between gap-3 px-3 py-2 text-left hover:bg-slate-100/70 dark:hover:bg-slate-800/40 transition-colors"
              >
                <div className="flex items-center gap-2.5 min-w-0">
                  {item.status === 'running' && (
                    <Loader2 className="w-4 h-4 text-blue-500 animate-spin shrink-0" />
                  )}
                  {item.status === 'completed' && (
                    <CheckCircle2 className="w-4 h-4 text-emerald-500 shrink-0" />
                  )}
                  {item.status === 'skipped' && (
                    <SkipForward className="w-4 h-4 text-slate-400 shrink-0" />
                  )}
                  {item.status === 'error' && (
                    <ShieldAlert className="w-4 h-4 text-rose-500 shrink-0" />
                  )}

                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-slate-800 dark:text-slate-100">
                        {item.label}
                      </span>
                      {item.status === 'skipped' && (
                        <span className="text-[10px] font-mono uppercase px-1.5 py-0.2 rounded bg-slate-200 dark:bg-slate-800 text-slate-500">
                          bypassed
                        </span>
                      )}
                    </div>
                    {item.summary && (
                      <p className="text-[11px] text-slate-600 dark:text-slate-400 truncate">
                        {item.summary}
                      </p>
                    )}
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  {typeof item.duration_ms === 'number' && (
                    <span className="text-[11px] font-mono px-2 py-0.5 rounded-md bg-slate-200/70 dark:bg-slate-800 text-slate-700 dark:text-slate-300 tabular-nums">
                      {item.duration_ms >= 1000
                        ? `${(item.duration_ms / 1000).toFixed(2)}s`
                        : `${Math.round(item.duration_ms)}ms`}
                    </span>
                  )}
                  {hasDetails &&
                    (isExpanded ? (
                      <ChevronDown className="w-3.5 h-3.5 text-slate-400" />
                    ) : (
                      <ChevronRight className="w-3.5 h-3.5 text-slate-400" />
                    ))}
                </div>
              </button>

              {isExpanded && item.payload && (
                <div className="px-3 pb-3 pt-1 border-t border-slate-200/70 dark:border-slate-800 bg-white/70 dark:bg-lab-950/90 text-xs">
                  {item.stage === 'query_planner' && Array.isArray(item.payload.sub_queries) ? (
                    <div className="space-y-1.5">
                      <div className="flex items-center gap-2">
                        <span className="text-[11px] font-semibold text-slate-500">Route:</span>
                        <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-blue-500/10 text-blue-600 dark:text-blue-400">
                          {String(item.payload.query_type)}
                        </span>
                      </div>
                      {typeof item.payload.reasoning === 'string' && (
                        <p className="text-[11px] text-slate-600 dark:text-slate-400">
                          {item.payload.reasoning}
                        </p>
                      )}
                      <div className="space-y-1 pt-1">
                        <span className="text-[11px] font-semibold text-slate-500">
                          Sub-Queries:
                        </span>
                        {(item.payload.sub_queries as string[]).map((sq, sIdx) => (
                          <div
                            key={sIdx}
                            className="font-mono text-[11px] px-2 py-1 rounded bg-slate-100 dark:bg-slate-900 text-slate-700 dark:text-slate-300"
                          >
                            {sIdx + 1}. {sq}
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : (
                    <pre className="font-mono text-[11px] text-slate-600 dark:text-slate-300 overflow-x-auto whitespace-pre-wrap">
                      {JSON.stringify(item.payload, null, 2)}
                    </pre>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
