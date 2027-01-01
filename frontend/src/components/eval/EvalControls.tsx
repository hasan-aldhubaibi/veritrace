import React from 'react';
import { Database, Play, Square, CheckSquare, Square as EmptySquare, Clock } from 'lucide-react';
import type { EvalConfigName } from '../../types/api';
import { ExportReportButton } from './ExportReportButton';

export interface EvalProgressState {
  running: boolean;
  completed: number;
  total: number;
  currentConfig: string;
  currentQuestionId: string;
  elapsedS: number;
  etaS: number;
  lastCacheHit: boolean;
}

interface EvalControlsProps {
  selectedConfigs: EvalConfigName[];
  onToggleConfig: (cfg: EvalConfigName) => void;
  maxQuestions: number;
  onChangeMaxQuestions: (n: number) => void;
  useCache: boolean;
  onChangeUseCache: (v: boolean) => void;
  progress: EvalProgressState;
  hasReport: boolean;
  onStart: () => void;
  onStop: () => void;
}

const CONFIG_META: { id: EvalConfigName; label: string; hint: string }[] = [
  { id: 'plain_llm', label: 'Plain LLM', hint: 'No retrieval baseline' },
  { id: 'naive_rag', label: 'Naive RAG', hint: 'Fixed chunks + Dense only' },
  { id: 'hybrid_rerank_rag', label: 'Hybrid + Rerank', hint: 'Semantic + RRF + Cross-Encoder' },
  { id: 'crag_rag', label: 'CRAG + Audit', hint: 'Decomp + CRAG + Audit (no Stage 7)' },
  { id: 'veritrace_full', label: 'VeriTrace Full', hint: 'All 7 stages + Self-Correction' },
  { id: 'veritrace_finetuned', label: 'VeriTrace + FT', hint: 'FT BGE-small + Dual NLI Consensus' },
];

export const EvalControls: React.FC<EvalControlsProps> = ({
  selectedConfigs,
  onToggleConfig,
  maxQuestions,
  onChangeMaxQuestions,
  useCache,
  onChangeUseCache,
  progress,
  hasReport,
  onStart,
  onStop,
}) => {
  const pct = progress.total > 0 ? Math.round((progress.completed / progress.total) * 100) : 0;

  return (
    <div className="rounded-2xl border border-surface-border bg-surface-card p-5 space-y-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-base font-bold text-content-primary">
            Quantitative Evaluation &amp; 6-Configuration Ablation Lab
          </h1>
          <p className="text-xs text-content-muted mt-0.5">
            Benchmarks all configurations on identical questions with deterministic IR/NLG metrics +
            uniform external LLM-as-a-Judge faithfulness auditing.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <ExportReportButton disabled={!hasReport || progress.running} />
          {progress.running ? (
            <button
              type="button"
              onClick={onStop}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white transition-colors"
            >
              <Square className="w-3.5 h-3.5" />
              Abort Run
            </button>
          ) : (
            <button
              type="button"
              disabled={selectedConfigs.length === 0}
              onClick={onStart}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-accent hover:bg-accent-hover disabled:opacity-50 text-accent-fg shadow-md shadow-black/20 transition-all"
            >
              <Play className="w-3.5 h-3.5" />
              Run Ablation Study
            </button>
          )}
        </div>
      </div>

      {/* Config Checkboxes */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-2.5">
        {CONFIG_META.map((cfg) => {
          const checked = selectedConfigs.includes(cfg.id);
          return (
            <button
              key={cfg.id}
              type="button"
              disabled={progress.running}
              onClick={() => onToggleConfig(cfg.id)}
              className={`flex items-start gap-2.5 p-3 rounded-xl border text-left transition-all disabled:opacity-60 ${
                checked
                  ? 'border-accent/55 bg-accent/10'
                  : 'border-surface-border bg-surface-panel/70 hover:border-surface-border-strong'
              }`}
            >
              {checked ? (
                <CheckSquare className="w-4 h-4 text-accent-text shrink-0 mt-0.5" />
              ) : (
                <EmptySquare className="w-4 h-4 text-content-muted shrink-0 mt-0.5" />
              )}
              <div className="min-w-0">
                <p className="text-xs font-semibold text-slate-800 dark:text-slate-100">
                  {cfg.label}
                </p>
                <p className="text-[11px] text-slate-500 dark:text-slate-400 leading-snug mt-0.5">
                  {cfg.hint}
                </p>
              </div>
            </button>
          );
        })}
      </div>

      {/* Question Slice + Cache Options */}
      <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-surface-border text-xs">
        <div className="flex items-center gap-2">
          <span className="font-medium text-content-muted">Benchmark Scope:</span>
          <div className="inline-flex rounded-lg p-0.5 bg-surface-panel border border-surface-border">
            <button
              type="button"
              disabled={progress.running}
              onClick={() => onChangeMaxQuestions(10)}
              className={`px-3 py-1 rounded-md font-semibold transition-colors ${
                maxQuestions === 10
                  ? 'bg-accent text-accent-fg'
                  : 'text-content-muted hover:text-content-primary'
              }`}
            >
              Quick Demo (10 balanced)
            </button>
            <button
              type="button"
              disabled={progress.running}
              onClick={() => onChangeMaxQuestions(25)}
              className={`px-3 py-1 rounded-md font-semibold transition-colors ${
                maxQuestions === 25
                  ? 'bg-accent text-accent-fg'
                  : 'text-content-muted hover:text-content-primary'
              }`}
            >
              Full Benchmark (25 questions)
            </button>
          </div>
        </div>

        <label className="inline-flex items-center gap-2 cursor-pointer select-none text-content-secondary">
          <input
            type="checkbox"
            checked={useCache}
            disabled={progress.running}
            onChange={(e) => onChangeUseCache(e.target.checked)}
            className="rounded border-surface-border-strong text-accent focus:ring-accent"
          />
          <Database className="w-3.5 h-3.5 text-teal-500" />
          <span>Use SQLite disk cache for already-evaluated pairs</span>
        </label>
      </div>

      {/* Live SSE Progress Bar */}
      {progress.running && (
        <div className="rounded-xl border border-accent/35 bg-accent/5 p-3.5 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 font-mono">
              <span className="inline-block h-2 w-2 rounded-full bg-accent animate-pulse" />
              <span className="font-semibold text-accent-text">
                {progress.currentConfig || 'Initializing...'}
              </span>
              {progress.currentQuestionId && (
                <span className="px-1.5 py-0.5 rounded bg-accent/15 text-accent-text">
                  {progress.currentQuestionId}
                </span>
              )}
              {progress.lastCacheHit && (
                <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 text-[10px]">
                  CACHE HIT
                </span>
              )}
            </div>
            <div className="flex items-center gap-3 font-mono text-[11px] text-content-muted tabular-nums">
              <span>
                {progress.completed}/{progress.total} ({pct}%)
              </span>
              <span className="inline-flex items-center gap-1">
                <Clock className="w-3 h-3" />
                {progress.elapsedS.toFixed(1)}s · ETA {progress.etaS.toFixed(1)}s
              </span>
            </div>
          </div>
          <div className="h-2 w-full rounded-full bg-surface-panel overflow-hidden border border-surface-border">
            <div
              className="h-full rounded-full bg-gradient-to-r from-accent to-accent-secondary transition-all duration-300"
              style={{ width: `${Math.max(2, pct)}%` }}
            />
          </div>
        </div>
      )}
    </div>
  );
};
