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
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-lab-900 p-5 space-y-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-base font-bold text-slate-900 dark:text-white">
            Quantitative Evaluation &amp; 5-Configuration Ablation Lab
          </h1>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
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
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white shadow-md shadow-blue-600/20 transition-all"
            >
              <Play className="w-3.5 h-3.5" />
              Run Ablation Study
            </button>
          )}
        </div>
      </div>

      {/* Config Checkboxes */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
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
                  ? 'border-blue-500/50 bg-blue-500/10 dark:bg-blue-500/10'
                  : 'border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-lab-950/60 hover:border-slate-300 dark:hover:border-slate-700'
              }`}
            >
              {checked ? (
                <CheckSquare className="w-4 h-4 text-blue-500 shrink-0 mt-0.5" />
              ) : (
                <EmptySquare className="w-4 h-4 text-slate-400 shrink-0 mt-0.5" />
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
      <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-slate-200/70 dark:border-slate-800 text-xs">
        <div className="flex items-center gap-2">
          <span className="font-medium text-slate-600 dark:text-slate-400">Benchmark Scope:</span>
          <div className="inline-flex rounded-lg p-0.5 bg-slate-100 dark:bg-lab-950 border border-slate-200 dark:border-slate-800">
            <button
              type="button"
              disabled={progress.running}
              onClick={() => onChangeMaxQuestions(10)}
              className={`px-3 py-1 rounded-md font-semibold transition-colors ${
                maxQuestions === 10
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-600 dark:text-slate-400'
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
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              Full Benchmark (25 questions)
            </button>
          </div>
        </div>

        <label className="inline-flex items-center gap-2 cursor-pointer select-none text-slate-700 dark:text-slate-300">
          <input
            type="checkbox"
            checked={useCache}
            disabled={progress.running}
            onChange={(e) => onChangeUseCache(e.target.checked)}
            className="rounded border-slate-300 dark:border-slate-700 text-blue-600 focus:ring-blue-500"
          />
          <Database className="w-3.5 h-3.5 text-teal-500" />
          <span>Use SQLite disk cache for already-evaluated pairs</span>
        </label>
      </div>

      {/* Live SSE Progress Bar */}
      {progress.running && (
        <div className="rounded-xl border border-blue-500/30 bg-blue-500/5 p-3.5 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 font-mono">
              <span className="inline-block h-2 w-2 rounded-full bg-blue-500 animate-pulse" />
              <span className="font-semibold text-blue-700 dark:text-blue-300">
                {progress.currentConfig || 'Initializing...'}
              </span>
              {progress.currentQuestionId && (
                <span className="px-1.5 py-0.5 rounded bg-blue-500/15 text-blue-600 dark:text-blue-400">
                  {progress.currentQuestionId}
                </span>
              )}
              {progress.lastCacheHit && (
                <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 text-[10px]">
                  CACHE HIT
                </span>
              )}
            </div>
            <div className="flex items-center gap-3 font-mono text-[11px] text-slate-600 dark:text-slate-400 tabular-nums">
              <span>
                {progress.completed}/{progress.total} ({pct}%)
              </span>
              <span className="inline-flex items-center gap-1">
                <Clock className="w-3 h-3" />
                {progress.elapsedS.toFixed(1)}s · ETA {progress.etaS.toFixed(1)}s
              </span>
            </div>
          </div>
          <div className="h-2 w-full rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
            <div
              className="h-full rounded-full bg-gradient-to-r from-blue-600 via-indigo-500 to-teal-400 transition-all duration-300"
              style={{ width: `${Math.max(2, pct)}%` }}
            />
          </div>
        </div>
      )}
    </div>
  );
};
