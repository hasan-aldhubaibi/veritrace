import React from 'react';
import { SlidersHorizontal } from 'lucide-react';
import { DEFAULT_PIPELINE_CONFIG, type PipelineConfig } from '../../types/api';

interface PipelineTogglesProps {
  config: PipelineConfig;
  onChange: (next: PipelineConfig) => void;
  disabled?: boolean;
}

interface ToggleRowProps {
  label: string;
  description: string;
  checked: boolean;
  onToggle: (val: boolean) => void;
  disabled?: boolean;
}

const ToggleRow: React.FC<ToggleRowProps> = ({
  label,
  description,
  checked,
  onToggle,
  disabled,
}) => (
  <label
    className={`flex items-center justify-between gap-3 py-1.5 ${
      disabled ? 'opacity-45 cursor-not-allowed' : 'cursor-pointer'
    }`}
  >
    <div className="min-w-0">
      <p className="text-xs font-medium text-slate-800 dark:text-slate-200">{label}</p>
      <p className="text-[11px] text-slate-500 dark:text-slate-400 truncate">{description}</p>
    </div>
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      onClick={() => onToggle(!checked)}
      className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors ${
        checked ? 'bg-blue-600' : 'bg-slate-300 dark:bg-slate-700'
      }`}
    >
      <span
        className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white shadow transition-transform ${
          checked ? 'translate-x-4.5 translate-x-[18px]' : 'translate-x-[3px]'
        }`}
      />
    </button>
  </label>
);

export const PipelineToggles: React.FC<PipelineTogglesProps> = ({
  config,
  onChange,
  disabled,
}) => {
  const isPlain = config.mode === 'plain_llm';

  const applyPreset = (preset: 'full' | 'naive' | 'plain'): void => {
    if (preset === 'full') {
      onChange({ ...DEFAULT_PIPELINE_CONFIG });
    } else if (preset === 'naive') {
      onChange({
        ...DEFAULT_PIPELINE_CONFIG,
        mode: 'rag',
        chunking_strategy: 'fixed',
        use_bm25: false,
        use_reranker: false,
        use_query_decomposition: false,
        use_crag: false,
        use_claim_verification: false,
        use_self_correction: false,
      });
    } else {
      onChange({
        ...DEFAULT_PIPELINE_CONFIG,
        mode: 'plain_llm',
        use_bm25: false,
        use_reranker: false,
        use_query_decomposition: false,
        use_crag: false,
        use_claim_verification: false,
        use_self_correction: false,
      });
    }
  };

  return (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-lab-900 p-4 space-y-3 shadow-sm">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="w-4 h-4 text-indigo-500" />
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Live Pipeline Switches
          </h2>
        </div>
      </div>

      {/* Quick Presets */}
      <div className="grid grid-cols-3 gap-1.5">
        <button
          type="button"
          disabled={disabled}
          onClick={() => applyPreset('full')}
          className={`px-2 py-1 rounded-lg text-[11px] font-semibold border transition-colors ${
            !isPlain && config.use_self_correction && config.use_crag
              ? 'bg-blue-500/15 border-blue-500/40 text-blue-600 dark:text-blue-400'
              : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800'
          }`}
        >
          VeriTrace Full
        </button>
        <button
          type="button"
          disabled={disabled}
          onClick={() => applyPreset('naive')}
          className={`px-2 py-1 rounded-lg text-[11px] font-semibold border transition-colors ${
            !isPlain && !config.use_bm25 && !config.use_reranker && !config.use_crag
              ? 'bg-amber-500/15 border-amber-500/40 text-amber-600 dark:text-amber-400'
              : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800'
          }`}
        >
          Naive RAG
        </button>
        <button
          type="button"
          disabled={disabled}
          onClick={() => applyPreset('plain')}
          className={`px-2 py-1 rounded-lg text-[11px] font-semibold border transition-colors ${
            isPlain
              ? 'bg-rose-500/15 border-rose-500/40 text-rose-600 dark:text-rose-400'
              : 'border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800'
          }`}
        >
          Plain LLM
        </button>
      </div>

      {/* Mode Switch */}
      <div className="pt-1 border-t border-slate-200/70 dark:border-slate-800 space-y-2">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-slate-700 dark:text-slate-300">Pipeline Mode</span>
          <div className="inline-flex rounded-lg p-0.5 bg-slate-100 dark:bg-lab-950 border border-slate-200 dark:border-slate-800">
            <button
              type="button"
              disabled={disabled}
              onClick={() => onChange({ ...config, mode: 'rag' })}
              className={`px-2.5 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                !isPlain
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              RAG
            </button>
            <button
              type="button"
              disabled={disabled}
              onClick={() => onChange({ ...config, mode: 'plain_llm' })}
              className={`px-2.5 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                isPlain
                  ? 'bg-rose-600 text-white'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              Plain LLM
            </button>
          </div>
        </div>

        <div className="flex items-center justify-between text-xs">
          <span className={`font-medium ${isPlain ? 'text-slate-400' : 'text-slate-700 dark:text-slate-300'}`}>
            Chunk Index
          </span>
          <div className="inline-flex rounded-lg p-0.5 bg-slate-100 dark:bg-lab-950 border border-slate-200 dark:border-slate-800">
            <button
              type="button"
              disabled={disabled || isPlain}
              onClick={() => onChange({ ...config, chunking_strategy: 'semantic' })}
              className={`px-2.5 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                config.chunking_strategy === 'semantic' && !isPlain
                  ? 'bg-teal-600 text-white'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              Semantic
            </button>
            <button
              type="button"
              disabled={disabled || isPlain}
              onClick={() => onChange({ ...config, chunking_strategy: 'fixed' })}
              className={`px-2.5 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                config.chunking_strategy === 'fixed' && !isPlain
                  ? 'bg-amber-600 text-white'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              Fixed
            </button>
          </div>
        </div>
      </div>

      {/* Individual Stage Toggles */}
      <div className="divide-y divide-slate-100 dark:divide-slate-800/80 border-t border-slate-200/70 dark:border-slate-800 pt-1">
        <ToggleRow
          label="BM25 Hybrid (RRF)"
          description="Fuse bge-base dense + Okapi BM25 (k=60)"
          checked={config.use_bm25}
          disabled={disabled || isPlain}
          onToggle={(v) => onChange({ ...config, use_bm25: v })}
        />
        <ToggleRow
          label="Cross-Encoder Reranker"
          description="bge-reranker-base sigmoid rerank top-20 -> 5"
          checked={config.use_reranker}
          disabled={disabled || isPlain}
          onToggle={(v) => onChange({ ...config, use_reranker: v })}
        />
        <ToggleRow
          label="Query Decomposition"
          description="Route & split multi-hop queries"
          checked={config.use_query_decomposition}
          disabled={disabled || isPlain}
          onToggle={(v) => onChange({ ...config, use_query_decomposition: v })}
        />
        <ToggleRow
          label="CRAG Self-Retry"
          description="Grade chunks & rewrite if sufficiency < 60%"
          checked={config.use_crag}
          disabled={disabled || isPlain}
          onToggle={(v) => onChange({ ...config, use_crag: v })}
        />
        <ToggleRow
          label="Atomic Claim Audit"
          description="FactScore decomposition & quote verify"
          checked={config.use_claim_verification}
          disabled={disabled || isPlain}
          onToggle={(v) =>
            onChange({
              ...config,
              use_claim_verification: v,
              use_self_correction: v ? config.use_self_correction : false,
            })
          }
        />
        <ToggleRow
          label="Auto Self-Correction"
          description="Stage 7 rewrite if hallucination > 15%"
          checked={config.use_self_correction}
          disabled={disabled || isPlain || !config.use_claim_verification}
          onToggle={(v) => onChange({ ...config, use_self_correction: v })}
        />
      </div>
    </div>
  );
};
