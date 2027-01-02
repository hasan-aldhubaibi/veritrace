import React from 'react';
import { SlidersHorizontal } from 'lucide-react';
import {
  DEFAULT_PIPELINE_CONFIG,
  type AuditorMode,
  type PipelineConfig,
} from '../../types/api';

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
      <p className="text-xs font-medium text-content-primary">{label}</p>
      <p className="text-[11px] text-content-muted truncate">{description}</p>
    </div>
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      onClick={() => onToggle(!checked)}
      className="vt-toggle-track relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors"
    >
      <span
        className={`vt-toggle-thumb inline-block h-3.5 w-3.5 transform rounded-full shadow transition-transform ${
          checked ? 'translate-x-[18px]' : 'translate-x-[3px]'
        }`}
      />
    </button>
  </label>
);

const AUDITOR_OPTIONS: { id: AuditorMode; label: string }[] = [
  { id: 'selective_uncertainty', label: 'Selective' },
  { id: 'dual_consensus', label: 'Dual' },
  { id: 'local_nli', label: 'Local' },
  { id: 'gemini_llm', label: 'Gemini' },
];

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
        embedding_source: 'base',
        auditor_mode: 'gemini_llm',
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
    <div className="rounded-2xl border border-surface-border bg-surface-card p-4 space-y-3 shadow-sm">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="w-4 h-4 text-accent-text" />
          <h2 className="text-sm font-semibold text-content-primary">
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
              ? 'bg-accent/15 border-accent/40 text-accent-text'
              : 'border-surface-border text-content-muted hover:bg-surface-panel'
          }`}
        >
          VeriTrace+FT
        </button>
        <button
          type="button"
          disabled={disabled}
          onClick={() => applyPreset('naive')}
          className={`px-2 py-1 rounded-lg text-[11px] font-semibold border transition-colors ${
            !isPlain && !config.use_bm25 && !config.use_reranker && !config.use_crag
              ? 'bg-amber-500/15 border-amber-500/40 text-amber-400'
              : 'border-surface-border text-content-muted hover:bg-surface-panel'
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
              ? 'bg-rose-500/15 border-rose-500/40 text-rose-400'
              : 'border-surface-border text-content-muted hover:bg-surface-panel'
          }`}
        >
          Plain LLM
        </button>
      </div>

      {/* Mode & v2.0 Policy Selectors */}
      <div className="pt-2 border-t border-surface-border space-y-2">
        <div className="flex items-center justify-between text-xs gap-2">
          <span className="font-medium text-content-secondary">Pipeline Mode</span>
          <div className="inline-flex rounded-lg p-0.5 bg-surface-panel border border-surface-border">
            <button
              type="button"
              disabled={disabled}
              onClick={() => onChange({ ...config, mode: 'rag' })}
              className={`px-2.5 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                !isPlain ? 'bg-accent text-accent-fg' : 'text-content-muted'
              }`}
            >
              RAG
            </button>
            <button
              type="button"
              disabled={disabled}
              onClick={() => onChange({ ...config, mode: 'plain_llm' })}
              className={`px-2.5 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                isPlain ? 'bg-rose-500 text-white' : 'text-content-muted'
              }`}
            >
              Plain LLM
            </button>
          </div>
        </div>

        {/* Grounding Policy Switch */}
        <div className="flex items-center justify-between text-xs gap-2">
          <span className={`font-medium ${isPlain ? 'text-content-muted/50' : 'text-content-secondary'}`}>
            Grounding Policy
          </span>
          <div className="inline-flex rounded-lg p-0.5 bg-surface-panel border border-surface-border">
            <button
              type="button"
              disabled={disabled || isPlain}
              onClick={() => onChange({ ...config, grounding_mode: 'strict' })}
              className={`px-2 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                config.grounding_mode === 'strict' && !isPlain
                  ? 'bg-emerald-600 text-white'
                  : 'text-content-muted'
              }`}
            >
              Strict Doc
            </button>
            <button
              type="button"
              disabled={disabled || isPlain}
              onClick={() => onChange({ ...config, grounding_mode: 'hybrid_assistant' })}
              className={`px-2 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                config.grounding_mode === 'hybrid_assistant' && !isPlain
                  ? 'bg-amber-600 text-white'
                  : 'text-content-muted'
              }`}
            >
              Hybrid
            </button>
          </div>
        </div>

        {/* Embeddings Selector: Base vs Fine-Tuned */}
        <div className="flex items-center justify-between text-xs gap-2">
          <span className={`font-medium ${isPlain ? 'text-content-muted/50' : 'text-content-secondary'}`}>
            Embeddings
          </span>
          <div className="inline-flex rounded-lg p-0.5 bg-surface-panel border border-surface-border">
            <button
              type="button"
              disabled={disabled || isPlain}
              onClick={() => onChange({ ...config, embedding_source: 'base' })}
              className={`px-2 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                config.embedding_source === 'base' && !isPlain
                  ? 'bg-surface-elevated text-content-primary'
                  : 'text-content-muted'
              }`}
            >
              Base
            </button>
            <button
              type="button"
              disabled={disabled || isPlain}
              onClick={() =>
                onChange({ ...config, embedding_source: 'finetuned', chunking_strategy: 'semantic' })
              }
              className={`px-2 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                config.embedding_source === 'finetuned' && !isPlain
                  ? 'bg-teal-600 text-white'
                  : 'text-content-muted'
              }`}
            >
              Fine-Tuned
            </button>
          </div>
        </div>

        {/* Chunk Index */}
        <div className="flex items-center justify-between text-xs gap-2">
          <span className={`font-medium ${isPlain ? 'text-content-muted/50' : 'text-content-secondary'}`}>
            Chunk Index
          </span>
          <div className="inline-flex rounded-lg p-0.5 bg-surface-panel border border-surface-border">
            <button
              type="button"
              disabled={disabled || isPlain}
              onClick={() => onChange({ ...config, chunking_strategy: 'semantic' })}
              className={`px-2.5 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                config.chunking_strategy === 'semantic' && !isPlain
                  ? 'bg-teal-600 text-white'
                  : 'text-content-muted'
              }`}
            >
              Semantic
            </button>
            <button
              type="button"
              disabled={disabled || isPlain}
              onClick={() =>
                onChange({ ...config, chunking_strategy: 'fixed', embedding_source: 'base' })
              }
              className={`px-2.5 py-0.5 rounded-md text-[11px] font-semibold transition-colors ${
                config.chunking_strategy === 'fixed' && !isPlain
                  ? 'bg-amber-600 text-white'
                  : 'text-content-muted'
              }`}
            >
              Fixed
            </button>
          </div>
        </div>

        {/* Auditor Verifier Mode */}
        <div className="flex items-center justify-between text-xs gap-2">
          <span className={`font-medium ${isPlain || !config.use_claim_verification ? 'text-content-muted/50' : 'text-content-secondary'}`}>
            Auditor Mode
          </span>
          <div className="inline-flex rounded-lg p-0.5 bg-surface-panel border border-surface-border">
            {AUDITOR_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                disabled={disabled || isPlain || !config.use_claim_verification}
                onClick={() => onChange({ ...config, auditor_mode: opt.id })}
                className={`px-2 py-0.5 rounded-md text-[10px] font-semibold transition-colors ${
                  config.auditor_mode === opt.id && !isPlain && config.use_claim_verification
                    ? 'bg-accent text-accent-fg'
                    : 'text-content-muted'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Individual Stage Toggles */}
      <div className="divide-y divide-surface-border border-t border-surface-border pt-1">
        <ToggleRow
          label="BM25 Hybrid (RRF)"
          description="Fuse dense + Okapi BM25 (k=60)"
          checked={config.use_bm25}
          disabled={disabled || isPlain}
          onToggle={(v) => onChange({ ...config, use_bm25: v })}
        />
        <ToggleRow
          label="Cross-Encoder Reranker"
          description="bge-reranker-base sigmoid rerank"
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
          description="Grade chunks & rewrite < 60%"
          checked={config.use_crag}
          disabled={disabled || isPlain}
          onToggle={(v) => onChange({ ...config, use_crag: v })}
        />
        <ToggleRow
          label="Atomic Claim Audit"
          description="FactScore + Local NLI verification"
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
          description="Stage 7 rewrite if halluc > 15%"
          checked={config.use_self_correction}
          disabled={disabled || isPlain || !config.use_claim_verification}
          onToggle={(v) => onChange({ ...config, use_self_correction: v })}
        />
      </div>
    </div>
  );
};
