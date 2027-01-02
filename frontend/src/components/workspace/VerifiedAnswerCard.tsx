import React, { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Coins,
  Cpu,
  Eye,
  FileCheck2,
  Globe2,
  ShieldAlert,
  ShieldCheck,
  ShieldOff,
  Sparkles,
  XCircle,
} from 'lucide-react';
import type { ClaimVerdict, QueryResponse, VerifiedClaim } from '../../types/api';
import { MathMarkdown } from '../common/MathMarkdown';

interface VerifiedAnswerCardProps {
  response: QueryResponse;
  selectedClaim: VerifiedClaim | null;
  onSelectClaim: (claim: VerifiedClaim | null) => void;
}

const VERDICT_BADGE: Record<ClaimVerdict, string> = {
  SUPPORTED: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/25',
  PARTIALLY_SUPPORTED: 'bg-amber-500/15 text-amber-400 border-amber-500/25',
  UNSUPPORTED: 'bg-rose-500/15 text-rose-400 border-rose-500/25',
};

const shortVerdict = (v: ClaimVerdict): string =>
  v === 'PARTIALLY_SUPPORTED' ? 'PARTIAL' : v;

export const VerifiedAnswerCard: React.FC<VerifiedAnswerCardProps> = ({
  response,
  selectedClaim,
  onSelectClaim,
}) => {
  const [viewMode, setViewMode] = useState<'claims' | 'markdown'>('claims');
  const audit = response.final_audit;
  const hasClaims = Boolean(audit && audit.claims.length > 0);

  const faithPct = audit ? `${(audit.faithfulness_score * 100).toFixed(1)}%` : 'N/A';
  const hallPct = audit ? `${(audit.hallucination_rate * 100).toFixed(1)}%` : 'N/A';

  return (
    <div className="rounded-2xl border border-surface-border bg-surface-card shadow-sm overflow-hidden">
      {/* Top KPI Telemetry Header */}
      <div className="px-4 py-3 border-b border-surface-border bg-surface-panel/80 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          {response.outside_knowledge_base ? (
            <Globe2 className="w-5 h-5 text-amber-400" />
          ) : response.is_abstention ? (
            <ShieldOff className="w-5 h-5 text-amber-400" />
          ) : audit && audit.hallucination_rate <= 0.15 ? (
            <ShieldCheck className="w-5 h-5 text-emerald-400" />
          ) : audit ? (
            <ShieldAlert className="w-5 h-5 text-rose-400" />
          ) : (
            <FileCheck2 className="w-5 h-5 text-accent-text" />
          )}
          <div>
            <h3 className="text-sm font-semibold text-content-primary">
              {response.outside_knowledge_base
                ? 'General LLM Response (Hybrid Fallback)'
                : response.config.mode === 'plain_llm'
                  ? 'Plain LLM Answer (Ungrounded)'
                  : response.is_abstention
                    ? 'Calibrated Abstention'
                    : 'Verified Grounded Answer'}
            </h3>
            <p className="text-[11px] text-content-muted">
              {hasClaims
                ? 'Click or hover any claim to highlight its verbatim quote in Evidence Inspector.'
                : `Model: ${response.model_used} · Embeddings: ${
                    response.config?.embedding_source === 'finetuned'
                      ? 'Fine-Tuned BGE-base'
                      : 'Base BGE-base'
                  }`}
            </p>
          </div>
        </div>

        {/* Live Telemetry Pills */}
        <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono tabular-nums">
          {audit && (
            <>
              <span
                className={`px-2 py-1 rounded-lg border font-semibold ${
                  audit.faithfulness_score >= 0.85
                    ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400'
                    : audit.faithfulness_score >= 0.6
                      ? 'bg-amber-500/10 border-amber-500/30 text-amber-400'
                      : 'bg-rose-500/10 border-rose-500/30 text-rose-400'
                }`}
              >
                Faith {faithPct}
              </span>
              <span
                className={`px-2 py-1 rounded-lg border font-semibold ${
                  audit.hallucination_rate === 0
                    ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400'
                    : audit.hallucination_rate <= 0.15
                      ? 'bg-amber-500/10 border-amber-500/30 text-amber-400'
                      : 'bg-rose-500/10 border-rose-500/30 text-rose-400'
                }`}
              >
                Halluc {hallPct}
              </span>
              {audit.api_calls_saved_pct !== null && audit.api_calls_saved_pct !== undefined && audit.api_calls_saved_pct > 0 && (
                <span
                  title={`Verified locally via calibrated DeBERTa-v3 MC Dropout: ${audit.local_verified_count ?? 0} local / ${audit.escalated_count ?? 0} escalated`}
                  className="px-2 py-1 rounded-lg bg-teal-500/15 text-teal-400 font-semibold"
                >
                  API Saved {Math.round(audit.api_calls_saved_pct)}%
                </span>
              )}
              {audit.calibration_temperature !== null && audit.calibration_temperature !== undefined && (
                <span
                  title="Post-hoc temperature scaling factor T*"
                  className="px-2 py-1 rounded-lg bg-surface-card text-content-muted"
                >
                  T*={audit.calibration_temperature.toFixed(2)}
                </span>
              )}
              {audit.cohens_kappa !== null && audit.cohens_kappa !== undefined && (
                <span
                  title={`Inter-rater agreement between Gemini & Local NLI: ${Math.round((audit.agreement_rate ?? 0) * 100)}%`}
                  className="px-2 py-1 rounded-lg border border-accent/35 bg-accent/10 text-accent-text font-semibold"
                >
                  κ = {audit.cohens_kappa.toFixed(2)}
                </span>
              )}
              {!audit.is_abstention && (
                <span className="px-2 py-1 rounded-lg border border-surface-border bg-surface-card text-content-secondary">
                  {audit.supported_count}/{audit.claims.length}
                </span>
              )}
            </>
          )}
          <span className="inline-flex items-center gap-1 px-2 py-1 rounded-lg border border-surface-border text-content-muted">
            <Clock className="w-3 h-3" />
            {(response.total_latency_ms / 1000).toFixed(2)}s
          </span>
          <span className="inline-flex items-center gap-1 px-2 py-1 rounded-lg border border-surface-border text-content-muted">
            <Coins className="w-3 h-3" />
            {response.token_usage.total_tokens.toLocaleString()}
          </span>
        </div>
      </div>

      {/* Main Answer Content */}
      <div className="p-5 space-y-4">
        {response.resolved_query && (
          <div className="rounded-xl border border-accent/25 bg-accent/10 px-3 py-2 text-[11px] text-content-secondary flex items-center gap-2">
            <Sparkles className="w-3.5 h-3.5 text-accent-text shrink-0" />
            <span>
              Coreference resolved: <span className="font-mono text-content-primary">&ldquo;{response.resolved_query}&rdquo;</span>
            </span>
          </div>
        )}

        {response.outside_knowledge_base && (
          <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 p-3.5 text-xs text-amber-300 flex items-start gap-2.5">
            <Globe2 className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold">Outside Knowledge Base — General LLM Response</p>
              <p className="opacity-90 mt-0.5">
                No sufficiently relevant chunks were found in your uploaded documents, so Hybrid
                Assistant Mode answered from general model knowledge. Switch to Strict Doc Mode for
                document-only auditing.
              </p>
            </div>
          </div>
        )}

        {response.is_abstention && !response.outside_knowledge_base && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5 text-sm text-amber-200 flex items-start gap-2.5">
            <ShieldCheck className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold">Faithful Abstention Confirmed</p>
              <p className="text-xs opacity-90 mt-0.5">
                VeriTrace detected that the indexed corpus does not contain sufficient evidence for
                this query and refused to fabricate claims from parametric memory.
              </p>
            </div>
          </div>
        )}

        <div className="text-sm leading-relaxed text-content-primary">
          <MathMarkdown content={response.final_answer} />
        </div>

        {/* Atomic Claim Verification Inspector */}
        {hasClaims && audit && (
          <div className="pt-4 border-t border-surface-border space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Eye className="w-4 h-4 text-accent-text" />
                <h4 className="text-xs font-semibold uppercase tracking-wider text-content-muted">
                  Atomic Claim Matrix ({audit.claims.length} Claims · {audit.auditor_mode})
                </h4>
                {audit.local_nli_latency_ms !== null && audit.local_nli_latency_ms !== undefined && (
                  <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-teal-500/10 text-teal-400 font-mono text-[10px] border border-teal-500/20">
                    <Cpu className="w-3 h-3" />
                    NLI {audit.local_nli_latency_ms.toFixed(1)}ms
                  </span>
                )}
              </div>
              <div className="inline-flex rounded-lg p-0.5 bg-surface-panel border border-surface-border text-[11px]">
                <button
                  type="button"
                  onClick={() => setViewMode('claims')}
                  className={`px-2 py-0.5 rounded font-medium ${
                    viewMode === 'claims'
                      ? 'bg-surface-card text-accent-text shadow-sm'
                      : 'text-content-muted'
                  }`}
                >
                  Interactive Claims
                </button>
                <button
                  type="button"
                  onClick={() => setViewMode('markdown')}
                  className={`px-2 py-0.5 rounded font-medium ${
                    viewMode === 'markdown'
                      ? 'bg-surface-card text-accent-text shadow-sm'
                      : 'text-content-muted'
                  }`}
                >
                  Summary Counts
                </button>
              </div>
            </div>

            {viewMode === 'claims' ? (
              <div className="space-y-2">
                {audit.claims.map((claim) => {
                  const isSelected = selectedClaim?.claim_id === claim.claim_id;
                  const styleMap = {
                    SUPPORTED: {
                      border: 'border-l-emerald-500',
                      bg: isSelected
                        ? 'bg-emerald-500/15 ring-1 ring-emerald-500/50'
                        : 'bg-emerald-500/5 hover:bg-emerald-500/10',
                      Icon: CheckCircle2,
                    },
                    PARTIALLY_SUPPORTED: {
                      border: 'border-l-amber-500',
                      bg: isSelected
                        ? 'bg-amber-500/15 ring-1 ring-amber-500/50'
                        : 'bg-amber-500/5 hover:bg-amber-500/10',
                      Icon: AlertTriangle,
                    },
                    UNSUPPORTED: {
                      border: 'border-l-rose-500',
                      bg: isSelected
                        ? 'bg-rose-500/15 ring-1 ring-rose-500/50'
                        : 'bg-rose-500/5 hover:bg-rose-500/10',
                      Icon: XCircle,
                    },
                  }[claim.verdict];

                  const VerdictIcon = styleMap.Icon;

                  return (
                    <button
                      key={claim.claim_id}
                      type="button"
                      onClick={() => onSelectClaim(isSelected ? null : claim)}
                      onMouseEnter={() => onSelectClaim(claim)}
                      className={`w-full text-left rounded-xl border border-surface-border border-l-4 ${styleMap.border} ${styleMap.bg} p-3 transition-all`}
                    >
                      <div className="flex items-start justify-between gap-3">
                        <div className="flex items-start gap-2 min-w-0">
                          <VerdictIcon className="w-4 h-4 mt-0.5 shrink-0 opacity-90" />
                          <div className="text-xs font-medium text-content-primary leading-relaxed">
                            <MathMarkdown content={claim.claim_text} inline />
                          </div>
                        </div>
                        <div className="flex flex-wrap justify-end items-center gap-1 shrink-0">
                          {claim.supporting_chunk_index !== null && (
                            <span className="font-mono text-[10px] font-semibold px-1.5 py-0.5 rounded bg-accent/15 text-accent-text">
                              [{claim.supporting_chunk_index}]
                            </span>
                          )}
                          <span
                            className={`font-mono text-[10px] font-semibold px-1.5 py-0.5 rounded border ${VERDICT_BADGE[claim.verdict]}`}
                          >
                            {shortVerdict(claim.verdict)} ({Math.round(claim.confidence * 100)}%)
                          </span>
                        </div>
                      </div>

                      {/* Dual-Verifier & MC Dropout Epistemic Uncertainty Badges */}
                      {(claim.gemini_verdict || claim.local_nli_verdict || claim.epistemic_uncertainty !== undefined) && (
                        <div className="flex flex-wrap items-center gap-1.5 mt-2 pl-6 font-mono text-[10px]">
                          {claim.verified_by === 'local_deberta' && (
                            <span className="px-1.5 py-0.5 rounded bg-teal-500/15 text-teal-400 font-semibold">
                              Local DeBERTa (0 API)
                            </span>
                          )}
                          {claim.verified_by === 'gemini_escalated' && (
                            <span className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-400 font-semibold">
                              Escalated → Gemini
                            </span>
                          )}
                          {claim.epistemic_uncertainty !== null && claim.epistemic_uncertainty !== undefined && (
                            <span className="px-1.5 py-0.5 rounded bg-surface-panel text-content-muted">
                              σ = {claim.epistemic_uncertainty.toFixed(3)}
                            </span>
                          )}
                          {claim.gemini_verdict && (
                            <span className={`px-1.5 py-0.5 rounded border ${VERDICT_BADGE[claim.gemini_verdict]}`}>
                              Gemini: {shortVerdict(claim.gemini_verdict)} {claim.gemini_confidence !== null && claim.gemini_confidence !== undefined ? `${Math.round(claim.gemini_confidence * 100)}%` : ''}
                            </span>
                          )}
                          {claim.local_nli_verdict && (
                            <span className={`px-1.5 py-0.5 rounded border ${VERDICT_BADGE[claim.local_nli_verdict]}`}>
                              DeBERTa: {shortVerdict(claim.local_nli_verdict)} {claim.local_nli_confidence !== null && claim.local_nli_confidence !== undefined ? `${Math.round(claim.local_nli_confidence * 100)}%` : ''}
                            </span>
                          )}
                          {claim.verifiers_agree !== null && claim.verifiers_agree !== undefined && (
                            <span className={`px-1.5 py-0.5 rounded ${claim.verifiers_agree ? 'text-emerald-400 bg-emerald-500/10' : 'text-amber-400 bg-amber-500/10'}`}>
                              {claim.verifiers_agree ? 'AGREE' : 'DISAGREE'}
                            </span>
                          )}
                        </div>
                      )}

                      <p className="text-[11px] text-content-muted mt-1.5 pl-6">
                        {claim.explanation}
                      </p>
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="grid grid-cols-3 gap-2.5 text-center">
                <div className="rounded-xl p-3 bg-emerald-500/10 border border-emerald-500/20">
                  <div className="text-xl font-bold font-mono text-emerald-400">
                    {audit.supported_count}
                  </div>
                  <div className="text-[11px] text-content-muted">Supported</div>
                </div>
                <div className="rounded-xl p-3 bg-amber-500/10 border border-amber-500/20">
                  <div className="text-xl font-bold font-mono text-amber-400">
                    {audit.partially_supported_count}
                  </div>
                  <div className="text-[11px] text-content-muted">Partial</div>
                </div>
                <div className="rounded-xl p-3 bg-rose-500/10 border border-rose-500/20">
                  <div className="text-xl font-bold font-mono text-rose-400">
                    {audit.unsupported_count}
                  </div>
                  <div className="text-[11px] text-content-muted">Unsupported</div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
