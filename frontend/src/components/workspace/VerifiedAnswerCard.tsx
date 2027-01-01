import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Coins,
  Eye,
  FileCheck2,
  ShieldAlert,
  ShieldCheck,
  ShieldOff,
  XCircle,
} from 'lucide-react';
import type { QueryResponse, VerifiedClaim } from '../../types/api';

interface VerifiedAnswerCardProps {
  response: QueryResponse;
  selectedClaim: VerifiedClaim | null;
  onSelectClaim: (claim: VerifiedClaim | null) => void;
}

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
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-lab-900 shadow-sm overflow-hidden">
      {/* Top KPI Telemetry Header */}
      <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-lab-950/70 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          {response.is_abstention ? (
            <ShieldOff className="w-5 h-5 text-amber-500" />
          ) : audit && audit.hallucination_rate <= 0.15 ? (
            <ShieldCheck className="w-5 h-5 text-emerald-500" />
          ) : audit ? (
            <ShieldAlert className="w-5 h-5 text-rose-500" />
          ) : (
            <FileCheck2 className="w-5 h-5 text-blue-500" />
          )}
          <div>
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              {response.config.mode === 'plain_llm'
                ? 'Plain LLM Answer (Ungrounded)'
                : response.is_abstention
                  ? 'Calibrated Abstention'
                  : 'Verified Grounded Answer'}
            </h3>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              {hasClaims
                ? 'Click or hover any claim below to highlight its exact verbatim quote in the Evidence Inspector.'
                : `Model: ${response.model_used}`}
            </p>
          </div>
        </div>

        {/* Live Telemetry Pills */}
        <div className="flex flex-wrap items-center gap-2 text-xs font-mono tabular-nums">
          {audit && (
            <>
              <span
                className={`px-2.5 py-1 rounded-lg border font-semibold ${
                  audit.faithfulness_score >= 0.85
                    ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-600 dark:text-emerald-400'
                    : audit.faithfulness_score >= 0.6
                      ? 'bg-amber-500/10 border-amber-500/30 text-amber-600 dark:text-amber-400'
                      : 'bg-rose-500/10 border-rose-500/30 text-rose-600 dark:text-rose-400'
                }`}
              >
                Faithfulness {faithPct}
              </span>
              <span
                className={`px-2.5 py-1 rounded-lg border font-semibold ${
                  audit.hallucination_rate === 0
                    ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-600 dark:text-emerald-400'
                    : audit.hallucination_rate <= 0.15
                      ? 'bg-amber-500/10 border-amber-500/30 text-amber-600 dark:text-amber-400'
                      : 'bg-rose-500/10 border-rose-500/30 text-rose-600 dark:text-rose-400'
                }`}
              >
                Hallucination {hallPct}
              </span>
              {!audit.is_abstention && (
                <span className="px-2.5 py-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-lab-900 text-slate-700 dark:text-slate-300">
                  Claims {audit.supported_count}/{audit.claims.length}
                </span>
              )}
            </>
          )}
          <span className="inline-flex items-center gap-1 px-2 py-1 rounded-lg border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400">
            <Clock className="w-3.5 h-3.5" />
            {(response.total_latency_ms / 1000).toFixed(2)}s
          </span>
          <span className="inline-flex items-center gap-1 px-2 py-1 rounded-lg border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-400">
            <Coins className="w-3.5 h-3.5" />
            {response.token_usage.total_tokens.toLocaleString()} tok
          </span>
        </div>
      </div>

      {/* Main Answer Content */}
      <div className="p-5 space-y-4">
        {response.is_abstention && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3.5 text-sm text-amber-800 dark:text-amber-200 flex items-start gap-2.5">
            <ShieldCheck className="w-5 h-5 text-amber-500 shrink-0 mt-0.5" />
            <div>
              <p className="font-semibold">Faithful Abstention Confirmed</p>
              <p className="text-xs opacity-90 mt-0.5">
                VeriTrace detected that the indexed corpus does not contain sufficient evidence for
                this query and refused to fabricate claims from parametric memory.
              </p>
            </div>
          </div>
        )}

        {/* Formatted Final Answer (Always Visible cleanly) */}
        <div className="prose prose-sm dark:prose-invert max-w-none leading-relaxed text-slate-800 dark:text-slate-100">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{response.final_answer}</ReactMarkdown>
        </div>

        {/* Atomic Claim Verification Inspector */}
        {hasClaims && audit && (
          <div className="pt-4 border-t border-slate-200 dark:border-slate-800 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Eye className="w-4 h-4 text-blue-500" />
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400">
                  Atomic Claim Verification Matrix ({audit.claims.length} Claims)
                </h4>
              </div>
              <div className="inline-flex rounded-lg p-0.5 bg-slate-100 dark:bg-lab-950 border border-slate-200 dark:border-slate-800 text-[11px]">
                <button
                  type="button"
                  onClick={() => setViewMode('claims')}
                  className={`px-2 py-0.5 rounded font-medium ${
                    viewMode === 'claims'
                      ? 'bg-white dark:bg-slate-800 text-blue-600 dark:text-blue-400 shadow-sm'
                      : 'text-slate-500'
                  }`}
                >
                  Interactive Claims
                </button>
                <button
                  type="button"
                  onClick={() => setViewMode('markdown')}
                  className={`px-2 py-0.5 rounded font-medium ${
                    viewMode === 'markdown'
                      ? 'bg-white dark:bg-slate-800 text-blue-600 dark:text-blue-400 shadow-sm'
                      : 'text-slate-500'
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
                      badge: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300',
                      Icon: CheckCircle2,
                    },
                    PARTIALLY_SUPPORTED: {
                      border: 'border-l-amber-500',
                      bg: isSelected
                        ? 'bg-amber-500/15 ring-1 ring-amber-500/50'
                        : 'bg-amber-500/5 hover:bg-amber-500/10',
                      badge: 'bg-amber-500/15 text-amber-700 dark:text-amber-300',
                      Icon: AlertTriangle,
                    },
                    UNSUPPORTED: {
                      border: 'border-l-rose-500',
                      bg: isSelected
                        ? 'bg-rose-500/15 ring-1 ring-rose-500/50'
                        : 'bg-rose-500/5 hover:bg-rose-500/10',
                      badge: 'bg-rose-500/15 text-rose-700 dark:text-rose-300',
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
                      className={`w-full text-left rounded-xl border border-slate-200/70 dark:border-slate-800 border-l-4 ${styleMap.border} ${styleMap.bg} p-3 transition-all`}
                    >
                      <div className="flex items-start justify-between gap-3">
                        <div className="flex items-start gap-2 min-w-0">
                          <VerdictIcon className="w-4 h-4 mt-0.5 shrink-0 opacity-90" />
                          <p className="text-xs font-medium text-slate-800 dark:text-slate-100 leading-relaxed">
                            {claim.claim_text}
                          </p>
                        </div>
                        <div className="flex items-center gap-1.5 shrink-0">
                          {claim.supporting_chunk_index !== null && (
                            <span className="font-mono text-[10px] font-semibold px-1.5 py-0.5 rounded bg-blue-500/15 text-blue-600 dark:text-blue-400">
                              Chunk [{claim.supporting_chunk_index}]
                            </span>
                          )}
                          <span
                            className={`font-mono text-[10px] font-semibold px-1.5 py-0.5 rounded ${styleMap.badge}`}
                          >
                            {claim.verdict.replace('_', ' ')} ({Math.round(claim.confidence * 100)}%)
                          </span>
                        </div>
                      </div>
                      <p className="text-[11px] text-slate-600 dark:text-slate-400 mt-1.5 pl-6">
                        {claim.explanation}
                      </p>
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="grid grid-cols-3 gap-2.5 text-center">
                <div className="rounded-xl p-3 bg-emerald-500/10 border border-emerald-500/20">
                  <div className="text-xl font-bold font-mono text-emerald-600 dark:text-emerald-400">
                    {audit.supported_count}
                  </div>
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">Supported</div>
                </div>
                <div className="rounded-xl p-3 bg-amber-500/10 border border-amber-500/20">
                  <div className="text-xl font-bold font-mono text-amber-600 dark:text-amber-400">
                    {audit.partially_supported_count}
                  </div>
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">Partial</div>
                </div>
                <div className="rounded-xl p-3 bg-rose-500/10 border border-rose-500/20">
                  <div className="text-xl font-bold font-mono text-rose-600 dark:text-rose-400">
                    {audit.unsupported_count}
                  </div>
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">Unsupported</div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
