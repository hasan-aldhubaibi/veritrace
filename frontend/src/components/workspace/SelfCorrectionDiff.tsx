import React, { useState } from 'react';
import { ArrowRight, ChevronDown, ChevronUp, Sparkles, XCircle, CheckCircle2 } from 'lucide-react';
import type { SelfCorrectionDiffData } from '../../types/api';
import { MathMarkdown } from '../common/MathMarkdown';

interface SelfCorrectionDiffProps {
  diff: SelfCorrectionDiffData | null;
}

export const SelfCorrectionDiff: React.FC<SelfCorrectionDiffProps> = ({ diff }) => {
  const [open, setOpen] = useState(true);

  if (!diff || !diff.triggered) return null;

  const initHall = diff.initial_audit ? diff.initial_audit.hallucination_rate * 100 : 0;
  const finalHall = diff.final_audit ? diff.final_audit.hallucination_rate * 100 : 0;
  const deltaPct = (diff.hallucination_reduction * 100).toFixed(1);

  return (
    <div className="rounded-2xl border border-purple-500/35 bg-purple-500/5 dark:bg-purple-950/20 overflow-hidden shadow-sm">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="w-full px-4 py-3 flex items-center justify-between gap-3 bg-purple-500/10 hover:bg-purple-500/15 transition-colors text-left"
      >
        <div className="flex items-center gap-2.5">
          <Sparkles className="w-4 h-4 text-purple-500 shrink-0" />
          <div>
            <h4 className="text-sm font-semibold text-purple-900 dark:text-purple-200">
              Before vs. After Self-Correction Diff (Stage 7 Triggered)
            </h4>
            <p className="text-xs text-purple-700/90 dark:text-purple-300/80">
              Removed or repaired {diff.removed_or_fixed_claims} unsupported claim(s) — Hallucination
              Rate reduced by {deltaPct} pp
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className="font-mono text-xs px-2.5 py-1 rounded-lg bg-white/80 dark:bg-lab-950/80 border border-purple-500/30 text-purple-700 dark:text-purple-300 flex items-center gap-1.5 tabular-nums">
            <span className="text-rose-500 font-semibold">{initHall.toFixed(1)}%</span>
            <ArrowRight className="w-3.5 h-3.5" />
            <span className="text-emerald-500 font-semibold">{finalHall.toFixed(1)}%</span>
          </span>
          {open ? (
            <ChevronUp className="w-4 h-4 text-purple-500" />
          ) : (
            <ChevronDown className="w-4 h-4 text-purple-500" />
          )}
        </div>
      </button>

      {open && (
        <div className="p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Before Column */}
          <div className="rounded-xl border border-rose-500/30 bg-surface-card p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-rose-600 dark:text-rose-400">
                <XCircle className="w-4 h-4" />
                Initial Draft (Pre-Correction)
              </span>
              <span className="font-mono text-[11px] text-rose-500 tabular-nums">
                {diff.initial_unsupported_claims} unsupported
              </span>
            </div>
            <div className="text-xs leading-relaxed text-content-secondary">
              <MathMarkdown content={diff.initial_draft} />
            </div>
            {diff.initial_audit && (
              <div className="pt-2 border-t border-surface-border space-y-1">
                <p className="text-[10px] font-semibold uppercase tracking-wider text-rose-500">
                  Flagged Hallucinations Removed:
                </p>
                {diff.initial_audit.claims
                  .filter((c) => c.verdict !== 'SUPPORTED')
                  .map((c) => (
                    <div
                      key={c.claim_id}
                      className="text-[11px] px-2 py-1 rounded bg-rose-500/10 text-rose-700 dark:text-rose-300"
                    >
                      <span className="font-semibold">[{c.verdict}]</span>{' '}
                      <MathMarkdown content={c.claim_text} inline />
                    </div>
                  ))}
              </div>
            )}
          </div>

          {/* After Column */}
          <div className="rounded-xl border border-emerald-500/30 bg-surface-card p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-600 dark:text-emerald-400">
                <CheckCircle2 className="w-4 h-4" />
                Self-Corrected Final Answer
              </span>
              <span className="font-mono text-[11px] text-emerald-500 tabular-nums">
                {diff.final_unsupported_claims} unsupported
              </span>
            </div>
            <div className="text-xs leading-relaxed text-content-primary">
              <MathMarkdown content={diff.final_answer} />
            </div>
            {diff.final_audit && (
              <div className="pt-2 border-t border-surface-border flex items-center justify-between text-[11px] font-mono text-emerald-600 dark:text-emerald-400">
                <span>
                  Post-Audit Faithfulness: {(diff.final_audit.faithfulness_score * 100).toFixed(1)}%
                </span>
                <span>
                  Verified Claims: {diff.final_audit.supported_count}/
                  {diff.final_audit.claims.length}
                </span>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
