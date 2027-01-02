import React from 'react';
import { Award, ShieldCheck, TrendingDown, TrendingUp } from 'lucide-react';
import type { AblationReport } from '../../types/api';

interface KpiSummaryCardsProps {
  report: AblationReport;
}

function fmtPct(v: number | null | undefined): string {
  if (v === null || v === undefined) return '—';
  return `${(v * 100).toFixed(1)}%`;
}

function fmtDelta(v: number | undefined, invertSign = false): string {
  if (v === undefined) return 'No baseline';
  const pct = v * 100;
  if (invertSign) {
    return `${pct >= 0 ? '-' : '+'}${Math.abs(pct).toFixed(1)} pp`;
  }
  return `${pct >= 0 ? '+' : ''}${pct.toFixed(1)} pp`;
}

export const KpiSummaryCards: React.FC<KpiSummaryCardsProps> = ({ report }) => {
  const bestSummary =
    report.summaries.find((s) => s.config_name === 'veritrace_finetuned') ??
    report.summaries.find((s) => s.config_name === 'veritrace_full') ??
    report.summaries[report.summaries.length - 1];

  if (!bestSummary) return null;

  const accLift = report.deltas.accuracy_lift_vs_naive_rag ?? report.deltas.accuracy_lift_vs_plain_llm;
  const accBaselineLabel =
    report.deltas.accuracy_lift_vs_naive_rag !== undefined ? 'vs Naive RAG' : 'vs Plain LLM';

  const hallDrop =
    report.deltas.hallucination_reduction_vs_plain_llm ??
    report.deltas.hallucination_reduction_vs_naive_rag;
  const hallBaselineLabel =
    report.deltas.hallucination_reduction_vs_plain_llm !== undefined
      ? 'vs Plain LLM'
      : 'vs Naive RAG';

  const mrrGain = report.deltas.mrr_gain_vs_naive_rag;
  const recallGain = report.deltas.recall_gain_vs_naive_rag;

  const cards = [
    {
      title: 'Answer Accuracy',
      value: fmtPct(bestSummary.answer_accuracy),
      delta: `${fmtDelta(accLift)} ${accBaselineLabel}`,
      sub: `${bestSummary.display_name} · SemSim ${fmtPct(bestSummary.semantic_similarity)}`,
      icon: Award,
      accent: 'text-accent-text bg-accent/10 border-accent/25',
    },
    {
      title: 'Hallucination Rate',
      value: fmtPct(bestSummary.hallucination_rate),
      delta: `${fmtDelta(hallDrop, true)} ${hallBaselineLabel}`,
      sub: `Abstention Acc: ${fmtPct(bestSummary.abstention_accuracy)}`,
      icon: TrendingDown,
      accent: 'text-rose-500 bg-rose-500/10 border-rose-500/25',
    },
    {
      title: 'Faithfulness Score',
      value: fmtPct(bestSummary.faithfulness_score),
      delta:
        bestSummary.self_correction_recovery_rate !== null
          ? `Recovery ${fmtPct(bestSummary.self_correction_recovery_rate)}`
          : `${bestSummary.self_correction_triggers} self-corrections`,
      sub: `CRAG: ${bestSummary.crag_rewrite_triggers} · Lat: ${bestSummary.mean_latency_s.toFixed(2)}s${
        bestSummary.mean_api_calls_saved_pct !== null && bestSummary.mean_api_calls_saved_pct !== undefined
          ? ` · API -${bestSummary.mean_api_calls_saved_pct.toFixed(0)}%`
          : bestSummary.mean_cohens_kappa !== null && bestSummary.mean_cohens_kappa !== undefined
            ? ` · κ=${bestSummary.mean_cohens_kappa.toFixed(2)}`
            : ''
      }`,
      icon: ShieldCheck,
      accent: 'text-emerald-500 bg-emerald-500/10 border-emerald-500/25',
    },
    {
      title: 'Retrieval MRR / Recall@5',
      value: `${fmtPct(bestSummary.mrr)} / ${fmtPct(bestSummary.recall_at_5)}`,
      delta:
        mrrGain !== undefined
          ? `MRR ${fmtDelta(mrrGain)} · Rec ${fmtDelta(recallGain)}`
          : `NDCG@5 ${fmtPct(bestSummary.ndcg_at_5)}`,
      sub: `Precision@5: ${fmtPct(bestSummary.precision_at_5)} · NDCG@5: ${fmtPct(bestSummary.ndcg_at_5)}`,
      icon: TrendingUp,
      accent: 'text-indigo-500 bg-indigo-500/10 border-indigo-500/25',
    },
  ];

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
      {cards.map((card) => {
        const Icon = card.icon;
        return (
          <div
            key={card.title}
            className="rounded-2xl border border-surface-border bg-surface-card p-4 shadow-sm space-y-2"
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-content-muted">
                {card.title}
              </span>
              <span className={`p-1.5 rounded-lg border ${card.accent}`}>
                <Icon className="w-4 h-4" />
              </span>
            </div>
            <div className="text-2xl font-bold font-mono tracking-tight text-content-primary tabular-nums">
              {card.value}
            </div>
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span className="font-mono font-semibold text-teal-600 dark:text-teal-400">
                {card.delta}
              </span>
            </div>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 truncate">{card.sub}</p>
          </div>
        );
      })}
    </div>
  );
};
