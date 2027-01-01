import React, { useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Filter, Sparkles } from 'lucide-react';
import type { AblationReport, EvalConfigName, QuestionCategory, QuestionResult } from '../../types/api';

interface QuestionAuditTableProps {
  report: AblationReport;
}

const CATEGORIES: { id: 'all' | QuestionCategory; label: string }[] = [
  { id: 'all', label: 'All Categories' },
  { id: 'single_hop', label: 'Single-Hop' },
  { id: 'numerical_exact', label: 'Numerical Exact' },
  { id: 'multi_hop', label: 'Multi-Hop' },
  { id: 'unanswerable_trap', label: 'Unanswerable Trap' },
];

const CONFIG_SHORT: Record<EvalConfigName, string> = {
  plain_llm: 'Plain LLM',
  naive_rag: 'Naive RAG',
  hybrid_rerank_rag: 'Hybrid+Rerank',
  crag_rag: 'CRAG+Audit',
  veritrace_full: 'VeriTrace Full',
};

export const QuestionAuditTable: React.FC<QuestionAuditTableProps> = ({ report }) => {
  const [catFilter, setCatFilter] = useState<'all' | QuestionCategory>('all');
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const grouped = useMemo(() => {
    const map = new Map<
      string,
      {
        question_id: string;
        category: QuestionCategory;
        question: string;
        ground_truth_answer: string;
        is_unanswerable: boolean;
        byConfig: Record<string, QuestionResult>;
      }
    >();

    for (const r of report.results) {
      let entry = map.get(r.question_id);
      if (!entry) {
        entry = {
          question_id: r.question_id,
          category: r.category,
          question: r.question,
          ground_truth_answer: r.ground_truth_answer,
          is_unanswerable: r.is_unanswerable,
          byConfig: {},
        };
        map.set(r.question_id, entry);
      }
      entry.byConfig[r.config_name] = r;
    }

    return Array.from(map.values())
      .filter((item) => catFilter === 'all' || item.category === catFilter)
      .sort((a, b) => a.question_id.localeCompare(b.question_id));
  }, [report.results, catFilter]);

  const configs = report.configs_evaluated;

  return (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-lab-900 overflow-hidden shadow-sm">
      <div className="p-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Filter className="w-4 h-4 text-blue-500" />
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Per-Question Audit Inspector ({grouped.length} questions)
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {CATEGORIES.map((cat) => (
            <button
              key={cat.id}
              type="button"
              onClick={() => setCatFilter(cat.id)}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold transition-colors ${
                catFilter === cat.id
                  ? 'bg-blue-600 text-white'
                  : 'bg-slate-100 dark:bg-lab-950 text-slate-600 dark:text-slate-400 hover:bg-slate-200 dark:hover:bg-slate-800'
              }`}
            >
              {cat.label}
            </button>
          ))}
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="bg-slate-50 dark:bg-lab-950/80 border-b border-slate-200 dark:border-slate-800 text-[11px] text-slate-500 dark:text-slate-400 uppercase tracking-wider">
              <th className="py-2.5 px-3 w-10" />
              <th className="py-2.5 px-3 w-16">ID</th>
              <th className="py-2.5 px-3 w-36">Category</th>
              <th className="py-2.5 px-3">Question</th>
              {configs.map((cfg) => (
                <th key={cfg} className="py-2.5 px-3 text-center whitespace-nowrap">
                  {CONFIG_SHORT[cfg]}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800">
            {grouped.map((row) => {
              const isOpen = expandedId === row.question_id;
              return (
                <React.Fragment key={row.question_id}>
                  <tr
                    onClick={() => setExpandedId(isOpen ? null : row.question_id)}
                    className="cursor-pointer hover:bg-slate-50 dark:hover:bg-slate-800/40 transition-colors"
                  >
                    <td className="py-2.5 px-3 text-slate-400">
                      {isOpen ? (
                        <ChevronDown className="w-4 h-4" />
                      ) : (
                        <ChevronRight className="w-4 h-4" />
                      )}
                    </td>
                    <td className="py-2.5 px-3 font-mono font-semibold text-slate-700 dark:text-slate-200">
                      {row.question_id}
                    </td>
                    <td className="py-2.5 px-3">
                      <span className="font-mono text-[10px] px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                        {row.category}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-slate-800 dark:text-slate-200 max-w-md truncate">
                      {row.question}
                    </td>
                    {configs.map((cfg) => {
                      const cell = row.byConfig[cfg];
                      if (!cell) {
                        return (
                          <td key={cfg} className="py-2.5 px-3 text-center text-slate-400">
                            —
                          </td>
                        );
                      }
                      const scoreVal = row.is_unanswerable
                        ? cell.abstention_correct
                          ? 1
                          : 0
                        : (cell.answer_accuracy ?? 0);
                      const pillColor =
                        scoreVal >= 0.9
                          ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                          : scoreVal >= 0.5
                            ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
                            : 'bg-rose-500/15 text-rose-700 dark:text-rose-300';

                      return (
                        <td key={cfg} className="py-2.5 px-3 text-center font-mono tabular-nums">
                          <span
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded font-semibold text-[11px] ${pillColor}`}
                          >
                            {row.is_unanswerable
                              ? cell.abstention_correct
                                ? 'ABSTAIN'
                                : 'HALLUC'
                              : `${Math.round(scoreVal * 100)}%`}
                            {cell.self_correction_triggered && (
                              <Sparkles className="w-3 h-3 text-purple-500" />
                            )}
                          </span>
                        </td>
                      );
                    })}
                  </tr>

                  {isOpen && (
                    <tr className="bg-slate-50/80 dark:bg-lab-950/70">
                      <td colSpan={4 + configs.length} className="p-4 space-y-3">
                        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-3">
                          <p className="text-[11px] font-semibold uppercase tracking-wider text-emerald-600 dark:text-emerald-400 mb-1">
                            Gold-Standard Ground Truth Answer
                          </p>
                          <p className="text-xs text-slate-800 dark:text-slate-200 leading-relaxed">
                            {row.ground_truth_answer}
                          </p>
                        </div>

                        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
                          {configs.map((cfg) => {
                            const res = row.byConfig[cfg];
                            if (!res) return null;
                            return (
                              <div
                                key={cfg}
                                className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-lab-900 p-3 space-y-2"
                              >
                                <div className="flex items-center justify-between gap-2">
                                  <span className="font-semibold text-xs text-slate-900 dark:text-white">
                                    {CONFIG_SHORT[cfg]}
                                  </span>
                                  <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400 tabular-nums">
                                    Faith {(res.faithfulness_score * 100).toFixed(0)}% · Halluc{' '}
                                    {(res.hallucination_rate * 100).toFixed(0)}% ·{' '}
                                    {res.latency_s.toFixed(2)}s
                                  </span>
                                </div>
                                <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed whitespace-pre-wrap max-h-40 overflow-y-auto">
                                  {res.generated_answer}
                                </p>
                                {res.accuracy_reasoning && (
                                  <p className="text-[11px] italic text-slate-500 dark:text-slate-400 border-t border-slate-100 dark:border-slate-800 pt-1.5">
                                    Judge: {res.accuracy_reasoning}
                                  </p>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      </td>
                    </tr>
                  )}
                </React.Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
