import React, { useState } from 'react';
import { ArrowDown, ArrowUp, Clock, Loader2, Search, Sparkles } from 'lucide-react';
import { compareRetrieval } from '../../services/apiClient';
import type {
  ChunkingStrategy,
  RetrieverCompareEntry,
  RetrieverCompareResponse,
} from '../../types/api';
import { MathMarkdown } from '../common/MathMarkdown';

const PRESET_QUERIES = [
  'NF4 double quantization memory savings 65B',
  'BM25 k1 saturation parameter b length normalization',
  'PagedAttention KV-cache waste 16 tokens copy-on-write',
];

interface ColumnProps {
  title: string;
  subtitle: string;
  badgeColor: string;
  timingMs?: number;
  entries: RetrieverCompareEntry[];
  scoreKey: 'dense' | 'bm25' | 'rerank';
  showShift?: boolean;
}

const ComparisonColumn: React.FC<ColumnProps> = ({
  title,
  subtitle,
  badgeColor,
  timingMs,
  entries,
  scoreKey,
  showShift,
}) => (
  <div className="rounded-2xl border border-surface-border bg-surface-card p-4 space-y-3 shadow-sm">
    <div className="flex items-start justify-between gap-2 pb-2 border-b border-surface-border">
      <div>
        <h3 className="text-sm font-semibold text-content-primary">{title}</h3>
        <p className="text-[11px] text-content-muted">{subtitle}</p>
      </div>
      {timingMs !== undefined && (
        <span className="inline-flex items-center gap-1 font-mono text-[11px] px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 tabular-nums shrink-0">
          <Clock className="w-3 h-3" />
          {timingMs.toFixed(1)}ms
        </span>
      )}
    </div>

    <div className="space-y-2.5 max-h-[600px] overflow-y-auto pr-0.5">
      {entries.length === 0 ? (
        <p className="text-xs text-slate-500 py-8 text-center">No matching passages returned.</p>
      ) : (
        entries.map((entry) => {
          const ch = entry.chunk;
          const mainScore =
            scoreKey === 'dense'
              ? ch.dense_score?.toFixed(4)
              : scoreKey === 'bm25'
                ? ch.bm25_score?.toFixed(2)
                : ch.rerank_score?.toFixed(4);

          return (
            <div
              key={ch.chunk_id}
              className="rounded-xl border border-surface-border bg-surface-panel/70 p-3 space-y-1.5"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span
                    className={`font-mono text-[11px] font-bold px-1.5 py-0.5 rounded ${badgeColor}`}
                  >
                    #{ch.rank}
                  </span>
                  <span className="text-xs font-semibold text-slate-800 dark:text-slate-100 truncate">
                    {ch.filename}
                  </span>
                </div>
                <span className="font-mono text-[11px] font-semibold text-slate-700 dark:text-slate-200 tabular-nums shrink-0">
                  {mainScore ?? '—'}
                </span>
              </div>

              <p className="text-[11px] text-slate-500 dark:text-slate-400 truncate">
                {ch.section_heading}
              </p>

              {showShift && (
                <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono tabular-nums">
                  {entry.rank_shift_vs_dense !== null && entry.rank_shift_vs_dense !== 0 && (
                    <span
                      className={`inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded ${
                        entry.rank_shift_vs_dense > 0
                          ? 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-400'
                          : 'bg-rose-500/15 text-rose-600 dark:text-rose-400'
                      }`}
                    >
                      {entry.rank_shift_vs_dense > 0 ? (
                        <ArrowUp className="w-3 h-3" />
                      ) : (
                        <ArrowDown className="w-3 h-3" />
                      )}
                      {entry.rank_shift_vs_dense > 0 ? '+' : ''}
                      {entry.rank_shift_vs_dense} vs Dense
                    </span>
                  )}
                  {entry.rank_shift_vs_bm25 !== null && entry.rank_shift_vs_bm25 !== 0 && (
                    <span
                      className={`inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded ${
                        entry.rank_shift_vs_bm25 > 0
                          ? 'bg-teal-500/15 text-teal-600 dark:text-teal-400'
                          : 'bg-amber-500/15 text-amber-600 dark:text-amber-400'
                      }`}
                    >
                      {entry.rank_shift_vs_bm25 > 0 ? (
                        <ArrowUp className="w-3 h-3" />
                      ) : (
                        <ArrowDown className="w-3 h-3" />
                      )}
                      {entry.rank_shift_vs_bm25 > 0 ? '+' : ''}
                      {entry.rank_shift_vs_bm25} vs BM25
                    </span>
                  )}
                  {ch.rrf_score !== null && (
                    <span className="px-1.5 py-0.5 rounded bg-indigo-500/10 text-indigo-600 dark:text-indigo-400">
                      RRF {ch.rrf_score.toFixed(4)}
                    </span>
                  )}
                </div>
              )}

              <div className="text-[11px] leading-relaxed text-content-secondary max-h-28 overflow-y-auto pr-1">
                <MathMarkdown content={ch.text} />
              </div>
            </div>
          );
        })
      )}
    </div>
  </div>
);

export const RetrieverComparisonLab: React.FC = () => {
  const [query, setQuery] = useState(PRESET_QUERIES[0]);
  const [strategy, setStrategy] = useState<ChunkingStrategy>('semantic');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<RetrieverCompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleCompare = async (overrideQuery?: string): Promise<void> => {
    const q = (overrideQuery ?? query).trim();
    if (!q) return;
    if (overrideQuery) setQuery(overrideQuery);
    setLoading(true);
    setError(null);
    try {
      const res = await compareRetrieval(q, strategy, 6);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Comparison request failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="rounded-2xl border border-surface-border bg-surface-card p-4 space-y-3 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-bold text-content-primary flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-accent-text" />
              Side-by-Side Retriever Comparison Lab
            </h2>
            <p className="text-xs text-content-muted">
              Compare Dense Vector (BAAI/bge-base-en-v1.5) vs Sparse Lexical (BM25) vs Hybrid RRF +
              Cross-Encoder Reranking live — zero LLM API quota needed.
            </p>
          </div>

          <div className="inline-flex rounded-lg p-0.5 bg-slate-100 dark:bg-lab-950 border border-slate-200 dark:border-slate-800 text-xs">
            <button
              type="button"
              onClick={() => setStrategy('semantic')}
              className={`px-3 py-1 rounded-md font-semibold ${
                strategy === 'semantic'
                  ? 'bg-teal-600 text-white'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              Semantic Chunks
            </button>
            <button
              type="button"
              onClick={() => setStrategy('fixed')}
              className={`px-3 py-1 rounded-md font-semibold ${
                strategy === 'fixed'
                  ? 'bg-amber-600 text-white'
                  : 'text-slate-600 dark:text-slate-400'
              }`}
            >
              Fixed Chunks
            </button>
          </div>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleCompare();
          }}
          className="flex flex-col sm:flex-row gap-2"
        >
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Enter a technical query with acronyms, formulas, or constants..."
            className="flex-1 rounded-xl border border-surface-border bg-surface-input px-3.5 py-2 text-sm text-content-primary placeholder:text-content-placeholder focus:outline-none focus:ring-2 focus:ring-accent/40 focus:border-accent/60"
          />
          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="inline-flex items-center justify-center gap-2 px-5 py-2 rounded-xl text-xs font-semibold bg-accent hover:bg-accent-hover disabled:opacity-50 text-accent-fg shadow-md shadow-black/20"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />}
            Compare Retrievers
          </button>
        </form>

        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          <span className="text-slate-500">Presets:</span>
          {PRESET_QUERIES.map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => void handleCompare(p)}
              className="px-2.5 py-1 rounded-lg border border-surface-border bg-surface-panel text-content-secondary hover:border-accent/60 transition-colors"
            >
              {p}
            </button>
          ))}
        </div>

        {error && <p className="text-xs text-rose-500">{error}</p>}
      </div>

      {result && (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
          <ComparisonColumn
            title="Base Dense Only"
            subtitle="BAAI/bge-base-en-v1.5 Cosine"
            badgeColor="bg-accent text-accent-fg"
            timingMs={result.timings_ms.dense_ms}
            entries={result.dense_only}
            scoreKey="dense"
          />
          <ComparisonColumn
            title="Fine-Tuned Dense"
            subtitle={
              result.finetuned_available
                ? 'VeriTrace Fine-Tuned BGE-small'
                : 'Train model in Training Studio'
            }
            badgeColor="bg-emerald-600 text-white"
            timingMs={result.timings_ms.finetuned_dense_ms}
            entries={result.finetuned_dense ?? []}
            scoreKey="dense"
            showShift
          />
          <ComparisonColumn
            title="BM25 Sparse Only"
            subtitle="Okapi BM25 + Technical Tokenizer"
            badgeColor="bg-amber-600 text-white"
            timingMs={result.timings_ms.bm25_ms}
            entries={result.bm25_only}
            scoreKey="bm25"
          />
          <ComparisonColumn
            title="Hybrid RRF + Rerank"
            subtitle="RRF (k=60) + bge-reranker-base"
            badgeColor="bg-teal-600 text-white"
            timingMs={(result.timings_ms.rrf_ms ?? 0) + (result.timings_ms.rerank_ms ?? 0)}
            entries={result.hybrid_reranked}
            scoreKey="rerank"
            showShift
          />
        </div>
      )}
    </div>
  );
};
