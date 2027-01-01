import React, { useEffect, useRef } from 'react';
import { FileSearch, Quote, Sparkles } from 'lucide-react';
import type { RetrievedChunk, VerifiedClaim } from '../../types/api';

interface EvidenceInspectorProps {
  chunks: RetrievedChunk[];
  selectedClaim: VerifiedClaim | null;
}

function renderHighlightedText(text: string, quote: string | null | undefined): React.ReactNode {
  if (!quote || quote.trim().length < 4) {
    return text;
  }
  const needle = quote.trim();
  const idx = text.toLowerCase().indexOf(needle.toLowerCase());
  if (idx === -1) {
    return text;
  }
  const before = text.slice(0, idx);
  const match = text.slice(idx, idx + needle.length);
  const after = text.slice(idx + needle.length);
  return (
    <>
      {before}
      <mark className="px-1 py-0.5 rounded bg-emerald-400/35 dark:bg-emerald-400/30 text-slate-950 dark:text-emerald-100 ring-1 ring-emerald-500/60 font-medium">
        {match}
      </mark>
      {after}
    </>
  );
}

interface ScoreMiniBarProps {
  label: string;
  value: number | null;
  maxVal?: number;
  colorClass: string;
  digits?: number;
}

const ScoreMiniBar: React.FC<ScoreMiniBarProps> = ({
  label,
  value,
  maxVal = 1,
  colorClass,
  digits = 3,
}) => {
  if (value === null || value === undefined) return null;
  const pct = Math.max(4, Math.min(100, (value / maxVal) * 100));
  return (
    <div className="space-y-0.5">
      <div className="flex items-center justify-between text-[10px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
        <span>{label}</span>
        <span className="font-semibold text-slate-700 dark:text-slate-200">
          {value.toFixed(digits)}
        </span>
      </div>
      <div className="h-1.5 w-full rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
        <div className={`h-full rounded-full ${colorClass}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
};

export const EvidenceInspector: React.FC<EvidenceInspectorProps> = ({ chunks, selectedClaim }) => {
  const cardRefs = useRef<Record<number, HTMLDivElement | null>>({});

  useEffect(() => {
    const targetIdx = selectedClaim?.supporting_chunk_index;
    if (targetIdx && cardRefs.current[targetIdx]) {
      cardRefs.current[targetIdx]?.scrollIntoView({
        behavior: 'smooth',
        block: 'nearest',
      });
    }
  }, [selectedClaim]);

  const maxBm25 = Math.max(
    1,
    ...chunks.map((c) => (c.bm25_score !== null ? c.bm25_score : 0)),
  );
  const maxRrf = Math.max(
    0.04,
    ...chunks.map((c) => (c.rrf_score !== null ? c.rrf_score : 0)),
  );

  return (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-lab-900 p-4 space-y-3 shadow-sm">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <FileSearch className="w-4 h-4 text-teal-500" />
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Evidence Inspector
          </h2>
        </div>
        <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
          Top-{chunks.length} Chunks
        </span>
      </div>

      {selectedClaim && selectedClaim.supporting_chunk_index && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-2.5 text-[11px] text-emerald-800 dark:text-emerald-200 flex items-start gap-2">
          <Quote className="w-3.5 h-3.5 mt-0.5 shrink-0 text-emerald-500" />
          <div className="min-w-0">
            <span className="font-semibold">
              Highlighting Evidence in Chunk [{selectedClaim.supporting_chunk_index}]
            </span>
            {selectedClaim.supporting_quote && (
              <p className="italic opacity-90 mt-0.5 truncate">
                &ldquo;{selectedClaim.supporting_quote}&rdquo;
              </p>
            )}
          </div>
        </div>
      )}

      {chunks.length === 0 ? (
        <div className="py-12 text-center text-xs text-slate-500 dark:text-slate-400 space-y-2">
          <Sparkles className="w-6 h-6 mx-auto opacity-40" />
          <p>Run a RAG query to inspect Dense, BM25, RRF, Rerank, and CRAG evidence scores.</p>
        </div>
      ) : (
        <div className="space-y-3 max-h-[calc(100vh-220px)] overflow-y-auto pr-0.5">
          {chunks.map((chunk, i) => {
            const oneBased = i + 1;
            const isHighlighted = selectedClaim?.supporting_chunk_index === oneBased;
            const quoteToHighlight = isHighlighted ? selectedClaim?.supporting_quote : null;

            const gradeStyle =
              chunk.crag_grade === 'RELEVANT'
                ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30'
                : chunk.crag_grade === 'AMBIGUOUS'
                  ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30'
                  : 'bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/30';

            return (
              <div
                key={chunk.chunk_id}
                ref={(el) => {
                  cardRefs.current[oneBased] = el;
                }}
                className={`rounded-xl border p-3 space-y-2.5 transition-all ${
                  isHighlighted
                    ? 'border-emerald-500 ring-2 ring-emerald-500/40 bg-emerald-500/5 dark:bg-emerald-950/20 shadow-md'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-lab-950/60'
                }`}
              >
                {/* Header row */}
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <span className="font-mono text-[11px] font-bold px-1.5 py-0.5 rounded bg-blue-600 text-white">
                        [{oneBased}]
                      </span>
                      <span className="text-xs font-semibold text-slate-800 dark:text-slate-100 truncate">
                        {chunk.filename}
                      </span>
                      {chunk.page_number !== null && (
                        <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800 text-slate-600 dark:text-slate-400">
                          p.{chunk.page_number}
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] text-slate-500 dark:text-slate-400 truncate mt-0.5">
                      {chunk.section_heading}
                    </p>
                  </div>

                  {chunk.crag_grade && (
                    <span
                      title={chunk.crag_reason || ''}
                      className={`text-[10px] font-mono font-semibold px-1.5 py-0.5 rounded border shrink-0 ${gradeStyle}`}
                    >
                      {chunk.crag_grade}
                    </span>
                  )}
                </div>

                {/* Score Bars Grid */}
                <div className="grid grid-cols-2 gap-x-3 gap-y-1.5 pt-1">
                  <ScoreMiniBar
                    label="Dense Cosine"
                    value={chunk.dense_score}
                    maxVal={1}
                    colorClass="bg-blue-500"
                    digits={3}
                  />
                  <ScoreMiniBar
                    label="BM25 Lexical"
                    value={chunk.bm25_score}
                    maxVal={maxBm25}
                    colorClass="bg-amber-500"
                    digits={2}
                  />
                  <ScoreMiniBar
                    label="RRF (k=60)"
                    value={chunk.rrf_score}
                    maxVal={maxRrf}
                    colorClass="bg-indigo-500"
                    digits={4}
                  />
                  <ScoreMiniBar
                    label="Cross-Encoder"
                    value={chunk.rerank_score}
                    maxVal={1}
                    colorClass="bg-teal-500"
                    digits={3}
                  />
                </div>

                {chunk.crag_reason && (
                  <p className="text-[11px] text-slate-500 dark:text-slate-400 italic border-l-2 border-slate-300 dark:border-slate-700 pl-2">
                    CRAG: {chunk.crag_reason}
                  </p>
                )}

                {/* Verbatim Chunk Passage */}
                <div className="text-xs leading-relaxed text-slate-700 dark:text-slate-300 bg-white dark:bg-lab-900 rounded-lg p-2.5 border border-slate-200/70 dark:border-slate-800 max-h-48 overflow-y-auto whitespace-pre-wrap">
                  {renderHighlightedText(chunk.text, quoteToHighlight)}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
