import React, { useEffect, useState } from 'react';
import { Layers, Loader2 } from 'lucide-react';
import { fetchDocumentChunks } from '../../services/apiClient';
import type { Chunk, ChunkingStrategy, DocumentMetadata } from '../../types/api';
import { MathMarkdown } from '../common/MathMarkdown';

interface ChunkViewerProps {
  documents: DocumentMetadata[];
}

export const ChunkViewer: React.FC<ChunkViewerProps> = ({ documents }) => {
  const [selectedDocId, setSelectedDocId] = useState<string>('');
  const [strategy, setStrategy] = useState<ChunkingStrategy>('semantic');
  const [chunks, setChunks] = useState<Chunk[]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!selectedDocId && documents.length > 0) {
      setSelectedDocId(documents[0].doc_id);
    }
  }, [documents, selectedDocId]);

  useEffect(() => {
    if (!selectedDocId) {
      setChunks([]);
      return;
    }
    setLoading(true);
    void fetchDocumentChunks(selectedDocId, strategy)
      .then((res) => setChunks(res.chunks))
      .catch(() => setChunks([]))
      .finally(() => setLoading(false));
  }, [selectedDocId, strategy]);

  return (
    <div className="rounded-2xl border border-surface-border bg-surface-card p-4 space-y-4 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-bold text-content-primary flex items-center gap-2">
            <Layers className="w-4 h-4 text-accent-text" />
            Document Chunk Boundary Inspector
          </h2>
          <p className="text-xs text-content-muted">
            Toggle between Structure-Aware Semantic Chunks and Naive 1000-char Fixed Windows to
            inspect headings, overlap, and token counts.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={selectedDocId}
            onChange={(e) => setSelectedDocId(e.target.value)}
            className="rounded-xl border border-surface-border bg-surface-input px-3 py-1.5 text-xs text-content-primary focus:outline-none focus:ring-2 focus:ring-accent/40"
          >
            {documents.length === 0 ? (
              <option value="">No documents indexed</option>
            ) : (
              documents.map((doc) => (
                <option key={doc.doc_id} value={doc.doc_id}>
                  {doc.filename} ({doc.semantic_chunk_count} sem / {doc.fixed_chunk_count} fix)
                </option>
              ))
            )}
          </select>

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
              Semantic ({chunks.length && strategy === 'semantic' ? chunks.length : 'Header-Aware'})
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
              Fixed (1000-char)
            </button>
          </div>
        </div>
      </div>

      {loading ? (
        <div className="py-10 flex items-center justify-center gap-2 text-xs text-slate-500">
          <Loader2 className="w-4 h-4 animate-spin" />
          Loading chunks...
        </div>
      ) : chunks.length === 0 ? (
        <p className="py-10 text-center text-xs text-slate-500">
          Load the 5-document academic corpus from the Query Workbench to inspect chunk boundaries.
        </p>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 max-h-[540px] overflow-y-auto pr-1">
          {chunks.map((ch) => (
            <div
              key={ch.chunk_id}
              className="rounded-xl border border-surface-border bg-surface-panel/70 p-3 space-y-2"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span className="font-mono text-[11px] font-bold px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800 text-slate-700 dark:text-slate-200">
                    #{ch.chunk_index + 1}
                  </span>
                  <span className="text-xs font-semibold text-slate-800 dark:text-slate-100 truncate">
                    {ch.section_heading}
                  </span>
                </div>
                <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400 shrink-0 tabular-nums">
                  {ch.word_count}w · {ch.char_count}c · ~{ch.token_estimate} tok
                </span>
              </div>

              {ch.strategy === 'semantic' && (
                <div className="font-mono text-[10px] px-2 py-1 rounded bg-teal-500/10 text-teal-700 dark:text-teal-300 truncate">
                  {ch.context_text.split('\n')[0]}
                </div>
              )}

              <div className="text-xs leading-relaxed text-content-secondary bg-surface-card rounded-lg p-2.5 border border-surface-border max-h-56 overflow-y-auto pr-1.5">
                <MathMarkdown content={ch.text} />
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
