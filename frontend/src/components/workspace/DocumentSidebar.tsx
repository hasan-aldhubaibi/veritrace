import React, { useRef, useState } from 'react';
import {
  BookMarked,
  CheckCircle2,
  FileText,
  Loader2,
  Trash2,
  UploadCloud,
  AlertCircle,
} from 'lucide-react';
import {
  deleteDocument,
  loadBenchmarkCorpus,
  uploadDocumentFile,
} from '../../services/apiClient';
import type { DocumentMetadata } from '../../types/api';

interface DocumentSidebarProps {
  documents: DocumentMetadata[];
  onRefresh: () => Promise<void>;
}

export const DocumentSidebar: React.FC<DocumentSidebarProps> = ({ documents, onRefresh }) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [loadingCorpus, setLoadingCorpus] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  const totalSemanticChunks = documents.reduce((acc, d) => acc + d.semantic_chunk_count, 0);

  const handleLoadCorpus = async (): Promise<void> => {
    setLoadingCorpus(true);
    setStatusMsg(null);
    try {
      const res = await loadBenchmarkCorpus(false);
      await onRefresh();
      setStatusMsg({ type: 'ok', text: res.message });
    } catch (err) {
      setStatusMsg({
        type: 'err',
        text: err instanceof Error ? err.message : 'Failed to load benchmark corpus.',
      });
    } finally {
      setLoadingCorpus(false);
    }
  };

  const handleFiles = async (files: FileList | null): Promise<void> => {
    if (!files || files.length === 0) return;
    setUploading(true);
    setStatusMsg(null);
    let uploadedCount = 0;
    try {
      for (const file of Array.from(files)) {
        await uploadDocumentFile(file, false);
        uploadedCount += 1;
      }
      await onRefresh();
      setStatusMsg({
        type: 'ok',
        text: `Indexed ${uploadedCount} document${uploadedCount === 1 ? '' : 's'} cleanly.`,
      });
    } catch (err) {
      setStatusMsg({
        type: 'err',
        text: err instanceof Error ? err.message : 'Upload failed.',
      });
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleDelete = async (docId: string): Promise<void> => {
    setDeletingId(docId);
    setStatusMsg(null);
    try {
      await deleteDocument(docId);
      await onRefresh();
    } catch (err) {
      setStatusMsg({
        type: 'err',
        text: err instanceof Error ? err.message : 'Delete failed.',
      });
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-lab-900 p-4 space-y-3.5 shadow-sm">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <BookMarked className="w-4 h-4 text-blue-500" />
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Knowledge Base
          </h2>
        </div>
        <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
          {documents.length} docs · {totalSemanticChunks} chunks
        </span>
      </div>

      {/* One-Click Benchmark Corpus Loader */}
      <button
        type="button"
        onClick={handleLoadCorpus}
        disabled={loadingCorpus}
        className="w-full flex items-center justify-center gap-2 px-3 py-2.5 rounded-xl text-xs font-semibold bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 disabled:opacity-60 text-white shadow-md shadow-blue-600/20 transition-all"
      >
        {loadingCorpus ? (
          <>
            <Loader2 className="w-4 h-4 animate-spin" />
            Indexing 5 Academic Docs...
          </>
        ) : (
          <>
            <BookMarked className="w-4 h-4" />
            Load Academic Benchmark Corpus (5 Docs)
          </>
        )}
      </button>

      {/* Drag-and-Drop Uploader */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          void handleFiles(e.dataTransfer.files);
        }}
        onClick={() => fileInputRef.current?.click()}
        className={`cursor-pointer rounded-xl border-2 border-dashed p-3 text-center transition-colors ${
          dragOver
            ? 'border-blue-500 bg-blue-500/10'
            : 'border-slate-300 dark:border-slate-700 hover:border-blue-400 dark:hover:border-blue-500/70 bg-slate-50/70 dark:bg-lab-950/60'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.md,.txt"
          multiple
          className="hidden"
          onChange={(e) => void handleFiles(e.target.files)}
        />
        {uploading ? (
          <div className="flex items-center justify-center gap-2 text-xs text-blue-500 py-1">
            <Loader2 className="w-4 h-4 animate-spin" />
            Chunking &amp; Embedding...
          </div>
        ) : (
          <div className="flex flex-col items-center gap-1">
            <UploadCloud className="w-5 h-5 text-slate-400" />
            <p className="text-xs font-medium text-slate-700 dark:text-slate-300">
              Drop `.pdf`, `.md`, or `.txt` or click to upload
            </p>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Dual-indexed into Semantic + Fixed collections
            </p>
          </div>
        )}
      </div>

      {statusMsg && (
        <div
          className={`flex items-start gap-2 rounded-lg p-2 text-xs ${
            statusMsg.type === 'ok'
              ? 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-500/20'
              : 'bg-rose-500/10 text-rose-700 dark:text-rose-300 border border-rose-500/20'
          }`}
        >
          {statusMsg.type === 'ok' ? (
            <CheckCircle2 className="w-3.5 h-3.5 mt-0.5 shrink-0" />
          ) : (
            <AlertCircle className="w-3.5 h-3.5 mt-0.5 shrink-0" />
          )}
          <span>{statusMsg.text}</span>
        </div>
      )}

      {/* Document List */}
      <div className="space-y-1.5 max-h-60 overflow-y-auto pr-0.5">
        {documents.length === 0 ? (
          <p className="text-xs text-slate-500 dark:text-slate-400 text-center py-4">
            No documents indexed yet. Click above to load the 5-doc LLM benchmark corpus.
          </p>
        ) : (
          documents.map((doc) => (
            <div
              key={doc.doc_id}
              className="group flex items-start justify-between gap-2 p-2 rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-lab-950/60 hover:border-slate-300 dark:hover:border-slate-700 transition-colors"
            >
              <div className="flex items-start gap-2 min-w-0">
                <FileText className="w-4 h-4 text-blue-500 mt-0.5 shrink-0" />
                <div className="min-w-0">
                  <p className="text-xs font-medium text-slate-800 dark:text-slate-200 truncate" title={doc.filename}>
                    {doc.filename}
                  </p>
                  <div className="flex items-center gap-1.5 mt-0.5 flex-wrap">
                    <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-slate-200/80 dark:bg-slate-800 text-slate-600 dark:text-slate-400 uppercase">
                      {doc.file_type}
                    </span>
                    <span className="text-[10px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                      {doc.semantic_chunk_count} sem / {doc.fixed_chunk_count} fix
                    </span>
                    {doc.corpus_tag === 'benchmark' && (
                      <span className="text-[10px] px-1.5 rounded bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 font-medium">
                        corpus
                      </span>
                    )}
                  </div>
                </div>
              </div>
              <button
                type="button"
                onClick={() => void handleDelete(doc.doc_id)}
                disabled={deletingId === doc.doc_id}
                title="Delete document"
                className="p-1 rounded-md text-slate-400 hover:text-rose-500 hover:bg-rose-500/10 opacity-70 group-hover:opacity-100 transition-all shrink-0"
              >
                {deletingId === doc.doc_id ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Trash2 className="w-3.5 h-3.5" />
                )}
              </button>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
