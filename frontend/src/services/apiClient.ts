/** Typed REST and POST-SSE streaming client for VeriTrace FastAPI backend. */

import type {
  AblationReport,
  ChunkingStrategy,
  DatasetInfoResponse,
  DocumentChunksResponse,
  DocumentMetadata,
  EvalConfigName,
  EvalStreamEvent,
  HealthResponse,
  LoadCorpusResponse,
  PipelineConfig,
  RetrieverCompareResponse,
  TraceEvent,
  UploadResponse,
} from '../types/api';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || '';

async function handleJson<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const errBody = (await resp.json()) as { detail?: string };
      if (errBody.detail) {
        detail = errBody.detail;
      }
    } catch {
      detail = resp.statusText || detail;
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

/** Parse newline-delimited SSE `data: {...}\n\n` frames cleanly over a POST ReadableStream. */
async function readPostSseStream<TEvent>(
  url: string,
  body: unknown,
  onEvent: (event: TEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch(`${API_BASE}${url}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify(body),
    signal,
  });

  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const err = (await resp.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      detail = resp.statusText || detail;
    }
    throw new Error(detail);
  }

  if (!resp.body) {
    throw new Error('Streaming response body is unavailable in this browser.');
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const processBuffer = (flush: boolean): void => {
    const frames = buffer.split('\n\n');
    buffer = flush ? '' : (frames.pop() ?? '');

    for (const frame of frames) {
      const lines = frame.split(/\r?\n/);
      const dataLines: string[] = [];
      for (const line of lines) {
        if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
      if (dataLines.length === 0) continue;
      const jsonText = dataLines.join('\n').trim();
      if (!jsonText) continue;
      const parsed = JSON.parse(jsonText) as TEvent;
      onEvent(parsed);
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      buffer += decoder.decode();
      processBuffer(true);
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    processBuffer(false);
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch(`${API_BASE}/api/health`);
  return handleJson<HealthResponse>(resp);
}

export async function fetchDocuments(): Promise<DocumentMetadata[]> {
  const resp = await fetch(`${API_BASE}/api/documents`);
  return handleJson<DocumentMetadata[]>(resp);
}

export async function uploadDocumentFile(file: File, force = false): Promise<UploadResponse> {
  const form = new FormData();
  form.append('file', file);
  const resp = await fetch(`${API_BASE}/api/documents/upload?force=${force}`, {
    method: 'POST',
    body: form,
  });
  return handleJson<UploadResponse>(resp);
}

export async function loadBenchmarkCorpus(force = false): Promise<LoadCorpusResponse> {
  const resp = await fetch(`${API_BASE}/api/documents/load-benchmark-corpus?force=${force}`, {
    method: 'POST',
  });
  return handleJson<LoadCorpusResponse>(resp);
}

export async function deleteDocument(docId: string): Promise<{ deleted: boolean; doc_id: string }> {
  const resp = await fetch(`${API_BASE}/api/documents/${encodeURIComponent(docId)}`, {
    method: 'DELETE',
  });
  return handleJson<{ deleted: boolean; doc_id: string }>(resp);
}

export async function fetchDocumentChunks(
  docId: string,
  strategy: ChunkingStrategy = 'semantic',
): Promise<DocumentChunksResponse> {
  const resp = await fetch(
    `${API_BASE}/api/documents/${encodeURIComponent(docId)}/chunks?strategy=${strategy}`,
  );
  return handleJson<DocumentChunksResponse>(resp);
}

export async function compareRetrieval(
  query: string,
  strategy: ChunkingStrategy = 'semantic',
  topK = 8,
): Promise<RetrieverCompareResponse> {
  const resp = await fetch(`${API_BASE}/api/explorer/compare-retrieval`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, strategy, top_k: topK }),
  });
  return handleJson<RetrieverCompareResponse>(resp);
}

export async function streamQuery(
  query: string,
  config: PipelineConfig,
  onEvent: (event: TraceEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  return readPostSseStream<TraceEvent>('/api/query/stream', { query, config }, onEvent, signal);
}

export async function fetchEvalDataset(): Promise<DatasetInfoResponse> {
  const resp = await fetch(`${API_BASE}/api/eval/dataset`);
  return handleJson<DatasetInfoResponse>(resp);
}

export async function fetchLatestEval(): Promise<{
  has_report: boolean;
  report: AblationReport | null;
}> {
  const resp = await fetch(`${API_BASE}/api/eval/latest`);
  return handleJson<{ has_report: boolean; report: AblationReport | null }>(resp);
}

export async function streamAblationRun(
  params: {
    configs: EvalConfigName[];
    max_questions: number;
    use_cache: boolean;
  },
  onEvent: (event: EvalStreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  return readPostSseStream<EvalStreamEvent>('/api/eval/run/stream', params, onEvent, signal);
}

export async function downloadReportBundleZip(): Promise<void> {
  const resp = await fetch(`${API_BASE}/api/eval/export-report`, {
    method: 'POST',
  });
  if (!resp.ok) {
    let detail = `Export failed (HTTP ${resp.status})`;
    try {
      const err = (await resp.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  const blob = await resp.blob();
  const url = window.URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = 'veritrace_report_assets.zip';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.URL.revokeObjectURL(url);
}
