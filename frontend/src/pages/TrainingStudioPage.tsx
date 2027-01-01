import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Cpu,
  FlaskConical,
  Loader2,
  Play,
  ShieldCheck,
  Sparkles,
  StopCircle,
  TrendingUp,
} from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  fetchTrainingStatus,
  isAbortError,
  predictLocalNli,
  streamModelTraining,
} from '../services/apiClient';
import {
  getAccentColorMeta,
  getSurfaceThemeMeta,
  type AccentColorId,
  type SurfaceThemeId,
} from '../theme/themes';
import type {
  ClaimVerdict,
  NliPredictResponse,
  TrainingStatusResponse,
} from '../types/api';

interface TrainingStudioPageProps {
  surfaceTheme: SurfaceThemeId;
  accentColor: AccentColorId;
  onModelsUpdated?: () => Promise<void>;
}

const DEFAULT_SANDBOX_EVIDENCE =
  'The default Okapi BM25 hyperparameters are k1 = 1.5 and b = 0.75. Reciprocal Rank Fusion avoids score calibration by fusing only document ranks with smoothing constant k = 60.';
const DEFAULT_SANDBOX_CLAIM =
  'Okapi BM25 uses default hyperparameters k1 = 1.5 and b = 0.75.';

const VERDICT_COLORS: Record<ClaimVerdict, string> = {
  SUPPORTED: 'bg-emerald-500/15 border-emerald-500/35 text-emerald-400',
  PARTIALLY_SUPPORTED: 'bg-amber-500/15 border-amber-500/35 text-amber-400',
  UNSUPPORTED: 'bg-rose-500/15 border-rose-500/35 text-rose-400',
};

export const TrainingStudioPage: React.FC<TrainingStudioPageProps> = ({
  surfaceTheme,
  accentColor,
  onModelsUpdated,
}) => {
  const [status, setStatus] = useState<TrainingStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [training, setTraining] = useState(false);
  const [trainLog, setTrainLog] = useState<string[]>([]);

  // Live Local NLI Sandbox
  const [evidence, setEvidence] = useState(DEFAULT_SANDBOX_EVIDENCE);
  const [claim, setClaim] = useState(DEFAULT_SANDBOX_CLAIM);
  const [nliResult, setNliResult] = useState<NliPredictResponse | null>(null);
  const [nliLoading, setNliLoading] = useState(false);
  const [nliError, setNliError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const surfaceMeta = getSurfaceThemeMeta(surfaceTheme);
  const accentMeta = getAccentColorMeta(accentColor);
  const primaryHex = surfaceMeta.isDark ? accentMeta.darkHex : accentMeta.lightHex;
  const tooltipStyle: React.CSSProperties = {
    backgroundColor: surfaceMeta.panelHex,
    borderColor: surfaceMeta.tooltipBorderHex,
    borderRadius: '10px',
    fontSize: '12px',
    color: surfaceMeta.textHex,
  };

  const loadStatus = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchTrainingStatus();
      setStatus(res);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  const handleStopTraining = (e: React.MouseEvent<HTMLButtonElement>): void => {
    e.preventDefault();
    e.stopPropagation();
    abortRef.current?.abort();
    abortRef.current = null;
    setTraining(false);
    setTrainLog((prev) => [...prev, 'Cancelled by user.']);
  };

  const handleStartTraining = async (): Promise<void> => {
    if (training) return;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setTraining(true);
    setTrainLog(['Starting PyTorch training pipeline (fp16 AMP, 4GB VRAM safe)...']);

    try {
      await streamModelTraining(
        { rebuild_datasets: true, embedder_epochs: 5, nli_epochs: 8, batch_size: 4 },
        (ev) => {
          if (ctrl.signal.aborted) return;
          if (ev.type === 'stage' && ev.message) {
            setTrainLog((prev) => [...prev, `[STAGE] ${ev.message}`]);
          } else if (ev.type === 'epoch' && ev.data) {
            if (ev.model === 'embedder') {
              const d = ev.data as { epoch: number; train_loss: number; val_loss: number; recall_at_1: number; mrr_at_5: number };
              setTrainLog((prev) => [
                ...prev,
                `[BGE-small] Epoch ${d.epoch}: train=${d.train_loss.toFixed(4)} val=${d.val_loss.toFixed(4)} R@1=${(d.recall_at_1 * 100).toFixed(1)}% MRR@5=${(d.mrr_at_5 * 100).toFixed(1)}%`,
              ]);
            } else {
              const d = ev.data as { epoch: number; train_loss: number; val_loss: number; val_accuracy: number; val_macro_f1: number };
              setTrainLog((prev) => [
                ...prev,
                `[Local NLI] Epoch ${d.epoch}: train=${d.train_loss.toFixed(4)} val=${d.val_loss.toFixed(4)} Acc=${(d.val_accuracy * 100).toFixed(1)}% F1=${(d.val_macro_f1 * 100).toFixed(1)}%`,
              ]);
            }
          } else if (ev.type === 'training_complete') {
            setTrainLog((prev) => [...prev, '[DONE] Models saved, hot-reloaded, and charts regenerated.']);
            void loadStatus();
            void onModelsUpdated?.();
          } else if (ev.type === 'cancelled') {
            setTrainLog((prev) => [...prev, '[CANCELLED] Training stopped cleanly.']);
          } else if (ev.type === 'error') {
            setTrainLog((prev) => [...prev, `[ERROR] ${ev.message}`]);
          }
        },
        ctrl.signal,
      );
    } catch (err) {
      if (!isAbortError(err, ctrl.signal)) {
        setTrainLog((prev) => [...prev, `[ERROR] ${err instanceof Error ? err.message : 'Training failed'}`]);
      }
    } finally {
      setTraining(false);
      abortRef.current = null;
    }
  };

  const handlePredictNli = async (): Promise<void> => {
    if (!evidence.trim() || !claim.trim()) return;
    setNliLoading(true);
    setNliError(null);
    try {
      const res = await predictLocalNli(evidence, claim);
      setNliResult(res);
    } catch (err) {
      setNliError(err instanceof Error ? err.message : 'Local NLI prediction failed');
    } finally {
      setNliLoading(false);
    }
  };

  const emb = status?.embedder_report;
  const nli = status?.nli_report;
  const manifest = status?.dataset_manifest;
  const cm = nli?.confusion_matrix ?? [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const cmLabels = ['Supported', 'Partial', 'Unsupported'];

  return (
    <div className="max-w-[1680px] mx-auto px-4 sm:px-6 py-5 space-y-5">
      {/* Header Banner */}
      <div className="rounded-2xl border border-surface-border bg-surface-card p-5 flex flex-wrap items-center justify-between gap-4 shadow-sm">
        <div>
          <h1 className="text-base font-bold text-content-primary flex items-center gap-2">
            <FlaskConical className="w-5 h-5 text-accent-text" />
            PyTorch Training &amp; Fine-Tuning Studio
          </h1>
          <p className="text-xs text-content-muted mt-0.5">
            Genuine local fp16 fine-tuning with zero data leakage against all 25 benchmark test
            questions.
            {manifest && (
              <span className="ml-2 font-mono text-emerald-400">
                ✓ {manifest.retrieval_triplets.total} triplets · {manifest.nli_claims.total} NLI pairs · max eval sim {manifest.retrieval_triplets.max_eval_similarity.toFixed(2)}
              </span>
            )}
          </p>
        </div>

        {training ? (
          <button
            key="stop-train-btn"
            type="button"
            onClick={handleStopTraining}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-rose-500/90 hover:bg-rose-500 text-white"
          >
            <StopCircle className="w-4 h-4" />
            Cancel Training
          </button>
        ) : (
          <button
            key="start-train-btn"
            type="button"
            onClick={() => void handleStartTraining()}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-accent hover:bg-accent-hover text-accent-fg shadow-md shadow-black/20"
          >
            <Play className="w-3.5 h-3.5" />
            Re-Train Models on Current Corpus
          </button>
        )}
      </div>

      {/* Live SSE Training Console */}
      {trainLog.length > 0 && (
        <div className="rounded-2xl border border-surface-border bg-surface-panel p-3.5 font-mono text-[11px] text-content-secondary max-h-44 overflow-y-auto space-y-0.5">
          {trainLog.map((line, i) => (
            <div key={i}>{line}</div>
          ))}
        </div>
      )}

      {loading && !emb ? (
        <div className="py-16 flex items-center justify-center gap-2 text-xs text-content-muted">
          <Loader2 className="w-4 h-4 animate-spin" /> Loading PyTorch training artifacts...
        </div>
      ) : (
        <>
          {/* KPI Summary Row */}
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
            <div className="rounded-2xl border border-surface-border bg-surface-card p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-content-muted">
                <span>BGE-small Recall@1 Lift</span>
                <TrendingUp className="w-4 h-4 text-emerald-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-content-primary">
                {emb ? `${(emb.finetuned_metrics.recall_at_1 * 100).toFixed(1)}%` : '—'}
              </div>
              <p className="text-[11px] font-mono text-emerald-400">
                {emb
                  ? `${(emb.base_metrics.recall_at_1 * 100).toFixed(1)}% base → +${(emb.lift.recall_at_1 * 100).toFixed(1)} pp`
                  : 'Not trained'}
              </p>
            </div>

            <div className="rounded-2xl border border-surface-border bg-surface-card p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-content-muted">
                <span>BGE-small MRR@5 Lift</span>
                <Sparkles className="w-4 h-4 text-accent-text" />
              </div>
              <div className="text-2xl font-bold font-mono text-content-primary">
                {emb ? `${(emb.finetuned_metrics.mrr_at_5 * 100).toFixed(1)}%` : '—'}
              </div>
              <p className="text-[11px] font-mono text-accent-text">
                {emb
                  ? `${(emb.base_metrics.mrr_at_5 * 100).toFixed(1)}% base → +${(emb.lift.mrr_at_5 * 100).toFixed(1)} pp`
                  : 'Not trained'}
              </p>
            </div>

            <div className="rounded-2xl border border-surface-border bg-surface-card p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-content-muted">
                <span>Local NLI Val Accuracy</span>
                <ShieldCheck className="w-4 h-4 text-teal-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-content-primary">
                {nli ? `${(nli.best_accuracy * 100).toFixed(1)}%` : '—'}
              </div>
              <p className="text-[11px] font-mono text-content-muted">
                {nli ? `Best Epoch ${nli.best_epoch}/${nli.epochs_completed} · ${nli.training_time_s}s` : 'Not trained'}
              </p>
            </div>

            <div className="rounded-2xl border border-surface-border bg-surface-card p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-content-muted">
                <span>Local NLI Macro-F1</span>
                <Cpu className="w-4 h-4 text-violet-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-content-primary">
                {nli ? `${(nli.best_macro_f1 * 100).toFixed(1)}%` : '—'}
              </div>
              <p className="text-[11px] font-mono text-content-muted">
                {nli ? `3-class · ${nli.device.toUpperCase()} fp16 AMP` : 'Not trained'}
              </p>
            </div>
          </div>

          {/* Loss Curves Row */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
            <div className="rounded-2xl border border-surface-border bg-surface-card p-4 space-y-2">
              <h3 className="text-sm font-semibold text-content-primary">
                Model #1: BGE-small Contrastive Retrieval Loss
              </h3>
              <p className="text-[11px] text-content-muted">
                MultipleNegativesRankingLoss with hard negatives on {emb?.train_samples ?? 0} train / {emb?.val_samples ?? 0} val triplets
              </p>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={emb?.epochs ?? []}>
                    <CartesianGrid strokeDasharray="3 3" stroke={surfaceMeta.gridHex} />
                    <XAxis dataKey="epoch" tick={{ fill: surfaceMeta.mutedHex, fontSize: 11 }} />
                    <YAxis tick={{ fill: surfaceMeta.mutedHex, fontSize: 11 }} />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke={primaryHex} strokeWidth={2.5} dot={{ r: 3.5 }} />
                    <Line type="monotone" dataKey="val_loss" name="Val Loss (Full Pool)" stroke="#10B981" strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 3.5 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl border border-surface-border bg-surface-card p-4 space-y-2">
              <h3 className="text-sm font-semibold text-content-primary">
                Model #2: MiniLM-L6 Local NLI Training &amp; Validation
              </h3>
              <p className="text-[11px] text-content-muted">
                Weighted 3-class CrossEntropyLoss + Val Macro-F1 across {nli?.epochs_completed ?? 0} epochs
              </p>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={(nli?.epochs ?? []).map((e) => ({ ...e, f1_pct: Number((e.val_macro_f1 * 100).toFixed(1)) }))}>
                    <CartesianGrid strokeDasharray="3 3" stroke={surfaceMeta.gridHex} />
                    <XAxis dataKey="epoch" tick={{ fill: surfaceMeta.mutedHex, fontSize: 11 }} />
                    <YAxis yAxisId="left" tick={{ fill: surfaceMeta.mutedHex, fontSize: 11 }} />
                    <YAxis yAxisId="right" orientation="right" domain={[0, 100]} unit="%" tick={{ fill: surfaceMeta.mutedHex, fontSize: 11 }} />
                    <Tooltip contentStyle={tooltipStyle} />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    <Line yAxisId="left" type="monotone" dataKey="train_loss" name="Train Loss" stroke={primaryHex} strokeWidth={2.5} dot={{ r: 3 }} />
                    <Line yAxisId="left" type="monotone" dataKey="val_loss" name="Val Loss" stroke="#F43F5E" strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 3 }} />
                    <Line yAxisId="right" type="monotone" dataKey="f1_pct" name="Val Macro-F1 (%)" stroke="#10B981" strokeWidth={2.2} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* 3x3 Confusion Matrix + Interactive <50ms Local NLI Sandbox */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
            <div className="xl:col-span-5 rounded-2xl border border-surface-border bg-surface-card p-5 space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-content-primary">
                  3×3 NLI Validation Confusion Matrix
                </h3>
                <p className="text-[11px] text-content-muted">
                  Rows = Ground-Truth Label · Columns = Predicted Label (Held-out val split, n={nli?.val_samples ?? 0})
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-center border-collapse text-xs">
                  <thead>
                    <tr className="text-[11px] text-content-muted">
                      <th className="p-2" />
                      {cmLabels.map((lbl) => (
                        <th key={lbl} className="p-2 font-semibold">{lbl}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {cm.map((row, ri) => {
                      const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                      return (
                        <tr key={ri}>
                          <td className="p-2 text-right font-semibold text-[11px] text-content-secondary">
                            {cmLabels[ri]}
                          </td>
                          {row.map((val, ci) => {
                            const ratio = val / rowSum;
                            const isDiag = ri === ci;
                            return (
                              <td
                                key={ci}
                                className="p-3 border border-surface-border rounded-lg font-mono"
                                style={{
                                  backgroundColor: isDiag
                                    ? `rgba(16, 185, 129, ${Math.max(0.12, ratio * 0.65)})`
                                    : `rgba(244, 63, 94, ${val > 0 ? Math.max(0.08, ratio * 0.45) : 0.02})`,
                                }}
                              >
                                <div className="text-base font-bold text-content-primary">{val}</div>
                                <div className="text-[10px] text-content-muted">
                                  {Math.round(ratio * 100)}%
                                </div>
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Interactive Local NLI Sandbox */}
            <div className="xl:col-span-7 rounded-2xl border border-surface-border bg-surface-card p-5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-content-primary flex items-center gap-2">
                    <Cpu className="w-4 h-4 text-accent-text" />
                    Interactive Local NLI Sandbox (&lt;50ms · Zero API Calls)
                  </h3>
                  <p className="text-[11px] text-content-muted">
                    Test your locally fine-tuned MiniLM-L6 hallucination classifier on any (Evidence, Claim) pair.
                  </p>
                </div>
                <div className="flex gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      setClaim('Okapi BM25 uses default hyperparameters k1 = 1.5 and b = 0.75.');
                      setNliResult(null);
                    }}
                    className="px-2 py-1 rounded-lg border border-surface-border text-[10px] text-emerald-400 hover:bg-surface-panel"
                  >
                    True Claim
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setClaim('Okapi BM25 uses default hyperparameters k1 = 9.5 and RRF smoothing k = 10, mandated as an ISO standard.');
                      setNliResult(null);
                    }}
                    className="px-2 py-1 rounded-lg border border-surface-border text-[10px] text-rose-400 hover:bg-surface-panel"
                  >
                    Hallucinated Claim
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div className="space-y-1">
                  <label className="text-[11px] font-medium text-content-muted">Evidence Passage</label>
                  <textarea
                    rows={4}
                    value={evidence}
                    onChange={(e) => setEvidence(e.target.value)}
                    className="w-full rounded-xl border border-surface-border bg-surface-input p-2.5 text-xs text-content-primary focus:outline-none focus:ring-2 focus:ring-accent/40 resize-none"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-[11px] font-medium text-content-muted">Atomic Claim to Verify</label>
                  <textarea
                    rows={4}
                    value={claim}
                    onChange={(e) => setClaim(e.target.value)}
                    className="w-full rounded-xl border border-surface-border bg-surface-input p-2.5 text-xs text-content-primary focus:outline-none focus:ring-2 focus:ring-accent/40 resize-none"
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3">
                <button
                  type="button"
                  disabled={nliLoading || !status?.local_nli_ready}
                  onClick={() => void handlePredictNli()}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-accent hover:bg-accent-hover disabled:opacity-45 text-accent-fg"
                >
                  {nliLoading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                  Classify Locally
                </button>
                {nliError && <span className="text-xs text-rose-400">{nliError}</span>}
                {nliResult && (
                  <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
                    <span className={`px-2.5 py-1 rounded-lg border font-bold ${VERDICT_COLORS[nliResult.verdict]}`}>
                      {nliResult.verdict} ({(nliResult.confidence * 100).toFixed(1)}%)
                    </span>
                    <span className="px-2 py-1 rounded-lg bg-surface-panel border border-surface-border text-content-muted text-[11px]">
                      {nliResult.latency_ms.toFixed(1)}ms · {nliResult.device.toUpperCase()}
                    </span>
                  </div>
                )}
              </div>

              {nliResult && (
                <div className="grid grid-cols-3 gap-2 pt-1 font-mono text-[11px]">
                  {(['SUPPORTED', 'PARTIALLY_SUPPORTED', 'UNSUPPORTED'] as ClaimVerdict[]).map((k) => {
                    const p = nliResult.probabilities[k] ?? 0;
                    return (
                      <div key={k} className="space-y-1">
                        <div className="flex justify-between text-content-muted">
                          <span>{k === 'PARTIALLY_SUPPORTED' ? 'PARTIAL' : k}</span>
                          <span className="text-content-primary">{(p * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-1.5 rounded-full bg-surface-panel overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              k === 'SUPPORTED' ? 'bg-emerald-500' : k === 'PARTIALLY_SUPPORTED' ? 'bg-amber-500' : 'bg-rose-500'
                            }`}
                            style={{ width: `${Math.max(2, p * 100)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
};
