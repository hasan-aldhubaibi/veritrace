import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Cpu,
  FlaskConical,
  Gauge,
  Globe2,
  Loader2,
  Play,
  ShieldCheck,
  Sparkles,
  StopCircle,
  TrendingUp,
} from 'lucide-react';
import {
  Bar,
  BarChart,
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
  SUPPORTED: 'bg-emerald-500/15 text-emerald-400',
  PARTIALLY_SUPPORTED: 'bg-amber-500/15 text-amber-400',
  UNSUPPORTED: 'bg-rose-500/15 text-rose-400',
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

  // Live Local DeBERTa-v3 MC Dropout Sandbox
  const [evidence, setEvidence] = useState(DEFAULT_SANDBOX_EVIDENCE);
  const [claim, setClaim] = useState(DEFAULT_SANDBOX_CLAIM);
  const [mcPasses, setMcPasses] = useState(10);
  const [nliResult, setNliResult] = useState<NliPredictResponse | null>(null);
  const [nliLoading, setNliLoading] = useState(false);
  const [nliError, setNliError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const surfaceMeta = getSurfaceThemeMeta(surfaceTheme);
  const accentMeta = getAccentColorMeta(accentColor);
  const primaryHex = surfaceMeta.isDark ? accentMeta.darkHex : accentMeta.lightHex;
  const tooltipStyle: React.CSSProperties = {
    backgroundColor: surfaceMeta.popoverHex,
    borderColor: surfaceMeta.tooltipBorderHex,
    borderRadius: '12px',
    fontSize: '12px',
    color: surfaceMeta.textHex,
    opacity: 1,
    boxShadow: '0 12px 32px rgba(0, 0, 0, 0.45)',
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
    setTrainLog(['Starting VeriTrace v2.5 PyTorch training pipeline (Ampere bf16, 4GB VRAM safe)...']);

    try {
      await streamModelTraining(
        { rebuild_datasets: false, embedder_epochs: 3, nli_epochs: 3, batch_size: 4 },
        (ev) => {
          if (ctrl.signal.aborted) return;
          if (ev.type === 'stage' && ev.message) {
            setTrainLog((prev) => [...prev, `[STAGE] ${ev.message}`]);
          } else if (ev.type === 'epoch' && ev.data) {
            if (ev.model === 'embedder') {
              const d = ev.data as { epoch: number; train_loss: number; val_loss: number; recall_at_1: number; mrr_at_5: number };
              setTrainLog((prev) => [
                ...prev,
                `[BGE-base] Epoch ${d.epoch}: train=${d.train_loss.toFixed(4)} val=${d.val_loss.toFixed(4)} R@1=${(d.recall_at_1 * 100).toFixed(1)}% MRR@5=${(d.mrr_at_5 * 100).toFixed(1)}%`,
              ]);
            } else {
              const d = ev.data as { epoch: number; train_loss: number; val_loss: number; val_accuracy: number; val_macro_f1: number };
              setTrainLog((prev) => [
                ...prev,
                `[DeBERTa-v3] Epoch ${d.epoch}: train=${d.train_loss.toFixed(4)} val=${d.val_loss.toFixed(4)} Acc=${(d.val_accuracy * 100).toFixed(1)}% F1=${(d.val_macro_f1 * 100).toFixed(1)}%`,
              ]);
            }
          } else if (ev.type === 'training_complete') {
            setTrainLog((prev) => [...prev, '[DONE] Models saved, calibrated, hot-reloaded, and 7 charts exported.']);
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
      const res = await predictLocalNli(evidence, claim, mcPasses);
      setNliResult(res);
    } catch (err) {
      setNliError(err instanceof Error ? err.message : 'Local NLI prediction failed');
    } finally {
      setNliLoading(false);
    }
  };

  const emb = status?.embedder_report;
  const nli = status?.nli_report;
  const cal = nli?.calibration;
  const bms = nli?.benchmarks;
  const cm = nli?.confusion_matrix ?? [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const cmLabels = ['Supported', 'Partial', 'Unsupported'];

  const sfBase = emb?.scifact_ood_base ?? emb?.base_metrics;
  const sfFt = emb?.scifact_ood_finetuned ?? emb?.finetuned_metrics;
  const vtBase = emb?.veritrace_corpus_base;
  const vtFt = emb?.veritrace_corpus_finetuned;

  const reliabilityData = useMemo(() => {
    if (!cal) return [];
    return cal.reliability_bins_after.map((after, idx) => {
      const before = cal.reliability_bins_before[idx];
      return {
        bin: `${Math.round(after.bin_center * 100)}%`,
        ideal: Number((after.bin_center * 100).toFixed(1)),
        uncalibrated: before && before.count > 0 ? Number((before.accuracy * 100).toFixed(1)) : null,
        calibrated: after.count > 0 ? Number((after.accuracy * 100).toFixed(1)) : null,
        count: after.count,
      };
    });
  }, [cal]);

  const oodBarData = useMemo(() => {
    if (!bms) return [];
    return [
      {
        benchmark: 'RAGTruth Test',
        auroc: Number((bms.ragtruth_test.binary_hallucination_auroc * 100).toFixed(1)),
        f1: Number((bms.ragtruth_test.binary_hallucination_f1 * 100).toFixed(1)),
        acc: Number((bms.ragtruth_test.accuracy * 100).toFixed(1)),
      },
      {
        benchmark: 'SciFact OOD',
        auroc: Number((bms.scifact_ood.binary_hallucination_auroc * 100).toFixed(1)),
        f1: Number((bms.scifact_ood.binary_hallucination_f1 * 100).toFixed(1)),
        acc: Number((bms.scifact_ood.accuracy * 100).toFixed(1)),
      },
      {
        benchmark: 'HaluEval OOD',
        auroc: Number((bms.halueval_ood.binary_hallucination_auroc * 100).toFixed(1)),
        f1: Number((bms.halueval_ood.binary_hallucination_f1 * 100).toFixed(1)),
        acc: Number((bms.halueval_ood.accuracy * 100).toFixed(1)),
      },
    ];
  }, [bms]);

  return (
    <div className="max-w-[1680px] mx-auto px-4 sm:px-6 py-5 space-y-5">
      {/* Header Banner */}
      <div className="vt-card rounded-2xl p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-base font-bold text-content-primary flex items-center gap-2">
            <FlaskConical className="w-5 h-5 text-accent-text" />
            Research-Grade PyTorch Training &amp; Calibration Studio
          </h1>
          <p className="text-xs text-content-muted mt-0.5">
            Contrastive <span className="font-mono text-content-secondary">BGE-base-en-v1.5</span> (GradCache) +{' '}
            <span className="font-mono text-content-secondary">DeBERTa-v3-base</span> (LoRA bf16) trained on public academic datasets with Temperature Scaling &amp; MC Dropout uncertainty.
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
            Re-Train Models
          </button>
        )}
      </div>

      {/* Live SSE Training Console */}
      {trainLog.length > 0 && (
        <div className="rounded-2xl bg-surface-panel p-3.5 font-mono text-[11px] text-content-secondary max-h-44 overflow-y-auto space-y-0.5">
          {trainLog.map((line, i) => (
            <div key={i}>{line}</div>
          ))}
        </div>
      )}

      {loading && !emb ? (
        <div className="py-16 flex items-center justify-center gap-2 text-xs text-content-muted">
          <Loader2 className="w-4 h-4 animate-spin" /> Loading PyTorch training &amp; calibration artifacts...
        </div>
      ) : (
        <>
          {/* 5 Research KPI Summary Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-4">
            <div className="vt-card rounded-2xl p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-content-muted">
                <span>BGE-base SciFact OOD</span>
                <TrendingUp className="w-4 h-4 text-emerald-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-content-primary">
                {sfFt ? `${(sfFt.mrr_at_5 * 100).toFixed(1)}%` : '—'}
              </div>
              <p className="text-[11px] font-mono text-emerald-400">
                {sfBase && sfFt
                  ? `MRR ${(sfBase.mrr_at_5 * 100).toFixed(1)}% → ${(sfFt.mrr_at_5 * 100).toFixed(1)}%`
                  : 'Run train_models.py'}
              </p>
            </div>

            <div className="vt-card rounded-2xl p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-content-muted">
                <span>BGE-base Corpus MRR</span>
                <Sparkles className="w-4 h-4 text-accent-text" />
              </div>
              <div className="text-2xl font-bold font-mono text-content-primary">
                {vtFt ? `${(vtFt.mrr_at_5 * 100).toFixed(1)}%` : '—'}
              </div>
              <p className="text-[11px] font-mono text-accent-text">
                {vtBase && vtFt
                  ? `Base ${(vtBase.mrr_at_5 * 100).toFixed(1)}% · R@5 ${(vtFt.recall_at_5 * 100).toFixed(1)}%`
                  : '20-Q benchmark pool'}
              </p>
            </div>

            <div className="vt-card rounded-2xl p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-content-muted">
                <span>DeBERTa RAGTruth Test</span>
                <ShieldCheck className="w-4 h-4 text-teal-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-content-primary">
                {bms ? `${(bms.ragtruth_test.binary_hallucination_auroc * 100).toFixed(1)}%` : nli ? `${(nli.best_macro_f1 * 100).toFixed(1)}%` : '—'}
              </div>
              <p className="text-[11px] font-mono text-teal-400">
                {bms
                  ? `AUROC · Macro-F1 ${(bms.ragtruth_test.macro_f1 * 100).toFixed(1)}%`
                  : 'Not evaluated yet'}
              </p>
            </div>

            <div className="vt-card rounded-2xl p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-content-muted">
                <span>Zero-Shot OOD Transfer</span>
                <Globe2 className="w-4 h-4 text-sky-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-content-primary">
                {bms ? `${(bms.halueval_ood.binary_hallucination_auroc * 100).toFixed(1)}%` : '—'}
              </div>
              <p className="text-[11px] font-mono text-sky-400">
                {bms
                  ? `HaluEval AUROC · SciFact ${(bms.scifact_ood.binary_hallucination_auroc * 100).toFixed(1)}%`
                  : 'External transfer sets'}
              </p>
            </div>

            <div className="vt-card rounded-2xl p-4 space-y-1.5">
              <div className="flex items-center justify-between text-xs text-content-muted">
                <span>Calibration ECE (T*)</span>
                <Gauge className="w-4 h-4 text-amber-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-content-primary">
                {cal ? `${cal.ece_after.toFixed(3)}` : '—'}
              </div>
              <p className="text-[11px] font-mono text-amber-400">
                {cal
                  ? `T*=${cal.temperature.toFixed(2)} · from ${cal.ece_before.toFixed(3)}`
                  : 'Temperature scaling pending'}
              </p>
            </div>
          </div>

          {/* Loss Curves Row */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
            <div className="vt-card rounded-2xl p-4 space-y-2">
              <h3 className="text-sm font-semibold text-content-primary">
                Model #1: BGE-base (109M) GradCache Contrastive Loss
              </h3>
              <p className="text-[11px] text-content-muted">
                {emb?.loss_function ?? 'MultipleNegativesRankingLoss'} · {emb?.train_samples ?? 0} train / {emb?.val_samples ?? 0} val triplets · {emb?.precision ?? 'bf16'}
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
                    <Line type="monotone" dataKey="val_loss" name="Val Loss (Hard Negs)" stroke="#34D399" strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 3.5 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="vt-card rounded-2xl p-4 space-y-2">
              <h3 className="text-sm font-semibold text-content-primary">
                Model #2: DeBERTa-v3-base (184M LoRA) Loss &amp; Val Macro-F1
              </h3>
              <p className="text-[11px] text-content-muted">
                {nli?.training_method ?? 'PEFT LoRA bf16'} · {nli?.train_samples ?? 0} train / {nli?.val_samples ?? 0} val examples · {nli?.precision ?? 'bf16'}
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
                    <Line yAxisId="left" type="monotone" dataKey="val_loss" name="Val Loss" stroke="#FB7185" strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 3 }} />
                    <Line yAxisId="right" type="monotone" dataKey="f1_pct" name="Val Macro-F1 (%)" stroke="#34D399" strokeWidth={2.2} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Calibration Reliability Diagram + OOD Benchmarks Bar Chart */}
          {(reliabilityData.length > 0 || oodBarData.length > 0) && (
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
              <div className="vt-card rounded-2xl p-4 space-y-2">
                <h3 className="text-sm font-semibold text-content-primary flex items-center gap-2">
                  <Activity className="w-4 h-4 text-amber-400" />
                  Reliability Diagram (Before vs. After Temperature Scaling T*)
                </h3>
                <p className="text-[11px] text-content-muted">
                  T*={cal?.temperature.toFixed(3)} · ECE {cal?.ece_before.toFixed(4)} → {cal?.ece_after.toFixed(4)} · Brier {cal?.brier_before.toFixed(4)} → {cal?.brier_after.toFixed(4)}
                </p>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={reliabilityData}>
                      <CartesianGrid strokeDasharray="3 3" stroke={surfaceMeta.gridHex} />
                      <XAxis dataKey="bin" tick={{ fill: surfaceMeta.mutedHex, fontSize: 11 }} />
                      <YAxis domain={[0, 100]} unit="%" tick={{ fill: surfaceMeta.mutedHex, fontSize: 11 }} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                      <Line type="monotone" dataKey="ideal" name="Perfect Calibration" stroke={surfaceMeta.mutedHex} strokeDasharray="3 4" dot={false} strokeWidth={1.5} />
                      <Line type="monotone" dataKey="uncalibrated" name="Before (T=1.0)" stroke="#FB7185" strokeWidth={2.2} connectNulls dot={{ r: 3 }} />
                      <Line type="monotone" dataKey="calibrated" name={`After (T*=${cal?.temperature.toFixed(2)})`} stroke="#34D399" strokeWidth={2.6} connectNulls dot={{ r: 3.5 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="vt-card rounded-2xl p-4 space-y-2">
                <h3 className="text-sm font-semibold text-content-primary flex items-center gap-2">
                  <Globe2 className="w-4 h-4 text-sky-400" />
                  External &amp; Zero-Shot OOD Hallucination Benchmarks
                </h3>
                <p className="text-[11px] text-content-muted">
                  Held-out RAGTruth Test vs. Zero-Shot SciFact &amp; HaluEval QA (n={bms?.halueval_ood.n_samples ?? 0} balanced)
                </p>
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={oodBarData}>
                      <CartesianGrid strokeDasharray="3 3" stroke={surfaceMeta.gridHex} />
                      <XAxis dataKey="benchmark" tick={{ fill: surfaceMeta.mutedHex, fontSize: 11 }} />
                      <YAxis domain={[0, 100]} unit="%" tick={{ fill: surfaceMeta.mutedHex, fontSize: 11 }} />
                      <Tooltip contentStyle={tooltipStyle} />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                      <Bar dataKey="auroc" name="Hallucination AUROC (%)" fill={primaryHex} radius={[6, 6, 0, 0]} />
                      <Bar dataKey="f1" name="Hallucination F1 (%)" fill="#34D399" radius={[6, 6, 0, 0]} />
                      <Bar dataKey="acc" name="Accuracy (%)" fill="#FBBF24" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* 3x3 Confusion Matrix + Interactive MC Dropout DeBERTa-v3 Sandbox */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
            <div className="xl:col-span-5 vt-card rounded-2xl p-5 space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-content-primary">
                  3×3 RAGTruth Test Confusion Matrix
                </h3>
                <p className="text-[11px] text-content-muted">
                  Rows = True Label · Columns = Predicted Label (Acc {nli ? (nli.best_accuracy * 100).toFixed(1) : '0.0'}% · Macro-F1 {nli ? (nli.best_macro_f1 * 100).toFixed(1) : '0.0'}%)
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-center border-separate border-spacing-1.5 text-xs">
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
                                className="p-3 rounded-xl font-mono"
                                style={{
                                  backgroundColor: isDiag
                                    ? `rgba(52, 211, 153, ${Math.max(0.14, ratio * 0.65)})`
                                    : `rgba(251, 113, 133, ${val > 0 ? Math.max(0.1, ratio * 0.48) : 0.04})`,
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

            {/* Interactive MC Dropout Local DeBERTa-v3 Sandbox */}
            <div className="xl:col-span-7 vt-card rounded-2xl p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-content-primary flex items-center gap-2">
                    <Cpu className="w-4 h-4 text-accent-text" />
                    Interactive MC Dropout Sandbox (DeBERTa-v3 · Calibrated T*)
                  </h3>
                  <p className="text-[11px] text-content-muted">
                    Runs T stochastic dropout passes locally on CUDA to measure epistemic uncertainty σ and decide whether Selective Escalation accepts locally or escalates to Gemini.
                  </p>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      setClaim('Okapi BM25 uses default hyperparameters k1 = 1.5 and b = 0.75.');
                      setNliResult(null);
                    }}
                    className="px-2.5 py-1 rounded-lg bg-emerald-500/10 text-[10px] font-semibold text-emerald-400 hover:bg-emerald-500/20"
                  >
                    True Claim
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setClaim('Okapi BM25 uses default hyperparameters k1 = 9.5 and RRF smoothing k = 10, mandated as an ISO standard.');
                      setNliResult(null);
                    }}
                    className="px-2.5 py-1 rounded-lg bg-rose-500/10 text-[10px] font-semibold text-rose-400 hover:bg-rose-500/20"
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
                    className="w-full rounded-xl bg-surface-input p-2.5 text-xs text-content-primary focus:outline-none focus:ring-2 focus:ring-accent/40 resize-none"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-[11px] font-medium text-content-muted">Atomic Claim to Verify</label>
                  <textarea
                    rows={4}
                    value={claim}
                    onChange={(e) => setClaim(e.target.value)}
                    className="w-full rounded-xl bg-surface-input p-2.5 text-xs text-content-primary focus:outline-none focus:ring-2 focus:ring-accent/40 resize-none"
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    disabled={nliLoading || !status?.local_nli_ready}
                    onClick={() => void handlePredictNli()}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-accent hover:bg-accent-hover disabled:opacity-45 text-accent-fg"
                  >
                    {nliLoading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                    Run MC Dropout
                  </button>
                  <label className="text-[11px] text-content-muted flex items-center gap-1.5 font-mono">
                    T={mcPasses}
                    <input
                      type="range"
                      min={1}
                      max={20}
                      value={mcPasses}
                      onChange={(e) => setMcPasses(Number(e.target.value))}
                      className="w-20 accent-current"
                    />
                  </label>
                </div>

                {nliError && <span className="text-xs text-rose-400">{nliError}</span>}
                {nliResult && (
                  <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
                    <span className={`px-2.5 py-1 rounded-lg font-bold ${VERDICT_COLORS[nliResult.verdict]}`}>
                      {nliResult.verdict} ({(nliResult.confidence * 100).toFixed(1)}%)
                    </span>
                    {nliResult.epistemic_uncertainty !== undefined && (
                      <span className="px-2 py-1 rounded-lg bg-surface-panel text-content-primary text-[11px]">
                        σ = {nliResult.epistemic_uncertainty.toFixed(4)}
                      </span>
                    )}
                    {nliResult.should_escalate !== undefined && (
                      <span
                        className={`px-2 py-1 rounded-lg text-[11px] font-semibold ${
                          nliResult.should_escalate
                            ? 'bg-amber-500/15 text-amber-400'
                            : 'bg-teal-500/15 text-teal-400'
                        }`}
                      >
                        {nliResult.should_escalate ? 'Escalate → Gemini' : 'Accepted Locally (0 API)'}
                      </span>
                    )}
                    <span className="px-2 py-1 rounded-lg bg-surface-panel text-content-muted text-[11px]">
                      {nliResult.latency_ms.toFixed(1)}ms · T*={nliResult.calibration_temperature?.toFixed(2) ?? '1.00'}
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
