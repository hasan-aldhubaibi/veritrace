import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, BarChart3, BookOpen } from 'lucide-react';
import { AblationCharts } from '../components/eval/AblationCharts';
import { EvalControls, type EvalProgressState } from '../components/eval/EvalControls';
import { KpiSummaryCards } from '../components/eval/KpiSummaryCards';
import { QuestionAuditTable } from '../components/eval/QuestionAuditTable';
import { fetchEvalDataset, fetchLatestEval, streamAblationRun } from '../services/apiClient';
import type { AblationReport, DatasetInfoResponse, EvalConfigName } from '../types/api';
import type { AccentColorId, SurfaceThemeId } from '../theme/themes';

interface EvaluationLabPageProps {
  surfaceTheme: SurfaceThemeId;
  accentColor: AccentColorId;
}

const ALL_CONFIGS: EvalConfigName[] = [
  'plain_llm',
  'naive_rag',
  'hybrid_rerank_rag',
  'crag_rag',
  'veritrace_full',
  'veritrace_finetuned',
];

export const EvaluationLabPage: React.FC<EvaluationLabPageProps> = ({
  surfaceTheme,
  accentColor,
}) => {
  const [selectedConfigs, setSelectedConfigs] = useState<EvalConfigName[]>([...ALL_CONFIGS]);
  const [maxQuestions, setMaxQuestions] = useState<number>(25);
  const [useCache, setUseCache] = useState<boolean>(true);
  const [dataset, setDataset] = useState<DatasetInfoResponse | null>(null);
  const [report, setReport] = useState<AblationReport | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const [progress, setProgress] = useState<EvalProgressState>({
    running: false,
    completed: 0,
    total: 0,
    currentConfig: '',
    currentQuestionId: '',
    elapsedS: 0,
    etaS: 0,
    lastCacheHit: false,
  });

  useEffect(() => {
    void fetchEvalDataset()
      .then(setDataset)
      .catch(() => {});
    void fetchLatestEval()
      .then((res) => {
        if (res.has_report && res.report) {
          setReport(res.report);
        }
      })
      .catch(() => {});
  }, []);

  const handleToggleConfig = (cfg: EvalConfigName): void => {
    setSelectedConfigs((prev) =>
      prev.includes(cfg) ? prev.filter((c) => c !== cfg) : [...prev, cfg],
    );
  };

  const handleStart = async (): Promise<void> => {
    if (selectedConfigs.length === 0 || progress.running) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setErrorMsg(null);
    setProgress({
      running: true,
      completed: 0,
      total: selectedConfigs.length * maxQuestions,
      currentConfig: 'Starting...',
      currentQuestionId: '',
      elapsedS: 0,
      etaS: 0,
      lastCacheHit: false,
    });

    try {
      await streamAblationRun(
        {
          configs: selectedConfigs,
          max_questions: maxQuestions,
          use_cache: useCache,
        },
        (ev) => {
          if (ev.type === 'eval_start') {
            setProgress((p) => ({
              ...p,
              total: ev.total_tasks ?? p.total,
            }));
          } else if (ev.type === 'question_start') {
            setProgress((p) => ({
              ...p,
              currentConfig: ev.display_name || ev.config_name || p.currentConfig,
              currentQuestionId: ev.question_id || '',
              completed: ev.completed ?? p.completed,
              total: ev.total_tasks ?? p.total,
            }));
          } else if (ev.type === 'question_complete') {
            setProgress((p) => ({
              ...p,
              completed: ev.completed ?? p.completed + 1,
              total: ev.total_tasks ?? p.total,
              elapsedS: ev.elapsed_s ?? p.elapsedS,
              etaS: ev.eta_s ?? 0,
              lastCacheHit: Boolean(ev.from_cache),
            }));
          } else if (ev.type === 'eval_complete' && ev.report) {
            setReport(ev.report);
          } else if (ev.type === 'error') {
            setErrorMsg(ev.message || 'Evaluation stream error.');
          }
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setErrorMsg(err instanceof Error ? err.message : 'Ablation study failed.');
      }
    } finally {
      setProgress((p) => ({ ...p, running: false }));
    }
  };

  const handleStop = (): void => {
    abortRef.current?.abort();
    setProgress((p) => ({ ...p, running: false }));
  };

  return (
    <div className="max-w-[1680px] mx-auto px-4 sm:px-6 py-5 space-y-5">
      <EvalControls
        selectedConfigs={selectedConfigs}
        onToggleConfig={handleToggleConfig}
        maxQuestions={maxQuestions}
        onChangeMaxQuestions={setMaxQuestions}
        useCache={useCache}
        onChangeUseCache={setUseCache}
        progress={progress}
        hasReport={Boolean(report)}
        onStart={() => void handleStart()}
        onStop={handleStop}
      />

      {errorMsg && (
        <div className="rounded-2xl border border-rose-500/35 bg-rose-500/10 p-4 text-xs text-rose-700 dark:text-rose-300 flex items-start gap-2.5">
          <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
          <div>
            <p className="font-semibold">Evaluation Error</p>
            <p className="mt-0.5">{errorMsg}</p>
          </div>
        </div>
      )}

      {report ? (
        <>
          <KpiSummaryCards report={report} />
          <AblationCharts
            report={report}
            surfaceTheme={surfaceTheme}
            accentColor={accentColor}
          />
          <QuestionAuditTable report={report} />
        </>
      ) : (
        <div className="rounded-2xl border border-dashed border-surface-border-strong bg-surface-card/50 p-10 text-center space-y-3">
          <BarChart3 className="w-8 h-8 mx-auto text-accent-text opacity-70" />
          <h2 className="text-sm font-semibold text-slate-800 dark:text-slate-100">
            No Completed Ablation Run Cached Yet
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400 max-w-xl mx-auto">
            Click <strong>Run Ablation Study</strong> above (or run{' '}
            <code className="font-mono px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800">
              python scripts/run_benchmark.py
            </code>
            ) to evaluate all 5 configurations on the curated 25-question benchmark and unlock
            interactive charts plus the 300-DPI report ZIP bundle.
          </p>
          {dataset && (
            <div className="inline-flex flex-wrap items-center justify-center gap-2 pt-2 text-[11px] font-mono">
              <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                <BookOpen className="w-3.5 h-3.5 text-blue-500" />
                {dataset.total} Benchmark Questions Ready
              </span>
              {Object.entries(dataset.category_counts).map(([cat, count]) => (
                <span
                  key={cat}
                  className="px-2 py-1 rounded-lg bg-blue-500/10 text-blue-600 dark:text-blue-400"
                >
                  {cat}: {count}
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
