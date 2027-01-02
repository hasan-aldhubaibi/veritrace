import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import {
  getAccentColorMeta,
  getSurfaceThemeMeta,
  type AccentColorId,
  type SurfaceThemeId,
} from '../../theme/themes';
import type { AblationReport } from '../../types/api';

interface AblationChartsProps {
  report: AblationReport;
  surfaceTheme: SurfaceThemeId;
  accentColor: AccentColorId;
}

const pct = (v: number | null | undefined): number =>
  v === null || v === undefined ? 0 : Number((v * 100).toFixed(1));

export const AblationCharts: React.FC<AblationChartsProps> = ({
  report,
  surfaceTheme,
  accentColor,
}) => {
  const surfaceMeta = getSurfaceThemeMeta(surfaceTheme);
  const accentMeta = getAccentColorMeta(accentColor);
  const primaryBarHex = surfaceMeta.isDark ? accentMeta.darkHex : accentMeta.lightHex;
  const secondaryBarHex = surfaceMeta.isDark
    ? accentMeta.secondaryDarkHex
    : accentMeta.secondaryLightHex;

  const gridStroke = surfaceMeta.gridHex;
  const tickColor = surfaceMeta.mutedHex;
  const tooltipStyle: React.CSSProperties = {
    backgroundColor: surfaceMeta.popoverHex,
    borderColor: surfaceMeta.tooltipBorderHex,
    borderRadius: '12px',
    fontSize: '12px',
    color: surfaceMeta.textHex,
    opacity: 1,
    boxShadow: '0 12px 32px rgba(0,0,0,0.45)',
  };

  const mainData = report.summaries.map((s) => ({
    name: s.display_name,
    accuracy: pct(s.answer_accuracy),
    faithfulness: pct(s.faithfulness_score),
    abstention: pct(s.abstention_accuracy),
    hallucination: pct(s.hallucination_rate),
    semSim: pct(s.semantic_similarity),
  }));

  const retrievalData = report.summaries
    .filter((s) => s.config_name !== 'plain_llm')
    .map((s) => ({
      name: s.display_name,
      recall5: pct(s.recall_at_5),
      precision5: pct(s.precision_at_5),
      mrr: pct(s.mrr),
      ndcg5: pct(s.ndcg_at_5),
    }));

  const scatterData = report.summaries.map((s) => ({
    name: s.display_name,
    latency: Number(s.mean_latency_s.toFixed(2)),
    accuracy: pct(s.answer_accuracy),
    tokens: Math.round(s.mean_tokens_per_query),
    faithfulness: pct(s.faithfulness_score),
  }));

  const hallColors = ['#E11D48', '#F97316', '#F59E0B', secondaryBarHex, '#14B8A6', '#10B981'];
  const scatterColors = ['#71717A', '#F59E0B', primaryBarHex, secondaryBarHex, '#14B8A6', '#10B981'];

  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
      {/* Chart 1: Accuracy, Faithfulness & Abstention */}
      <div className="rounded-2xl border border-surface-border bg-surface-card p-4 shadow-sm space-y-2">
        <div>
          <h3 className="text-sm font-semibold text-content-primary">
            1. Answer Accuracy, Faithfulness &amp; Unanswerable Abstention (%)
          </h3>
          <p className="text-[11px] text-content-muted">
            Step-by-step lift across all {report.summaries.length} ablated configurations
          </p>
        </div>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={mainData} margin={{ top: 10, right: 12, left: -12, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
              <XAxis dataKey="name" tick={{ fill: tickColor, fontSize: 11 }} />
              <YAxis domain={[0, 100]} tick={{ fill: tickColor, fontSize: 11 }} unit="%" />
              <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => `${v}%`} />
              <Legend wrapperStyle={{ fontSize: '11px', color: tickColor }} />
              <Bar
                dataKey="accuracy"
                name="Answer Accuracy"
                fill={primaryBarHex}
                radius={[4, 4, 0, 0]}
              />
              <Bar dataKey="faithfulness" name="Faithfulness" fill="#0D9488" radius={[4, 4, 0, 0]} />
              <Bar
                dataKey="abstention"
                name="Abstention Acc."
                fill="#D97706"
                radius={[4, 4, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Chart 2: Hallucination Rate Drop */}
      <div className="rounded-2xl border border-surface-border bg-surface-card p-4 shadow-sm space-y-2">
        <div>
          <h3 className="text-sm font-semibold text-content-primary">
            2. Hallucination Rate Reduction (%) — Lower is Better
          </h3>
          <p className="text-[11px] text-content-muted">
            Percentage of unsupported or fabricated claims across the benchmark
          </p>
        </div>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={mainData} margin={{ top: 10, right: 12, left: -12, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
              <XAxis dataKey="name" tick={{ fill: tickColor, fontSize: 11 }} />
              <YAxis domain={[0, 100]} tick={{ fill: tickColor, fontSize: 11 }} unit="%" />
              <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => `${v}%`} />
              <Bar dataKey="hallucination" name="Hallucination Rate" radius={[6, 6, 0, 0]}>
                {mainData.map((entry, idx) => (
                  <Cell key={entry.name} fill={hallColors[idx % hallColors.length]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Chart 3: Retrieval Metrics */}
      <div className="rounded-2xl border border-surface-border bg-surface-card p-4 shadow-sm space-y-2">
        <div>
          <h3 className="text-sm font-semibold text-content-primary">
            3. Retrieval Quality Ablation (Recall@5, Precision@5, MRR, NDCG@5)
          </h3>
          <p className="text-[11px] text-content-muted">
            Fixed-Dense vs Semantic Hybrid RRF + Cross-Encoder vs Multi-Hop CRAG
          </p>
        </div>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={retrievalData} margin={{ top: 10, right: 12, left: -12, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
              <XAxis dataKey="name" tick={{ fill: tickColor, fontSize: 11 }} />
              <YAxis domain={[0, 100]} tick={{ fill: tickColor, fontSize: 11 }} unit="%" />
              <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => `${v}%`} />
              <Legend wrapperStyle={{ fontSize: '11px', color: tickColor }} />
              <Bar dataKey="recall5" name="Recall@5" fill={primaryBarHex} radius={[4, 4, 0, 0]} />
              <Bar
                dataKey="precision5"
                name="Precision@5"
                fill={secondaryBarHex}
                radius={[4, 4, 0, 0]}
              />
              <Bar dataKey="mrr" name="MRR" fill="#0D9488" radius={[4, 4, 0, 0]} />
              <Bar dataKey="ndcg5" name="NDCG@5" fill="#8B5CF6" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Chart 4: Accuracy vs Latency Scatter */}
      <div className="rounded-2xl border border-surface-border bg-surface-card p-4 shadow-sm space-y-2">
        <div>
          <h3 className="text-sm font-semibold text-content-primary">
            4. Answer Accuracy (%) vs. Mean Latency (s) Trade-Off
          </h3>
          <p className="text-[11px] text-content-muted">
            Bubble size reflects average token consumption per query
          </p>
        </div>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 14, right: 20, left: -8, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={gridStroke} />
              <XAxis
                type="number"
                dataKey="latency"
                name="Mean Latency"
                unit="s"
                tick={{ fill: tickColor, fontSize: 11 }}
              />
              <YAxis
                type="number"
                dataKey="accuracy"
                name="Accuracy"
                domain={[0, 100]}
                unit="%"
                tick={{ fill: tickColor, fontSize: 11 }}
              />
              <ZAxis type="number" dataKey="tokens" range={[100, 420]} name="Mean Tokens" />
              <Tooltip
                cursor={{ strokeDasharray: '3 3', stroke: gridStroke }}
                contentStyle={tooltipStyle}
                content={({ active, payload }) => {
                  if (!active || !payload || payload.length === 0) return null;
                  const pt = payload[0].payload as (typeof scatterData)[number];
                  return (
                    <div
                      style={tooltipStyle}
                      className="p-2.5 border shadow-lg space-y-0.5 font-mono text-[11px]"
                    >
                      <p className="font-sans font-bold text-xs">{pt.name}</p>
                      <p>Accuracy: {pt.accuracy}%</p>
                      <p>Faithfulness: {pt.faithfulness}%</p>
                      <p>Mean Latency: {pt.latency}s</p>
                      <p>Mean Tokens: {pt.tokens}</p>
                    </div>
                  );
                }}
              />
              <Scatter name="Configurations" data={scatterData}>
                {scatterData.map((entry, idx) => (
                  <Cell key={entry.name} fill={scatterColors[idx % scatterColors.length]} />
                ))}
              </Scatter>
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};
