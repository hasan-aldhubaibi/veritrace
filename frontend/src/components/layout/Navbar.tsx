import React from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BookOpenCheck,
  Columns3,
  Cpu,
  Database,
  FlaskConical,
  Moon,
  Network,
  SearchCode,
  ShieldCheck,
  Sun,
} from 'lucide-react';
import {
  getSurfaceThemeMeta,
  type AccentColorId,
  type SurfaceThemeId,
} from '../../theme/themes';
import type { HealthResponse } from '../../types/api';
import { ThemeSwitcher } from './ThemeSwitcher';

export type NavTab =
  | 'workspace'
  | 'arena'
  | 'training'
  | 'graph'
  | 'evaluation'
  | 'explorer';

interface NavbarProps {
  activeTab: NavTab;
  onTabChange: (tab: NavTab) => void;
  surfaceTheme: SurfaceThemeId;
  accentColor: AccentColorId;
  onSelectSurface: (theme: SurfaceThemeId) => void;
  onSelectAccent: (accent: AccentColorId) => void;
  onToggleDarkLight: () => void;
  health: HealthResponse | null;
  healthError: string | null;
}

const NAV_ITEMS: { id: NavTab; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'workspace', label: 'Workbench', icon: BookOpenCheck },
  { id: 'arena', label: 'Live Arena', icon: Columns3 },
  { id: 'training', label: 'Training Studio', icon: FlaskConical },
  { id: 'graph', label: 'Knowledge Graph', icon: Network },
  { id: 'evaluation', label: 'Ablation Lab', icon: BarChart3 },
  { id: 'explorer', label: 'Retrieval Explorer', icon: SearchCode },
];

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  onTabChange,
  surfaceTheme,
  accentColor,
  onSelectSurface,
  onSelectAccent,
  onToggleDarkLight,
  health,
  healthError,
}) => {
  const isHealthy = Boolean(health && health.status === 'ok');
  const isDark = getSurfaceThemeMeta(surfaceTheme).isDark;

  return (
    <header className="sticky top-0 z-30 border-b border-surface-border bg-surface-canvas/90 backdrop-blur-md">
      <div className="max-w-[1720px] mx-auto px-3 sm:px-5 h-15 py-2.5 flex items-center justify-between gap-3">
        {/* Brand Identity */}
        <div className="flex items-center gap-2.5 min-w-0 shrink-0">
          <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-accent to-accent-secondary flex items-center justify-center shadow-lg shadow-black/25 shrink-0">
            <ShieldCheck className="w-5 h-5 text-accent-fg" />
          </div>
          <div className="min-w-0 hidden sm:block">
            <div className="flex items-center gap-1.5">
              <span className="text-base font-bold tracking-tight text-content-primary">
                VeriTrace
              </span>
              <span className="px-1.5 py-0.5 text-[9px] font-mono font-semibold uppercase tracking-wider rounded bg-accent/15 text-accent-text border border-accent/25">
                v2.0
              </span>
            </div>
            <p className="text-[10px] text-content-muted leading-none mt-0.5 hidden 2xl:block">
              Self-Correcting Agentic RAG &amp; Auditor
            </p>
          </div>
        </div>

        {/* Compact 6-Tab Navigation */}
        <nav className="flex items-center gap-0.5 p-1 rounded-xl bg-surface-panel border border-surface-border overflow-x-auto max-w-full">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onTabChange(item.id)}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-all ${
                  active
                    ? 'bg-surface-card text-accent-text shadow-sm border border-surface-border-strong'
                    : 'text-content-muted hover:text-content-primary border border-transparent'
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span className="hidden lg:inline">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* System Telemetry Pill + Theme Switcher + Quick Light/Dark Toggle */}
        <div className="flex items-center gap-2 shrink-0">
          <div
            className="hidden 2xl:flex items-center gap-2 px-2.5 py-1.5 rounded-full text-[11px] border border-surface-border bg-surface-card"
            title={
              healthError
                ? `Backend unreachable: ${healthError}`
                : health && !health.api_key_configured
                  ? 'Local retrieval works; add GEMINI_API_KEY in .env to run LLM generation.'
                  : 'All systems operational'
            }
          >
            <span className="relative flex h-2 w-2">
              {isHealthy && (
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
              )}
              <span
                className={`relative inline-flex rounded-full h-2 w-2 ${
                  isHealthy ? 'bg-emerald-500' : 'bg-rose-500'
                }`}
              />
            </span>
            {health ? (
              <>
                <span className="font-mono font-medium text-content-primary">
                  {health.gemini_fast_model}
                </span>
                <span className="text-content-muted">|</span>
                <span className="inline-flex items-center gap-1 text-content-muted font-mono">
                  <Cpu className="w-3 h-3" />
                  {health.device.toUpperCase()}
                </span>
                <span className="text-content-muted">|</span>
                <span className="inline-flex items-center gap-1 text-content-muted tabular-nums">
                  <Database className="w-3 h-3" />
                  {health.document_count} docs
                </span>
                {health.finetuned_embedder_ready && health.local_nli_ready && (
                  <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-400 font-mono text-[10px] font-semibold">
                    FT+NLI
                  </span>
                )}
                {!health.api_key_configured && (
                  <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-400 font-medium">
                    <AlertTriangle className="w-3 h-3" />
                    No Key
                  </span>
                )}
              </>
            ) : (
              <span className="inline-flex items-center gap-1 text-rose-500 font-medium">
                <Activity className="w-3 h-3" />
                Connecting...
              </span>
            )}
          </div>

          <ThemeSwitcher
            surfaceTheme={surfaceTheme}
            accentColor={accentColor}
            onSelectSurface={onSelectSurface}
            onSelectAccent={onSelectAccent}
          />

          <button
            type="button"
            onClick={onToggleDarkLight}
            aria-label="Toggle Light/Dark mode"
            title={isDark ? 'Switch to Light mode' : 'Switch to Dark mode'}
            className="p-2 rounded-lg border border-surface-border bg-surface-card text-content-secondary hover:bg-surface-panel transition-colors"
          >
            {isDark ? (
              <Sun className="w-4 h-4 text-amber-400" />
            ) : (
              <Moon className="w-4 h-4 text-content-primary" />
            )}
          </button>
        </div>
      </div>
    </header>
  );
};
