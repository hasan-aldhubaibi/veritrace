import React from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BookOpenCheck,
  Cpu,
  Database,
  Moon,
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

export type NavTab = 'workspace' | 'evaluation' | 'explorer';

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
  { id: 'workspace', label: 'Query Workbench', icon: BookOpenCheck },
  { id: 'evaluation', label: 'Evaluation & Ablation Lab', icon: BarChart3 },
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
      <div className="max-w-[1680px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
        {/* Brand Identity */}
        <div className="flex items-center gap-3 min-w-0">
          <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-accent to-accent-secondary flex items-center justify-center shadow-lg shadow-black/25 shrink-0">
            <ShieldCheck className="w-5 h-5 text-accent-fg" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="text-lg font-bold tracking-tight text-content-primary">
                VeriTrace
              </span>
              <span className="hidden sm:inline-flex items-center px-1.5 py-0.5 text-[10px] font-mono font-semibold uppercase tracking-wider rounded bg-accent/10 text-accent-text border border-accent/25">
                7-Stage Agentic RAG
              </span>
            </div>
            <p className="text-xs text-content-muted truncate">
              Self-Correcting Agentic RAG &amp; Hallucination Auditor
            </p>
          </div>
        </div>

        {/* Primary Navigation Tabs */}
        <nav className="flex items-center gap-1 p-1 rounded-xl bg-surface-panel border border-surface-border">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onTabChange(item.id)}
                className={`flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-sm font-medium transition-all ${
                  active
                    ? 'bg-surface-card text-accent-text shadow-sm border border-surface-border-strong'
                    : 'text-content-muted hover:text-content-primary'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span className="hidden md:inline">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* System Telemetry Pill + Theme Switcher + Quick Light/Dark Toggle */}
        <div className="flex items-center gap-2 shrink-0">
          <div
            className="hidden xl:flex items-center gap-2.5 px-3 py-1.5 rounded-full text-xs border border-surface-border bg-surface-card"
            title={
              healthError
                ? `Backend unreachable: ${healthError}`
                : health && !health.api_key_configured
                  ? 'Local retrieval works; add GEMINI_API_KEY in .env to run LLM generation & evaluation.'
                  : 'All systems operational'
            }
          >
            <span className="relative flex h-2.5 w-2.5">
              {isHealthy && (
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
              )}
              <span
                className={`relative inline-flex rounded-full h-2.5 w-2.5 ${
                  isHealthy ? 'bg-emerald-500' : 'bg-rose-500'
                }`}
              />
            </span>
            {health ? (
              <>
                <span className="font-mono font-medium text-content-primary">
                  {health.gemini_fast_model}
                </span>
                <span className="text-surface-border-strong">|</span>
                <span className="inline-flex items-center gap-1 text-content-muted font-mono">
                  <Cpu className="w-3.5 h-3.5" />
                  {health.device.toUpperCase()}
                </span>
                <span className="text-surface-border-strong">|</span>
                <span className="inline-flex items-center gap-1 text-content-muted tabular-nums">
                  <Database className="w-3.5 h-3.5" />
                  {health.document_count} docs
                </span>
                {!health.api_key_configured && (
                  <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-600 dark:text-amber-400 font-medium">
                    <AlertTriangle className="w-3 h-3" />
                    No API Key
                  </span>
                )}
              </>
            ) : (
              <span className="inline-flex items-center gap-1 text-rose-500 font-medium">
                <Activity className="w-3.5 h-3.5" />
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
