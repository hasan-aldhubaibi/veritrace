import React from 'react';
import {
  Activity,
  BarChart3,
  BookOpenCheck,
  Cpu,
  Database,
  Moon,
  SearchCode,
  ShieldCheck,
  Sun,
  AlertTriangle,
} from 'lucide-react';
import type { HealthResponse } from '../../types/api';

export type NavTab = 'workspace' | 'evaluation' | 'explorer';

interface NavbarProps {
  activeTab: NavTab;
  onTabChange: (tab: NavTab) => void;
  theme: 'dark' | 'light';
  onToggleTheme: () => void;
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
  theme,
  onToggleTheme,
  health,
  healthError,
}) => {
  const isHealthy = Boolean(health && health.status === 'ok');

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200/80 dark:border-slate-800/90 bg-white/90 dark:bg-lab-950/90 backdrop-blur-md">
      <div className="max-w-[1680px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
        {/* Brand Identity */}
        <div className="flex items-center gap-3 min-w-0">
          <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-blue-600 via-indigo-600 to-teal-500 flex items-center justify-center shadow-lg shadow-blue-500/20 shrink-0">
            <ShieldCheck className="w-5 h-5 text-white" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="text-lg font-bold tracking-tight text-slate-900 dark:text-white">
                VeriTrace
              </span>
              <span className="hidden sm:inline-flex items-center px-1.5 py-0.5 text-[10px] font-mono font-semibold uppercase tracking-wider rounded bg-blue-500/10 text-blue-600 dark:text-blue-400 border border-blue-500/20">
                7-Stage Agentic RAG
              </span>
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400 truncate">
              Self-Correcting Agentic RAG &amp; Hallucination Auditor
            </p>
          </div>
        </div>

        {/* Primary Navigation Tabs */}
        <nav className="flex items-center gap-1 p-1 rounded-xl bg-slate-100 dark:bg-lab-900 border border-slate-200 dark:border-slate-800">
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
                    ? 'bg-white dark:bg-slate-800 text-blue-600 dark:text-blue-400 shadow-sm border border-slate-200/80 dark:border-slate-700'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span className="hidden md:inline">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* System Telemetry Pill + Theme Toggle */}
        <div className="flex items-center gap-2.5 shrink-0">
          <div
            className="hidden xl:flex items-center gap-2.5 px-3 py-1.5 rounded-full text-xs border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-lab-900"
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
                <span className="font-mono font-medium text-slate-700 dark:text-slate-200">
                  {health.gemini_fast_model}
                </span>
                <span className="text-slate-300 dark:text-slate-700">|</span>
                <span className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-400 font-mono">
                  <Cpu className="w-3.5 h-3.5" />
                  {health.device.toUpperCase()}
                </span>
                <span className="text-slate-300 dark:text-slate-700">|</span>
                <span className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-400 tabular-nums">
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

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label="Toggle Light/Dark theme"
            className="p-2 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-lab-900 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
          >
            {theme === 'dark' ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-indigo-600" />}
          </button>
        </div>
      </div>
    </header>
  );
};
