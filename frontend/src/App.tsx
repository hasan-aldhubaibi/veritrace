import React, { useCallback, useEffect, useState } from 'react';
import { Navbar, type NavTab } from './components/layout/Navbar';
import { EvaluationLabPage } from './pages/EvaluationLabPage';
import { RetrievalExplorerPage } from './pages/RetrievalExplorerPage';
import { WorkspacePage } from './pages/WorkspacePage';
import { fetchDocuments, fetchHealth } from './services/apiClient';
import type { DocumentMetadata, HealthResponse } from './types/api';

export function App(): React.ReactElement {
  const [activeTab, setActiveTab] = useState<NavTab>('workspace');
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    const saved = window.localStorage.getItem('veritrace-theme');
    return saved === 'light' ? 'light' : 'dark';
  });
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentMetadata[]>([]);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    window.localStorage.setItem('veritrace-theme', theme);
  }, [theme]);

  const refreshSystem = useCallback(async () => {
    try {
      const [h, docs] = await Promise.all([fetchHealth(), fetchDocuments()]);
      setHealth(h);
      setDocuments(docs);
      setHealthError(null);
    } catch (err) {
      setHealthError(err instanceof Error ? err.message : 'Backend unreachable');
    }
  }, []);

  useEffect(() => {
    void refreshSystem();
    const timer = window.setInterval(() => {
      void fetchHealth()
        .then((h) => {
          setHealth(h);
          setHealthError(null);
        })
        .catch((err) => {
          setHealthError(err instanceof Error ? err.message : 'Backend unreachable');
        });
    }, 15000);
    return () => window.clearInterval(timer);
  }, [refreshSystem]);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 dark:bg-lab-950 text-slate-900 dark:text-slate-100">
      <Navbar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        health={health}
        healthError={healthError}
      />

      <div className="flex-1">
        {activeTab === 'workspace' && (
          <WorkspacePage documents={documents} onRefreshDocuments={refreshSystem} />
        )}
        {activeTab === 'evaluation' && <EvaluationLabPage theme={theme} />}
        {activeTab === 'explorer' && <RetrievalExplorerPage documents={documents} />}
      </div>
    </div>
  );
}

export default App;
