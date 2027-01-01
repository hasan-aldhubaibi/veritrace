import React, { useCallback, useEffect, useState } from 'react';
import { Navbar, type NavTab } from './components/layout/Navbar';
import { ArenaPage } from './pages/ArenaPage';
import { EvaluationLabPage } from './pages/EvaluationLabPage';
import { KnowledgeGraphPage } from './pages/KnowledgeGraphPage';
import { RetrievalExplorerPage } from './pages/RetrievalExplorerPage';
import { TrainingStudioPage } from './pages/TrainingStudioPage';
import { WorkspacePage } from './pages/WorkspacePage';
import { fetchDocuments, fetchHealth } from './services/apiClient';
import {
  STORAGE_KEYS,
  applyThemeToDocument,
  getSurfaceThemeMeta,
  isValidSurfaceTheme,
  loadInitialAccentColor,
  loadInitialSurfaceTheme,
  type AccentColorId,
  type SurfaceThemeId,
} from './theme/themes';
import type { DocumentMetadata, HealthResponse } from './types/api';

export function App(): React.ReactElement {
  const [activeTab, setActiveTab] = useState<NavTab>('workspace');
  const [surfaceTheme, setSurfaceTheme] = useState<SurfaceThemeId>(loadInitialSurfaceTheme);
  const [accentColor, setAccentColor] = useState<AccentColorId>(loadInitialAccentColor);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentMetadata[]>([]);
  const [pendingQuery, setPendingQuery] = useState<string | null>(null);

  useEffect(() => {
    applyThemeToDocument(surfaceTheme, accentColor);
    window.localStorage.setItem(STORAGE_KEYS.surfaceTheme, surfaceTheme);
    window.localStorage.setItem(STORAGE_KEYS.accentColor, accentColor);

    const meta = getSurfaceThemeMeta(surfaceTheme);
    if (meta.isDark) {
      window.localStorage.setItem(STORAGE_KEYS.lastDarkTheme, surfaceTheme);
    } else {
      window.localStorage.setItem(STORAGE_KEYS.lastLightTheme, surfaceTheme);
    }
  }, [surfaceTheme, accentColor]);

  const handleToggleDarkLight = useCallback(() => {
    const currentMeta = getSurfaceThemeMeta(surfaceTheme);
    if (currentMeta.isDark) {
      const savedLight = window.localStorage.getItem(STORAGE_KEYS.lastLightTheme);
      setSurfaceTheme(
        isValidSurfaceTheme(savedLight) && !getSurfaceThemeMeta(savedLight).isDark
          ? savedLight
          : 'nordic-light',
      );
    } else {
      const savedDark = window.localStorage.getItem(STORAGE_KEYS.lastDarkTheme);
      setSurfaceTheme(
        isValidSurfaceTheme(savedDark) && getSurfaceThemeMeta(savedDark).isDark
          ? savedDark
          : 'soft-obsidian',
      );
    }
  }, [surfaceTheme]);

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

  const handleQueryConceptInWorkbench = useCallback((conceptQuery: string) => {
    setPendingQuery(conceptQuery);
    setActiveTab('workspace');
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-surface-canvas text-content-primary transition-colors duration-150">
      <Navbar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        surfaceTheme={surfaceTheme}
        accentColor={accentColor}
        onSelectSurface={setSurfaceTheme}
        onSelectAccent={setAccentColor}
        onToggleDarkLight={handleToggleDarkLight}
        health={health}
        healthError={healthError}
      />

      <div className="flex-1">
        {activeTab === 'workspace' && (
          <WorkspacePage
            documents={documents}
            onRefreshDocuments={refreshSystem}
            pendingQuery={pendingQuery}
            onConsumePendingQuery={() => setPendingQuery(null)}
          />
        )}
        {activeTab === 'arena' && <ArenaPage />}
        {activeTab === 'training' && (
          <TrainingStudioPage
            surfaceTheme={surfaceTheme}
            accentColor={accentColor}
            onModelsUpdated={refreshSystem}
          />
        )}
        {activeTab === 'graph' && (
          <KnowledgeGraphPage
            surfaceTheme={surfaceTheme}
            onQueryConcept={handleQueryConceptInWorkbench}
          />
        )}
        {activeTab === 'evaluation' && (
          <EvaluationLabPage surfaceTheme={surfaceTheme} accentColor={accentColor} />
        )}
        {activeTab === 'explorer' && <RetrievalExplorerPage documents={documents} />}
      </div>
    </div>
  );
}

export default App;
