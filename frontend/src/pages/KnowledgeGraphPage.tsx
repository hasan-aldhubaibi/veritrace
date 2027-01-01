import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ArrowRight,
  Loader2,
  Network,
  RefreshCw,
  Search,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { MathMarkdown } from '../components/common/MathMarkdown';
import { fetchKnowledgeGraph, rebuildKnowledgeGraph } from '../services/apiClient';
import { getSurfaceThemeMeta, type SurfaceThemeId } from '../theme/themes';
import type { GraphNode, KnowledgeGraphResponse } from '../types/api';

interface KnowledgeGraphPageProps {
  surfaceTheme: SurfaceThemeId;
  onQueryConcept: (query: string) => void;
}

export const KnowledgeGraphPage: React.FC<KnowledgeGraphPageProps> = ({
  surfaceTheme,
  onQueryConcept,
}) => {
  const [graph, setGraph] = useState<KnowledgeGraphResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [rebuilding, setRebuilding] = useState(false);
  const [search, setSearch] = useState('');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);

  const surfaceMeta = getSurfaceThemeMeta(surfaceTheme);

  const loadGraph = useCallback(async () => {
    setLoading(true);
    try {
      const data = await fetchKnowledgeGraph();
      setGraph(data);
      if (data.nodes.length > 0 && !selectedId) {
        const bridge = data.nodes.find((n) => n.is_bridge) ?? data.nodes[0];
        setSelectedId(bridge.id);
      }
    } finally {
      setLoading(false);
    }
  }, [selectedId]);

  useEffect(() => {
    void loadGraph();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleRebuild = async (): Promise<void> => {
    setRebuilding(true);
    try {
      const data = await rebuildKnowledgeGraph();
      setGraph(data);
    } finally {
      setRebuilding(false);
    }
  };

  const nodeMap = useMemo(() => {
    const map = new Map<string, GraphNode>();
    for (const n of graph?.nodes ?? []) {
      map.set(n.id, n);
    }
    return map;
  }, [graph]);

  const connectedIds = useMemo(() => {
    const set = new Set<string>();
    if (!selectedId || !graph) return set;
    set.add(selectedId);
    for (const e of graph.edges) {
      if (e.source === selectedId) set.add(e.target);
      if (e.target === selectedId) set.add(e.source);
    }
    return set;
  }, [graph, selectedId]);

  const matchesSearch = useCallback(
    (node: GraphNode) => {
      const q = search.trim().toLowerCase();
      if (!q) return true;
      return (
        node.label.toLowerCase().includes(q) ||
        node.category.toLowerCase().includes(q) ||
        node.primary_doc.toLowerCase().includes(q)
      );
    },
    [search],
  );

  const selectedNode = selectedId ? nodeMap.get(selectedId) ?? null : null;

  return (
    <div className="max-w-[1720px] mx-auto px-4 sm:px-6 py-5 space-y-4">
      {/* Header Toolbar */}
      <div className="rounded-2xl border border-surface-border bg-surface-card p-4 flex flex-wrap items-center justify-between gap-3 shadow-sm">
        <div>
          <h1 className="text-base font-bold text-content-primary flex items-center gap-2">
            <Network className="w-5 h-5 text-accent-text" />
            Corpus Knowledge Graph Explorer
          </h1>
          <p className="text-xs text-content-muted">
            Interactive SVG concept map highlighting cross-document bridge terms &amp; evidence chunks.
            {graph && (
              <span className="ml-2 font-mono text-content-secondary">
                {graph.node_count} concepts · {graph.edge_count} edges ({graph.cross_doc_edge_count} cross-doc)
              </span>
            )}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-content-muted absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter concepts..."
              className="rounded-xl border border-surface-border bg-surface-input pl-8 pr-3 py-1.5 text-xs text-content-primary focus:outline-none focus:ring-2 focus:ring-accent/40"
            />
          </div>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.65, Number((z - 0.15).toFixed(2))))}
            className="p-1.5 rounded-lg border border-surface-border bg-surface-panel text-content-secondary hover:text-content-primary"
            title="Zoom out"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(1.65, Number((z + 0.15).toFixed(2))))}
            className="p-1.5 rounded-lg border border-surface-border bg-surface-panel text-content-secondary hover:text-content-primary"
            title="Zoom in"
          >
            <ZoomIn className="w-4 h-4" />
          </button>
          <button
            type="button"
            disabled={rebuilding}
            onClick={() => void handleRebuild()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold border border-surface-border bg-surface-panel hover:bg-surface-elevated text-content-primary disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${rebuilding ? 'animate-spin' : ''}`} />
            Rebuild Graph
          </button>
        </div>
      </div>

      {/* Main Split: Interactive SVG Canvas + Right Node Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        <div className="lg:col-span-8 rounded-2xl border border-surface-border bg-surface-card p-3 space-y-2 shadow-sm">
          {/* Document Cluster Legend */}
          {graph && graph.documents.length > 0 && (
            <div className="flex flex-wrap items-center gap-3 px-1 pb-2 border-b border-surface-border text-[11px]">
              {graph.documents.map((d) => (
                <span key={d.filename} className="inline-flex items-center gap-1.5 text-content-muted">
                  <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: d.color }} />
                  {d.filename.replace(/^\d+_/, '').replace('.md', '')}
                </span>
              ))}
              <span className="ml-auto text-[10px] font-mono text-content-muted">
                Dashed = Cross-Doc Bridge
              </span>
            </div>
          )}

          {loading ? (
            <div className="h-[560px] flex items-center justify-center gap-2 text-xs text-content-muted">
              <Loader2 className="w-4 h-4 animate-spin" /> Building concept graph...
            </div>
          ) : !graph || graph.nodes.length === 0 ? (
            <div className="h-[560px] flex items-center justify-center text-xs text-content-muted">
              Load the 5-doc corpus in Workbench to generate the Knowledge Graph.
            </div>
          ) : (
            <div className="overflow-auto rounded-xl bg-surface-canvas border border-surface-border">
              <svg
                viewBox="0 0 1000 680"
                className="w-full h-[560px] select-none transition-transform duration-150"
                style={{ transform: `scale(${zoom})`, transformOrigin: 'center center' }}
              >
                {/* Edges */}
                {graph.edges.map((e, idx) => {
                  const src = nodeMap.get(e.source);
                  const dst = nodeMap.get(e.target);
                  if (!src || !dst) return null;
                  const isActive =
                    selectedId === e.source || selectedId === e.target;
                  const dimmed = Boolean(selectedId && !isActive);
                  return (
                    <line
                      key={idx}
                      x1={src.x}
                      y1={src.y}
                      x2={dst.x}
                      y2={dst.y}
                      stroke={isActive ? '#6366F1' : e.cross_document ? '#10B981' : surfaceMeta.gridHex}
                      strokeOpacity={dimmed ? 0.14 : isActive ? 0.9 : 0.48}
                      strokeWidth={isActive ? 2.2 : e.cross_document ? 1.4 : 1.0}
                      strokeDasharray={e.cross_document ? '5 4' : undefined}
                    />
                  );
                })}

                {/* Nodes */}
                {graph.nodes.map((node) => {
                  const isSelected = selectedId === node.id;
                  const isNeighbor = connectedIds.has(node.id);
                  const isMatch = matchesSearch(node);
                  const dimmed = (selectedId && !isNeighbor) || !isMatch;
                  const radius = Math.min(20, 8 + node.mention_count * 1.4);

                  return (
                    <g
                      key={node.id}
                      onClick={() => setSelectedId(node.id)}
                      className="cursor-pointer"
                      style={{ opacity: dimmed ? 0.22 : 1 }}
                    >
                      {isSelected && (
                        <circle
                          cx={node.x}
                          cy={node.y}
                          r={radius + 6}
                          fill="none"
                          stroke={node.color}
                          strokeWidth={2}
                          strokeOpacity={0.65}
                        />
                      )}
                      <circle
                        cx={node.x}
                        cy={node.y}
                        r={radius}
                        fill={node.color}
                        fillOpacity={isSelected ? 1 : 0.85}
                        stroke={surfaceMeta.canvasHex}
                        strokeWidth={1.8}
                      />
                      <text
                        x={node.x}
                        y={node.y + radius + 12}
                        textAnchor="middle"
                        fill={surfaceMeta.textHex}
                        fontSize={isSelected ? 11 : 9.5}
                        fontWeight={isSelected ? 700 : 500}
                      >
                        {node.label.length > 22 ? `${node.label.slice(0, 20)}…` : node.label}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>
          )}
        </div>

        {/* Right Side: Selected Concept Details + Supporting Chunks */}
        <aside className="lg:col-span-4 rounded-2xl border border-surface-border bg-surface-card p-4 space-y-3.5 shadow-sm">
          {selectedNode ? (
            <>
              <div className="space-y-1.5 border-b border-surface-border pb-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span
                      className="w-3 h-3 rounded-full shrink-0"
                      style={{ backgroundColor: selectedNode.color }}
                    />
                    <h2 className="text-sm font-bold text-content-primary">{selectedNode.label}</h2>
                  </div>
                  {selectedNode.is_bridge && (
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-400 border border-emerald-500/25">
                      BRIDGE
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap gap-1.5 text-[10px] font-mono text-content-muted">
                  <span className="px-1.5 py-0.5 rounded bg-surface-panel">{selectedNode.category}</span>
                  <span className="px-1.5 py-0.5 rounded bg-surface-panel">{selectedNode.mention_count} chunks</span>
                  <span className="px-1.5 py-0.5 rounded bg-surface-panel">{selectedNode.degree} links</span>
                </div>
              </div>

              <button
                type="button"
                onClick={() =>
                  onQueryConcept(
                    `Explain ${selectedNode.label} and how it connects to related techniques in the corpus.`,
                  )
                }
                className="w-full flex items-center justify-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold bg-accent hover:bg-accent-hover text-accent-fg shadow-md shadow-black/20"
              >
                Query This Concept in Workbench
                <ArrowRight className="w-3.5 h-3.5" />
              </button>

              {/* Connected Nodes */}
              <div className="space-y-1.5">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-content-muted">
                  Connected Concepts ({Math.max(0, connectedIds.size - 1)})
                </h3>
                <div className="flex flex-wrap gap-1.5 max-h-28 overflow-y-auto">
                  {Array.from(connectedIds)
                    .filter((cid) => cid !== selectedNode.id)
                    .map((cid) => {
                      const nb = nodeMap.get(cid);
                      if (!nb) return null;
                      return (
                        <button
                          key={cid}
                          type="button"
                          onClick={() => setSelectedId(cid)}
                          className="px-2 py-0.5 rounded-lg border border-surface-border bg-surface-panel text-[11px] text-content-secondary hover:border-accent/50"
                        >
                          {nb.label}
                        </button>
                      );
                    })}
                </div>
              </div>

              {/* Supporting Source Chunks */}
              <div className="space-y-2">
                <h3 className="text-[11px] font-semibold uppercase tracking-wider text-content-muted">
                  Supporting Source Chunks
                </h3>
                <div className="space-y-2 max-h-[310px] overflow-y-auto pr-0.5">
                  {selectedNode.chunks.map((ch) => (
                    <div
                      key={ch.chunk_id}
                      className="rounded-xl border border-surface-border bg-surface-panel/70 p-2.5 space-y-1"
                    >
                      <div className="flex items-center justify-between gap-2 text-[11px]">
                        <span className="font-semibold text-content-primary truncate">
                          {ch.filename}
                        </span>
                        <span className="text-content-muted truncate max-w-[140px]">
                          {ch.section_heading}
                        </span>
                      </div>
                      <div className="text-[11px] text-content-secondary leading-relaxed">
                        <MathMarkdown content={ch.snippet} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <p className="text-xs text-content-muted py-12 text-center">
              Click any concept node in the graph to inspect cross-document links and source chunks.
            </p>
          )}
        </aside>
      </div>
    </div>
  );
};
