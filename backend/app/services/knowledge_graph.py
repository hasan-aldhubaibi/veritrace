"""Interactive corpus concept & cross-document Knowledge Graph builder (cached JSON)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas.documents import Chunk
from app.services.document_store import DocumentStore

# Curated high-signal technical ontology seed patterns to guarantee crisp academic nodes
# plus dynamic extraction of any document-specific terms across uploaded files.
_CURATED_CONCEPTS: list[tuple[str, str, list[str]]] = [
    ("Scaled Dot-Product Attention", "mechanism", ["scaled dot-product", "sqrt(d_k)", "dk"]),
    ("Multi-Head Attention", "architecture", ["multi-head attention", "mha"]),
    ("Grouped-Query Attention (GQA)", "architecture", ["grouped-query attention", "gqa"]),
    ("Multi-Query Attention (MQA)", "architecture", ["multi-query attention", "mqa"]),
    ("RoPE", "encoding", ["rope", "rotary position", "theta_base"]),
    ("Sinusoidal Positional Encoding", "encoding", ["sinusoidal positional"]),
    ("SwiGLU", "architecture", ["swiglu", "8/3", "8}{3}"]),
    ("RMSNorm", "architecture", ["rmsnorm", "root mean square"]),
    ("KV-Cache", "memory", ["kv-cache", "kv cache", "key-value cache"]),
    ("FlashAttention-2", "optimization", ["flashattention-2", "flashattention", "online softmax", "tiling"]),
    ("SRAM & HBM Tiling", "memory", ["sram", "hbm"]),
    ("Bi-Encoder Embeddings", "retrieval", ["bi-encoder", "bge-small", "bge-base", "384-dimensional"]),
    ("Cross-Encoder Reranker", "retrieval", ["cross-encoder", "ms-marco-minilm", "bge-reranker"]),
    ("Okapi BM25", "retrieval", ["bm25", "k_1 = 1.5", "k1=1.5", "b = 0.75"]),
    ("Reciprocal Rank Fusion (RRF)", "retrieval", ["reciprocal rank fusion", "rrf", "k = 60", "k=60"]),
    ("Semantic Chunking", "retrieval", ["semantic chunk", "structure-aware"]),
    ("Lost in the Middle", "phenomenon", ["lost in the middle", "u-shaped performance"]),
    ("HyDE", "retrieval", ["hyde", "hypothetical document"]),
    ("Corrective RAG (CRAG)", "agentic", ["corrective rag", "crag", "sufficiency score"]),
    ("Self-RAG", "agentic", ["self-rag", "reflection tokens"]),
    ("LoRA", "alignment", ["lora", "low-rank adaptation", "131,072", "128x"]),
    ("QLoRA", "alignment", ["qlora", "single 48 gb"]),
    ("4-bit NF4", "quantization", ["nf4", "normalfloat"]),
    ("Double Quantization", "quantization", ["double quantization", "0.127", "0.373"]),
    ("Paged Optimizers", "memory", ["paged optimizers", "unified memory"]),
    ("SFT", "alignment", ["supervised fine-tuning", "sft"]),
    ("RLHF (PPO)", "alignment", ["rlhf", "ppo", "reward model", "kl penalty"]),
    ("DPO", "alignment", ["dpo", "direct preference optimization", "bradley-terry"]),
    ("GRPO", "alignment", ["grpo", "group relative policy"]),
    ("Intrinsic Hallucination", "evaluation", ["intrinsic hallucination", "directly contradicts"]),
    ("Extrinsic Hallucination", "evaluation", ["extrinsic hallucination", "cannot be verified"]),
    ("FActScore", "evaluation", ["factscore", "atomic claim"]),
    ("NLI Verification", "evaluation", ["nli", "entailment", "natural language inference"]),
    ("RAGAS Metrics", "evaluation", ["ragas", "context precision", "context recall"]),
    ("ROUGE-L & BLEU", "evaluation", ["rouge-l", "bleu", "perplexity"]),
    ("LLM-as-a-Judge Bias", "evaluation", ["llm-as-a-judge", "position bias", "verbosity bias", "self-enhancement"]),
    ("Self-Correction Loop", "agentic", ["self-correction", "recovery rate"]),
    ("ReAct Prompting", "agentic", ["react", "thought-action-observation"]),
    ("Structured JSON Decoding", "agentic", ["structured json", "constrained grammar", "finite-state"]),
    ("Speculative Decoding", "inference", ["speculative decoding", "rejection sampling"]),
    ("vLLM PagedAttention", "inference", ["pagedattention", "vllm", "copy-on-write", "16 tokens"]),
    ("AWQ Quantization", "quantization", ["awq", "activation-aware", "1% salient"]),
    ("GPTQ Quantization", "quantization", ["gptq", "hessian", "optimal brain"]),
    ("GGUF Format", "quantization", ["gguf", "llama.cpp"]),
]

_DOC_CLUSTER_COLORS = [
    "#6366F1",  # Soft Indigo
    "#10B981",  # Sage Emerald
    "#0EA5E9",  # Sky Cyan
    "#F59E0B",  # Warm Amber
    "#F43F5E",  # Muted Rose
    "#8B5CF6",  # Soft Violet
    "#14B8A6",  # Teal
]


def _extract_dynamic_terms(chunks: list[Chunk], existing_names: set[str], max_extra: int = 8) -> list[tuple[str, str, list[str]]]:
    """Extract extra salient technical acronyms/terms for user-uploaded documents."""
    term_docs: dict[str, set[str]] = {}
    term_counts: Counter[str] = Counter()
    for ch in chunks:
        found = re.findall(r"\b(?:[A-Z]{2,}[0-9\-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]+)\b", ch.text)
        for tok in found:
            if len(tok) < 3 or tok in {"THE", "AND", "FOR", "NOT", "WITH", "LLM", "LLMs", "API", "JSON", "CPU", "GPU"}:
                continue
            if any(tok.lower() in n.lower() for n in existing_names):
                continue
            term_counts[tok] += 1
            term_docs.setdefault(tok, set()).add(ch.filename)

    extras: list[tuple[str, str, list[str]]] = []
    for term, cnt in term_counts.most_common(30):
        if cnt < 3:
            continue
        extras.append((term, "concept", [term.lower()]))
        if len(extras) >= max_extra:
            break
    return extras


def _compute_circle_force_layout(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    doc_names: list[str],
    width: float = 1000.0,
    height: float = 680.0,
) -> None:
    """Deterministic cluster-seeded spring layout so SVG renders cleanly with zero overlap."""
    cx, cy = width / 2.0, height / 2.0
    n_docs = max(1, len(doc_names))
    doc_centers: dict[str, tuple[float, float]] = {}
    for i, dname in enumerate(doc_names):
        angle = (2.0 * math.pi * i) / n_docs - math.pi / 2.0
        doc_centers[dname] = (cx + math.cos(angle) * 265.0, cy + math.sin(angle) * 185.0)

    # Seed nodes radially around their primary document cluster
    grouped: dict[str, list[dict[str, Any]]] = {}
    for node in nodes:
        grouped.setdefault(node["primary_doc"], []).append(node)

    pos: dict[str, list[float]] = {}
    for dname, grp in grouped.items():
        dcx, dcy = doc_centers.get(dname, (cx, cy))
        m = max(1, len(grp))
        for j, node in enumerate(grp):
            ang = (2.0 * math.pi * j) / m
            r = 55.0 + 38.0 * (j % 3)
            pos[node["id"]] = [dcx + math.cos(ang) * r, dcy + math.sin(ang) * r]

    # Simple deterministic repulsion + cluster pull + edge attraction (60 iterations)
    id_to_node = {n["id"]: n for n in nodes}
    for _ in range(60):
        forces: dict[str, list[float]] = {n["id"]: [0.0, 0.0] for n in nodes}

        # Pairwise repulsion
        node_ids = [n["id"] for n in nodes]
        for i in range(len(node_ids)):
            u = node_ids[i]
            ux, uy = pos[u]
            for j in range(i + 1, len(node_ids)):
                v = node_ids[j]
                vx, vy = pos[v]
                dx = ux - vx
                dy = uy - vy
                dist_sq = dx * dx + dy * dy + 16.0
                if dist_sq < 22000.0:
                    dist = math.sqrt(dist_sq)
                    rep = 1150.0 / dist_sq
                    fx = (dx / dist) * rep
                    fy = (dy / dist) * rep
                    forces[u][0] += fx
                    forces[u][1] += fy
                    forces[v][0] -= fx
                    forces[v][1] -= fy

        # Edge attraction
        for e in edges:
            u, v = e["source"], e["target"]
            ux, uy = pos[u]
            vx, vy = pos[v]
            dx = vx - ux
            dy = vy - uy
            dist = math.sqrt(dx * dx + dy * dy) + 1e-4
            target_len = 135.0 if e.get("cross_document") else 82.0
            pull = (dist - target_len) * (0.012 if e.get("cross_document") else 0.022)
            fx = (dx / dist) * pull
            fy = (dy / dist) * pull
            forces[u][0] += fx
            forces[u][1] += fy
            forces[v][0] -= fx
            forces[v][1] -= fy

        # Gentle pull toward primary document cluster center
        for nid, node in id_to_node.items():
            dcx, dcy = doc_centers.get(node["primary_doc"], (cx, cy))
            forces[nid][0] += (dcx - pos[nid][0]) * 0.032
            forces[nid][1] += (dcy - pos[nid][1]) * 0.032

        for nid in node_ids:
            pos[nid][0] = max(64.0, min(width - 64.0, pos[nid][0] + max(-18.0, min(18.0, forces[nid][0]))))
            pos[nid][1] = max(56.0, min(height - 56.0, pos[nid][1] + max(-18.0, min(18.0, forces[nid][1]))))

    for node in nodes:
        node["x"] = round(pos[node["id"]][0], 1)
        node["y"] = round(pos[node["id"]][1], 1)


def build_knowledge_graph(
    store: DocumentStore,
    output_path: Path,
) -> dict[str, Any]:
    """Extract concept nodes, cross-document co-occurrence edges, and supporting chunk links."""
    chunks = store.get_all_chunks("semantic")
    docs = sorted({c.filename for c in chunks})
    doc_color_map = {d: _DOC_CLUSTER_COLORS[i % len(_DOC_CLUSTER_COLORS)] for i, d in enumerate(docs)}

    if not chunks:
        empty = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "document_count": 0,
            "node_count": 0,
            "edge_count": 0,
            "cross_doc_edge_count": 0,
            "documents": [],
            "nodes": [],
            "edges": [],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(empty, indent=2), encoding="utf-8")
        return empty

    curated_names = {item[0] for item in _CURATED_CONCEPTS}
    concept_defs = list(_CURATED_CONCEPTS) + _extract_dynamic_terms(chunks, curated_names, max_extra=6)

    nodes: list[dict[str, Any]] = []
    node_chunks_map: dict[str, set[str]] = {}
    chunk_lookup = {c.chunk_id: c for c in chunks}

    for concept_name, category, patterns in concept_defs:
        matched_chunks: list[Chunk] = []
        doc_counter: Counter[str] = Counter()
        for ch in chunks:
            low = ch.context_text.lower()
            if any(p.lower() in low for p in patterns):
                matched_chunks.append(ch)
                doc_counter[ch.filename] += 1

        if not matched_chunks:
            continue

        node_id = re.sub(r"[^a-z0-9]+", "_", concept_name.lower()).strip("_")
        primary_doc = doc_counter.most_common(1)[0][0]
        all_docs = sorted(doc_counter.keys())
        node_chunks_map[node_id] = {c.chunk_id for c in matched_chunks}

        nodes.append(
            {
                "id": node_id,
                "label": concept_name,
                "category": category,
                "primary_doc": primary_doc,
                "documents": all_docs,
                "color": doc_color_map.get(primary_doc, "#6366F1"),
                "is_bridge": len(all_docs) >= 2,
                "mention_count": len(matched_chunks),
                "degree": 0,
                "x": 500.0,
                "y": 340.0,
                "chunks": [
                    {
                        "chunk_id": c.chunk_id,
                        "filename": c.filename,
                        "section_heading": c.section_heading,
                        "snippet": c.text[:360] + ("..." if len(c.text) > 360 else ""),
                    }
                    for c in matched_chunks[:4]
                ],
            }
        )

    # Build weighted co-occurrence edges (shared chunks + shared documents)
    edges: list[dict[str, Any]] = []
    for i in range(len(nodes)):
        na = nodes[i]
        ca = node_chunks_map[na["id"]]
        for j in range(i + 1, len(nodes)):
            nb = nodes[j]
            cb = node_chunks_map[nb["id"]]
            shared_chunk_ids = ca & cb
            if not shared_chunk_ids:
                continue
            cross_doc = na["primary_doc"] != nb["primary_doc"]
            weight = len(shared_chunk_ids) + (1 if cross_doc else 0)
            shared_docs = sorted({chunk_lookup[cid].filename for cid in shared_chunk_ids if cid in chunk_lookup})
            edges.append(
                {
                    "source": na["id"],
                    "target": nb["id"],
                    "weight": weight,
                    "shared_chunks": len(shared_chunk_ids),
                    "shared_docs": shared_docs,
                    "cross_document": cross_doc,
                }
            )

    # Keep strongest edges per node so graph stays readable & uncluttered
    edges.sort(key=lambda e: (1 if e["cross_document"] else 0, e["weight"]), reverse=True)
    deg: Counter[str] = Counter()
    kept_edges: list[dict[str, Any]] = []
    for e in edges:
        if deg[e["source"]] < 6 and deg[e["target"]] < 6:
            kept_edges.append(e)
            deg[e["source"]] += 1
            deg[e["target"]] += 1
        elif e["cross_document"] and len(kept_edges) < 120:
            kept_edges.append(e)
            deg[e["source"]] += 1
            deg[e["target"]] += 1

    for n in nodes:
        n["degree"] = deg[n["id"]]

    _compute_circle_force_layout(nodes, kept_edges, docs)

    graph = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "document_count": len(docs),
        "node_count": len(nodes),
        "edge_count": len(kept_edges),
        "cross_doc_edge_count": sum(1 for e in kept_edges if e["cross_document"]),
        "documents": [
            {"filename": d, "color": doc_color_map[d]}
            for d in docs
        ],
        "nodes": nodes,
        "edges": kept_edges,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    return graph


def load_or_build_knowledge_graph(
    store: DocumentStore,
    output_path: Path,
    *,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    if not force_rebuild and output_path.exists():
        try:
            data = json.loads(output_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("nodes"):
                return data
        except Exception:  # noqa: BLE001
            pass
    return build_knowledge_graph(store, output_path)
