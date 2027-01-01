"""FastAPI routes for the interactive cross-document Knowledge Graph Explorer."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Request

from app.config import Settings
from app.services.document_store import DocumentStore
from app.services.knowledge_graph import load_or_build_knowledge_graph

router = APIRouter(prefix="/api/graph", tags=["graph"])


@router.get("")
async def get_knowledge_graph(request: Request) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    store: DocumentStore = request.app.state.document_store
    return await asyncio.to_thread(
        load_or_build_knowledge_graph,
        store,
        settings.knowledge_graph_path,
        force_rebuild=False,
    )


@router.post("/build")
async def rebuild_knowledge_graph(request: Request) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    store: DocumentStore = request.app.state.document_store
    return await asyncio.to_thread(
        load_or_build_knowledge_graph,
        store,
        settings.knowledge_graph_path,
        force_rebuild=True,
    )
