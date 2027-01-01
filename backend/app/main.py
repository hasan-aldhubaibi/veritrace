"""FastAPI entrypoint with lifespan local-model preloading, CORS, and v2.0 routers."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_documents import router as documents_router
from app.api.routes_graph import router as graph_router
from app.api.routes_query import router as query_router
from app.api.routes_training import router as training_router
from app.config import Settings, get_settings
from app.services.document_store import DocumentStore, LocalModelManager
from app.services.history_store import HistoryStore
from app.services.llm_client import GeminiClient
from app.services.local_nli import LocalNliVerifier
from app.services.orchestrator import VeriTraceOrchestrator
from app.services.retriever import HybridRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("veritrace")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory supporting both production uvicorn and isolated test runs."""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app_settings.ensure_directories()
        model_manager = LocalModelManager(app_settings)
        model_manager.load_models()

        local_nli = LocalNliVerifier(app_settings)
        document_store = DocumentStore(settings=app_settings, model_manager=model_manager)
        history_store = HistoryStore(app_settings.history_db_path)
        retriever = HybridRetriever(store=document_store)
        llm_client = GeminiClient(settings=app_settings)
        orchestrator = VeriTraceOrchestrator(
            retriever=retriever,
            llm_client=llm_client,
            local_nli=local_nli,
        )

        app.state.settings = app_settings
        app.state.model_manager = model_manager
        app.state.local_nli = local_nli
        app.state.document_store = document_store
        app.state.history_store = history_store
        app.state.retriever = retriever
        app.state.llm_client = llm_client
        app.state.orchestrator = orchestrator

        logger.info(
            "VeriTrace v2.0 ready | device=%s | ft_emb=%s | local_nli=%s | fast=%s | strong=%s | api_key=%s",
            model_manager.device,
            model_manager.has_finetuned_embedder,
            local_nli.is_available,
            app_settings.gemini_fast_model,
            app_settings.gemini_strong_model,
            "present" if app_settings.has_api_key else "MISSING",
        )
        yield

    app = FastAPI(
        title="VeriTrace v2.0 — Self-Correcting Agentic RAG & Hallucination-Auditing Workbench",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origin_list + ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, object]:
        settings_obj: Settings = request.app.state.settings
        models: LocalModelManager = request.app.state.model_manager
        local_nli: LocalNliVerifier = request.app.state.local_nli
        store: DocumentStore = request.app.state.document_store
        docs = store.list_documents()
        return {
            "status": "ok",
            "version": "2.0.0",
            "embedding_model": settings_obj.embedding_model,
            "reranker_model": settings_obj.reranker_model,
            "finetuned_embedder_ready": models.has_finetuned_embedder,
            "local_nli_ready": local_nli.is_available,
            "device": models.device,
            "models_loaded": models.loaded,
            "gemini_fast_model": settings_obj.gemini_fast_model,
            "gemini_strong_model": settings_obj.gemini_strong_model,
            "api_key_configured": settings_obj.has_api_key,
            "document_count": len(docs),
            "semantic_chunk_count": sum(d.semantic_chunk_count for d in docs),
            "fixed_chunk_count": sum(d.fixed_chunk_count for d in docs),
        }

    app.include_router(documents_router)
    app.include_router(query_router)
    app.include_router(training_router)
    app.include_router(graph_router)

    try:
        from app.api.routes_eval import router as eval_router

        app.include_router(eval_router)
    except ImportError:
        pass

    return app


app = create_app()
