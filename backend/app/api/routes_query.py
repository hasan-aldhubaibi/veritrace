"""FastAPI routes for synchronous and SSE-streaming VeriTrace queries."""

from __future__ import annotations

from collections.abc import AsyncGenerator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.schemas.pipeline import QueryRequest, QueryResponse
from app.services.llm_client import LLMConfigurationError
from app.services.orchestrator import VeriTraceOrchestrator

router = APIRouter(tags=["query"])


def _get_orchestrator(request: Request) -> VeriTraceOrchestrator:
    return request.app.state.orchestrator


@router.post("/api/query", response_model=QueryResponse)
async def run_query_sync(request: Request, body: QueryRequest) -> QueryResponse:
    orchestrator = _get_orchestrator(request)
    try:
        return await orchestrator.run_query(body)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/api/query/stream")
async def stream_query(request: Request, body: QueryRequest) -> StreamingResponse:
    orchestrator = _get_orchestrator(request)

    async def event_generator() -> AsyncGenerator[str, None]:
        async for event in orchestrator.stream_query(body):
            payload = event.model_dump_json(exclude_none=True)
            yield f"data: {payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
