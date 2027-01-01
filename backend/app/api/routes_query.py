"""FastAPI routes for synchronous, SSE-streaming queries, and SQLite session history."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.schemas.pipeline import QueryRequest, QueryResponse
from app.services.history_store import HistoryStore
from app.services.llm_client import LLMConfigurationError
from app.services.orchestrator import VeriTraceOrchestrator

router = APIRouter(tags=["query"])


def _get_orchestrator(request: Request) -> VeriTraceOrchestrator:
    return request.app.state.orchestrator


def _get_history(request: Request) -> HistoryStore:
    return request.app.state.history_store


@router.post("/api/query", response_model=QueryResponse)
async def run_query_sync(request: Request, body: QueryRequest) -> QueryResponse:
    orchestrator = _get_orchestrator(request)
    history = _get_history(request)
    try:
        response = await orchestrator.run_query(body)
        if body.record_history:
            response.history_id = history.save(response)
        return response
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/api/query/stream")
async def stream_query(request: Request, body: QueryRequest) -> StreamingResponse:
    orchestrator = _get_orchestrator(request)
    history = _get_history(request)

    async def event_generator() -> AsyncGenerator[str, None]:
        async for event in orchestrator.stream_query(
            body, is_disconnected=request.is_disconnected
        ):
            if await request.is_disconnected():
                break
            if (
                event.type == "final_response"
                and event.response is not None
                and body.record_history
            ):
                try:
                    hid = history.save(event.response)
                    event.response.history_id = hid
                except Exception:  # noqa: BLE001
                    pass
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


@router.get("/api/history")
async def list_history(request: Request, limit: int = 30) -> list[dict[str, Any]]:
    history = _get_history(request)
    return history.list_recent(limit=limit)


@router.get("/api/history/{history_id}", response_model=QueryResponse)
async def get_history_item(request: Request, history_id: str) -> QueryResponse:
    history = _get_history(request)
    item = history.get(history_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"History item '{history_id}' not found.")
    return item


@router.delete("/api/history/{history_id}")
async def delete_history_item(request: Request, history_id: str) -> dict[str, Any]:
    history = _get_history(request)
    deleted = history.delete(history_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"History item '{history_id}' not found.")
    return {"deleted": True, "history_id": history_id}


@router.delete("/api/history")
async def clear_history(request: Request) -> dict[str, Any]:
    history = _get_history(request)
    count = history.clear()
    return {"cleared": True, "deleted_count": count}
