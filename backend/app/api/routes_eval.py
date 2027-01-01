"""FastAPI routes for the Quantitative Evaluation & Ablation Lab."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

from app.evaluation.report_exporter import export_report_bundle
from app.evaluation.runner import AblationRunner, get_dataset_info
from app.schemas.evaluation import AblationReport, DatasetInfoResponse, EvalRunRequest

router = APIRouter(tags=["evaluation"])


def _get_runner(request: Request) -> AblationRunner:
    runner: AblationRunner | None = getattr(request.app.state, "eval_runner", None)
    if runner is None:
        runner = AblationRunner(
            store=request.app.state.document_store,
            orchestrator=request.app.state.orchestrator,
            llm_client=request.app.state.llm_client,
            settings=request.app.state.settings,
        )
        request.app.state.eval_runner = runner
    return runner


@router.get("/api/eval/dataset", response_model=DatasetInfoResponse)
async def get_eval_dataset(request: Request) -> DatasetInfoResponse:
    return get_dataset_info(request.app.state.settings)


@router.get("/api/eval/latest")
async def get_latest_eval(request: Request) -> dict[str, object]:
    runner = _get_runner(request)
    report = runner.load_latest_report()
    return {
        "has_report": report is not None,
        "report": report.model_dump() if report is not None else None,
    }


@router.post("/api/eval/run/stream")
async def run_eval_stream(request: Request, body: EvalRunRequest) -> StreamingResponse:
    runner = _get_runner(request)

    async def event_generator() -> AsyncGenerator[str, None]:
        async for event in runner.stream_ablation(body):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/api/eval/export-report")
async def export_eval_report(
    request: Request,
    report_override: AblationReport | None = None,
) -> FileResponse:
    runner = _get_runner(request)
    report = report_override or runner.load_latest_report()
    if report is None:
        raise HTTPException(
            status_code=404,
            detail="No completed ablation evaluation found. Run the ablation study before exporting.",
        )

    export_dir = request.app.state.settings.resolved_exports_dir
    _assets, zip_path = await asyncio.to_thread(export_report_bundle, report, export_dir)
    return FileResponse(
        path=str(zip_path),
        filename="veritrace_report_assets.zip",
        media_type="application/zip",
    )
