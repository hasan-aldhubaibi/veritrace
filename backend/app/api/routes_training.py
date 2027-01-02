"""FastAPI routes for VeriTrace v2.0 PyTorch Model Training Studio & Local NLI Sandbox."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import Settings
from app.evaluation.report_exporter import (
    plot_05_training_curves_and_confusion,
    plot_06_calibration_and_ood_benchmarks,
    plot_07_base_vs_finetuned_retrieval,
)
from app.services.document_store import DocumentStore
from app.services.local_nli import LocalNliVerifier
from app.training.dataset_builder import build_training_datasets
from app.training.train_embedder import train_embedder_model
from app.training.train_nli_auditor import train_nli_auditor_model

router = APIRouter(prefix="/api/training", tags=["training"])


class TrainingRunRequest(BaseModel):
    rebuild_datasets: bool = True
    embedder_epochs: int = Field(default=5, ge=1, le=12)
    nli_epochs: int = Field(default=6, ge=1, le=12)
    batch_size: int = Field(default=4, ge=2, le=16)


class NliPredictRequest(BaseModel):
    evidence: str = Field(..., min_length=1, max_length=4000)
    claim: str = Field(..., min_length=1, max_length=1000)
    mc_passes: int = Field(default=10, ge=1, le=20)


def _read_json_if_exists(primary: Path, fallback: Path | None = None) -> dict[str, Any] | None:
    for path in (primary, fallback):
        if path is not None and path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
    return None


@router.get("/status")
async def get_training_status(request: Request) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    store: DocumentStore = request.app.state.document_store
    local_nli: LocalNliVerifier = request.app.state.local_nli

    emb_report = _read_json_if_exists(
        settings.models_dir / "embedder_training_report.json",
        settings.default_models_dir / "embedder_training_report.json",
    )
    nli_report = _read_json_if_exists(
        settings.models_dir / "nli_training_report.json",
        settings.default_models_dir / "nli_training_report.json",
    )
    manifest = _read_json_if_exists(
        settings.training_data_dir / "dataset_manifest.json",
        settings.default_models_dir.parent / "training_data" / "dataset_manifest.json",
    )

    return {
        "finetuned_embedder_ready": store.models.has_finetuned_embedder,
        "local_nli_ready": local_nli.is_available,
        "dataset_manifest": manifest,
        "embedder_report": emb_report,
        "nli_report": nli_report,
    }


@router.post("/nli-predict")
async def predict_local_nli(request: Request, body: NliPredictRequest) -> dict[str, Any]:
    local_nli: LocalNliVerifier = request.app.state.local_nli
    if not local_nli.is_available:
        raise HTTPException(
            status_code=503,
            detail="Local NLI model weights are not trained yet. Run Training Studio or scripts/train_models.py.",
        )
    try:
        return await asyncio.to_thread(
            local_nli.predict_with_uncertainty,
            body.evidence,
            body.claim,
            mc_passes=body.mc_passes,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/run/stream")
async def stream_model_training(request: Request, body: TrainingRunRequest) -> StreamingResponse:
    settings: Settings = request.app.state.settings
    store: DocumentStore = request.app.state.document_store
    local_nli: LocalNliVerifier = request.app.state.local_nli

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    cancel_event = threading.Event()

    def _emit(payload: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, payload)

    def _train_worker() -> None:
        try:
            _emit({"type": "stage", "stage": "datasets", "message": "Building zero-leakage datasets..."})
            manifest = build_training_datasets(settings, force=body.rebuild_datasets)
            _emit({"type": "dataset_ready", "manifest": manifest})

            if cancel_event.is_set():
                _emit({"type": "cancelled", "message": "Training cancelled by user."})
                return

            _emit({"type": "stage", "stage": "embedder", "message": "Fine-tuning BAAI/bge-small-en-v1.5..."})
            emb_report = train_embedder_model(
                settings,
                epochs=body.embedder_epochs,
                batch_size=body.batch_size,
                progress_callback=lambda ev: _emit({"type": "epoch", **ev}),
                cancel_event=cancel_event,
            )
            _emit({"type": "model_complete", "model": "embedder", "report": emb_report})

            if cancel_event.is_set():
                _emit({"type": "cancelled", "message": "Training cancelled by user."})
                return

            _emit({"type": "stage", "stage": "nli", "message": "Fine-tuning 3-class MiniLM-L6 NLI verifier..."})
            nli_report = train_nli_auditor_model(
                settings,
                epochs=body.nli_epochs,
                batch_size=body.batch_size,
                progress_callback=lambda ev: _emit({"type": "epoch", **ev}),
                cancel_event=cancel_event,
            )
            _emit({"type": "model_complete", "model": "nli", "report": nli_report})

            # Hot-reload newly trained weights + rebuild fine-tuned Chroma index + export charts
            store.models.reload_finetuned_embedder()
            store.ensure_finetuned_collection_indexed(force_rebuild=True)
            local_nli.reload()

            export_dir = settings.resolved_exports_dir
            plot_05_training_curves_and_confusion(
                emb_report, nli_report, export_dir / "05_training_curves_and_nli_confusion.png"
            )
            plot_06_calibration_and_ood_benchmarks(
                nli_report, export_dir / "06_calibration_and_ood_benchmarks.png"
            )
            plot_07_base_vs_finetuned_retrieval(
                emb_report, export_dir / "07_base_vs_finetuned_retrieval.png"
            )

            _emit(
                {
                    "type": "training_complete",
                    "dataset_manifest": manifest,
                    "embedder_report": emb_report,
                    "nli_report": nli_report,
                }
            )
        except Exception as exc:  # noqa: BLE001
            _emit({"type": "error", "message": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    worker_thread = threading.Thread(target=_train_worker, daemon=True)
    worker_thread.start()

    async def event_generator() -> AsyncGenerator[str, None]:
        while True:
            if await request.is_disconnected():
                cancel_event.set()
                break
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
