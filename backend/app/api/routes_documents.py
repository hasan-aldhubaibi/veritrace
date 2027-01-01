"""FastAPI routes for document management, chunk inspection, and retriever comparison."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from app.schemas.documents import (
    ChunkingStrategy,
    DocumentChunksResponse,
    DocumentMetadata,
    LoadCorpusResponse,
    RetrieverCompareRequest,
    RetrieverCompareResponse,
    UploadResponse,
)
from app.services.document_store import DocumentStore
from app.services.retriever import HybridRetriever

router = APIRouter(tags=["documents"])


def _get_store(request: Request) -> DocumentStore:
    return request.app.state.document_store


def _get_retriever(request: Request) -> HybridRetriever:
    return request.app.state.retriever


@router.get("/api/documents", response_model=list[DocumentMetadata])
async def list_documents(request: Request) -> list[DocumentMetadata]:
    store = _get_store(request)
    return await asyncio.to_thread(store.list_documents)


@router.post("/api/documents/upload", response_model=UploadResponse)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    force: bool = Query(default=False),
) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    store = _get_store(request)
    try:
        return await asyncio.to_thread(
            store.ingest_bytes,
            filename=file.filename,
            content=content,
            corpus_tag="user_upload",
            force=force,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/documents/load-benchmark-corpus", response_model=LoadCorpusResponse)
async def load_benchmark_corpus(
    request: Request,
    force: bool = Query(default=False),
) -> LoadCorpusResponse:
    store = _get_store(request)
    try:
        return await asyncio.to_thread(store.load_benchmark_corpus, force=force)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/api/documents/{doc_id}")
async def delete_document(request: Request, doc_id: str) -> dict[str, str | bool]:
    store = _get_store(request)
    deleted = await asyncio.to_thread(store.delete_document, doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {"deleted": True, "doc_id": doc_id}


@router.get("/api/documents/{doc_id}/chunks", response_model=DocumentChunksResponse)
async def get_document_chunks(
    request: Request,
    doc_id: str,
    strategy: ChunkingStrategy = Query(default="semantic"),
) -> DocumentChunksResponse:
    store = _get_store(request)
    doc = await asyncio.to_thread(store.get_document, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    chunks = await asyncio.to_thread(store.get_document_chunks, doc_id, strategy)
    return DocumentChunksResponse(document=doc, strategy=strategy, chunks=chunks)


@router.post("/api/explorer/compare-retrieval", response_model=RetrieverCompareResponse)
async def compare_retrieval(
    request: Request,
    body: RetrieverCompareRequest,
) -> RetrieverCompareResponse:
    retriever = _get_retriever(request)
    return await asyncio.to_thread(
        retriever.compare_retrievers,
        body.query,
        strategy=body.strategy,
        top_k=body.top_k,
    )
