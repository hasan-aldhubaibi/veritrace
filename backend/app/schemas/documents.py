"""Schemas for documents, chunks, and retrieval inspection."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ChunkingStrategy = Literal["semantic", "fixed"]
FileType = Literal["pdf", "md", "txt"]
CragGradeLabel = Literal["RELEVANT", "AMBIGUOUS", "IRRELEVANT"]


class Chunk(BaseModel):
    """A single indexed text chunk with structural provenance."""

    chunk_id: str
    doc_id: str
    filename: str
    title: str
    strategy: ChunkingStrategy
    chunk_index: int
    page_number: int | None = None
    section_heading: str = "General"
    text: str
    context_text: str
    word_count: int
    char_count: int
    token_estimate: int


class DocumentMetadata(BaseModel):
    """Metadata stored for each ingested document."""

    doc_id: str
    filename: str
    title: str
    file_type: FileType
    size_bytes: int
    semantic_chunk_count: int
    fixed_chunk_count: int
    page_count: int = 1
    uploaded_at: str
    corpus_tag: str = "user_upload"
    sha256: str


class UploadResponse(BaseModel):
    """API response returned after uploading and indexing a document."""

    document: DocumentMetadata
    preview_chunks: list[Chunk] = Field(default_factory=list)
    skipped: bool = False
    message: str


class LoadCorpusResponse(BaseModel):
    """API response returned after loading the built-in academic corpus."""

    loaded_count: int
    skipped_count: int
    documents: list[DocumentMetadata] = Field(default_factory=list)
    message: str


class DocumentChunksResponse(BaseModel):
    """Chunk inspection payload for the Retrieval Explorer."""

    document: DocumentMetadata
    strategy: ChunkingStrategy
    chunks: list[Chunk] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    """Retrieved candidate chunk enriched with all stage scores for glass-box UI."""

    chunk_id: str
    doc_id: str
    filename: str
    title: str
    section_heading: str = "General"
    page_number: int | None = None
    chunk_index: int = 0
    text: str
    rank: int
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rrf_rank: int | None = None
    rerank_score: float | None = None
    crag_grade: CragGradeLabel | None = None
    crag_reason: str | None = None
    matched_sub_queries: list[str] = Field(default_factory=list)


class RetrieverCompareRequest(BaseModel):
    """Request for side-by-side Dense vs BM25 vs Hybrid+Rerank comparison."""

    query: str = Field(..., min_length=1, max_length=1000)
    strategy: ChunkingStrategy = "semantic"
    top_k: int = Field(default=8, ge=1, le=20)


class RetrieverCompareEntry(BaseModel):
    """Ranked chunk entry with rank-shift deltas relative to single-signal baselines."""

    chunk: RetrievedChunk
    rank_shift_vs_dense: int | None = None
    rank_shift_vs_bm25: int | None = None


class RetrieverCompareResponse(BaseModel):
    """Side-by-side comparison of retrieval strategies for a single query."""

    query: str
    strategy: ChunkingStrategy
    dense_only: list[RetrieverCompareEntry] = Field(default_factory=list)
    finetuned_dense: list[RetrieverCompareEntry] = Field(default_factory=list)
    finetuned_available: bool = False
    bm25_only: list[RetrieverCompareEntry] = Field(default_factory=list)
    hybrid_rrf: list[RetrieverCompareEntry] = Field(default_factory=list)
    hybrid_reranked: list[RetrieverCompareEntry] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
