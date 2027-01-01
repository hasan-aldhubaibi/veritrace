"""Persistent dual-strategy document store: SQLite metadata + ChromaDB + BM25Okapi."""

from __future__ import annotations

import hashlib
import logging
import pickle
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.config import Settings, get_settings
from app.schemas.documents import (
    Chunk,
    ChunkingStrategy,
    DocumentMetadata,
    LoadCorpusResponse,
    UploadResponse,
)
from app.services.chunker import (
    chunk_fixed,
    chunk_semantic,
    parse_document_bytes,
    tokenize_technical,
)

logger = logging.getLogger(__name__)

# Official BGE v1.5 asymmetric query retrieval instruction
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _select_safe_device(preference: str) -> str:
    """Choose CUDA only when available and sufficient free VRAM exists; default cleanly to CPU."""
    if preference == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024**3)
        total_gb = total_bytes / (1024**3)
        # Keep generous headroom on 4GB laptops so embeddings + reranker never OOM
        if preference == "cuda" or free_gb >= 1.2:
            logger.info(
                "Using CUDA device (free=%.2f GiB / total=%.2f GiB)", free_gb, total_gb
            )
            return "cuda"
        logger.info(
            "Low free GPU VRAM (%.2f GiB free); falling back safely to CPU.", free_gb
        )
        return "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


class LocalModelManager:
    """Hardware-conscious loader for BGE-small embeddings and MiniLM cross-encoder."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.device: str = "cpu"
        self._embedder: SentenceTransformer | None = None
        self._finetuned_embedder: SentenceTransformer | None = None
        self._finetuned_loaded_path: Path | None = None
        self._reranker: CrossEncoder | None = None
        self._lock = threading.Lock()
        self.loaded: bool = False

    def resolve_finetuned_embedder_dir(self) -> Path | None:
        primary = self.settings.finetuned_embedder_dir
        if (primary / "modules.json").exists():
            return primary
        fallback = self.settings.default_models_dir / "veritrace-bge-finetuned"
        if (fallback / "modules.json").exists():
            return fallback
        return None

    @property
    def has_finetuned_embedder(self) -> bool:
        return self.resolve_finetuned_embedder_dir() is not None

    def load_finetuned_embedder(self, force: bool = False) -> SentenceTransformer | None:
        model_dir = self.resolve_finetuned_embedder_dir()
        if model_dir is None:
            return None
        with self._lock:
            if not force and self._finetuned_embedder is not None and self._finetuned_loaded_path == model_dir:
                return self._finetuned_embedder
            target_device = "cpu"
            if self.settings.device_preference != "cpu" and torch.cuda.is_available():
                try:
                    free_bytes, _ = torch.cuda.mem_get_info()
                    if free_bytes / (1024**3) >= 0.4:
                        target_device = "cuda"
                except Exception:  # noqa: BLE001
                    target_device = "cpu"
            logger.info("Loading fine-tuned BGE-small embedder from %s on %s", model_dir, target_device)
            try:
                ft_model = SentenceTransformer(str(model_dir), device=target_device, local_files_only=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                ft_model = SentenceTransformer(str(model_dir), device="cpu", local_files_only=True)
            self._finetuned_embedder = ft_model
            self._finetuned_loaded_path = model_dir
            return ft_model

    def embed_passages_finetuned(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        ft_model = self.load_finetuned_embedder()
        if ft_model is None:
            return self.embed_passages(texts)
        with torch.inference_mode():
            vectors = ft_model.encode(
                texts,
                batch_size=self.settings.embedding_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query_finetuned(self, query: str) -> list[float]:
        ft_model = self.load_finetuned_embedder()
        if ft_model is None:
            return self.embed_query(query)
        prefixed = f"{BGE_QUERY_PREFIX}{query.strip()}"
        with torch.inference_mode():
            vector = ft_model.encode(
                [prefixed],
                batch_size=1,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )[0]
        return np.asarray(vector, dtype=np.float32).tolist()

    def reload_finetuned_embedder(self) -> bool:
        return self.load_finetuned_embedder(force=True) is not None

    def load_models(self) -> None:
        """Load embedding and cross-encoder models once into memory."""
        with self._lock:
            if self.loaded:
                return
            self.device = _select_safe_device(self.settings.device_preference)
            logger.info(
                "Loading local models on device=%s: embedder=%s, reranker=%s",
                self.device,
                self.settings.embedding_model,
                self.settings.reranker_model,
            )
            try:
                self._embedder = SentenceTransformer(
                    self.settings.embedding_model,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception:  # noqa: BLE001
                self._embedder = SentenceTransformer(
                    self.settings.embedding_model,
                    device=self.device,
                )
            reranker_device = self.device
            if reranker_device == "cuda":
                try:
                    free_bytes, _ = torch.cuda.mem_get_info()
                    if free_bytes / (1024**3) < 0.6:
                        logger.warning(
                            "Tight GPU VRAM after loading embedder (%.2f GiB free); loading reranker on CPU.",
                            free_bytes / (1024**3),
                        )
                        reranker_device = "cpu"
                except Exception:  # noqa: BLE001
                    reranker_device = "cpu"

            def _load_reranker(target_device: str) -> CrossEncoder:
                try:
                    return CrossEncoder(
                        self.settings.reranker_model,
                        device=target_device,
                        max_length=512,
                        local_files_only=True,
                    )
                except Exception:  # noqa: BLE001
                    return CrossEncoder(
                        self.settings.reranker_model,
                        device=target_device,
                        max_length=512,
                    )

            try:
                self._reranker = _load_reranker(reranker_device)
            except torch.cuda.OutOfMemoryError:
                logger.warning(
                    "CUDA OOM loading reranker %s; clearing cache and falling back to CPU.",
                    self.settings.reranker_model,
                )
                torch.cuda.empty_cache()
                self._reranker = _load_reranker("cpu")
            self.loaded = True
            logger.info("Local retrieval models loaded cleanly on %s.", self.device)

    @property
    def embedder(self) -> SentenceTransformer:
        if not self.loaded:
            self.load_models()
        assert self._embedder is not None
        return self._embedder

    @property
    def reranker(self) -> CrossEncoder:
        if not self.loaded:
            self.load_models()
        assert self._reranker is not None
        return self._reranker

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Encode document passages into L2-normalized dense embeddings."""
        if not texts:
            return []
        with torch.inference_mode():
            vectors = self.embedder.encode(
                texts,
                batch_size=self.settings.embedding_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, query: str) -> list[float]:
        """Encode retrieval query using BGE's recommended passage-search instruction prefix."""
        prefixed = f"{BGE_QUERY_PREFIX}{query.strip()}"
        with torch.inference_mode():
            vector = self.embedder.encode(
                [prefixed],
                batch_size=1,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )[0]
        return np.asarray(vector, dtype=np.float32).tolist()

    def embed_texts_symmetric(self, texts: list[str]) -> np.ndarray:
        """Encode texts without retrieval prefix for symmetric semantic similarity."""
        if not texts:
            dim = self.embedder.get_sentence_embedding_dimension() or 768
            return np.zeros((0, dim), dtype=np.float32)
        with torch.inference_mode():
            vectors = self.embedder.encode(
                texts,
                batch_size=self.settings.embedding_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return np.asarray(vectors, dtype=np.float32)

    def rerank_logits(self, query: str, passages: list[str]) -> list[float]:
        """Score (query, passage) pairs with the Cross-Encoder using bounded batches."""
        if not passages:
            return []
        pairs = [(query, p) for p in passages]
        with torch.inference_mode():
            raw = self.reranker.predict(
                pairs,
                batch_size=self.settings.reranker_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return [float(x) for x in np.asarray(raw, dtype=np.float32).reshape(-1)]


class DocumentStore:
    """Manages ingestion, SQLite registry, ChromaDB vector indices, and BM25 persistence."""

    def __init__(
        self,
        settings: Settings | None = None,
        model_manager: LocalModelManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.models = model_manager or LocalModelManager(self.settings)
        self._lock = threading.RLock()

        # Persistent ChromaDB client with cosine similarity spaces
        self._chroma = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
        self._collections: dict[ChunkingStrategy, Any] = {
            "semantic": self._chroma.get_or_create_collection(
                name="veritrace_semantic",
                metadata={"hnsw:space": "cosine"},
            ),
            "fixed": self._chroma.get_or_create_collection(
                name="veritrace_fixed",
                metadata={"hnsw:space": "cosine"},
            ),
        }
        self._finetuned_collection: Any = self._chroma.get_or_create_collection(
            name="veritrace_semantic_finetuned",
            metadata={"hnsw:space": "cosine"},
        )

        self._bm25_indices: dict[ChunkingStrategy, dict[str, Any]] = {}
        self._init_sqlite()
        self._load_bm25_from_disk()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.settings.registry_db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    semantic_chunk_count INTEGER NOT NULL,
                    fixed_chunk_count INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    corpus_tag TEXT NOT NULL,
                    sha256 TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER,
                    section_heading TEXT NOT NULL,
                    text TEXT NOT NULL,
                    context_text TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    char_count INTEGER NOT NULL,
                    token_estimate INTEGER NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_strategy
                ON chunks (doc_id, strategy, chunk_index);

                CREATE INDEX IF NOT EXISTS idx_chunks_strategy
                ON chunks (strategy);
                """
            )

    def _bm25_path(self, strategy: ChunkingStrategy) -> Path:
        return self.settings.bm25_dir / f"bm25_{strategy}.pkl"

    def _load_bm25_from_disk(self) -> None:
        for strategy in ("semantic", "fixed"):
            path = self._bm25_path(strategy)  # type: ignore[arg-type]
            if path.exists():
                try:
                    with path.open("rb") as f:
                        self._bm25_indices[strategy] = pickle.load(f)  # type: ignore[index]
                    continue
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to load BM25 cache %s (%s); rebuilding.", path, exc)
            self._rebuild_bm25(strategy)  # type: ignore[arg-type]

    def _rebuild_bm25(self, strategy: ChunkingStrategy) -> None:
        """Rebuild and persist BM25Okapi index cleanly from SQLite chunk records."""
        chunks = self.get_all_chunks(strategy)
        chunk_ids = [c.chunk_id for c in chunks]
        tokenized = [tokenize_technical(c.context_text) for c in chunks]
        bm25 = BM25Okapi(tokenized) if tokenized else None
        payload = {
            "chunk_ids": chunk_ids,
            "tokenized_corpus": tokenized,
            "bm25": bm25,
        }
        self._bm25_indices[strategy] = payload
        path = self._bm25_path(strategy)
        with path.open("wb") as f:
            pickle.dump(payload, f)

    def get_collection(self, strategy: ChunkingStrategy) -> Any:
        return self._collections[strategy]

    def get_finetuned_collection(self) -> Any:
        return self._finetuned_collection

    def ensure_finetuned_collection_indexed(self, force_rebuild: bool = False) -> int:
        """Lazily index all semantic chunks into `veritrace_semantic_finetuned` using trained BGE-small."""
        if not self.models.has_finetuned_embedder:
            return 0
        with self._lock:
            chunks = self.get_all_chunks("semantic")
            if not chunks:
                return 0
            if force_rebuild:
                try:
                    self._chroma.delete_collection("veritrace_semantic_finetuned")
                except Exception:  # noqa: BLE001
                    pass
                self._finetuned_collection = self._chroma.get_or_create_collection(
                    name="veritrace_semantic_finetuned",
                    metadata={"hnsw:space": "cosine"},
                )

            existing_ids: set[str] = set()
            if self._finetuned_collection.count() > 0:
                existing_data = self._finetuned_collection.get(include=[])
                existing_ids = set(existing_data.get("ids") or [])

            chunk_id_set = {c.chunk_id for c in chunks}
            stale_ids = list(existing_ids - chunk_id_set)
            if stale_ids:
                self._finetuned_collection.delete(ids=stale_ids)

            missing = [c for c in chunks if c.chunk_id not in existing_ids]
            if missing:
                embeddings = self.models.embed_passages_finetuned([c.context_text for c in missing])
                self._finetuned_collection.upsert(
                    ids=[c.chunk_id for c in missing],
                    embeddings=embeddings,
                    documents=[c.context_text for c in missing],
                    metadatas=[
                        {
                            "doc_id": c.doc_id,
                            "filename": c.filename,
                            "title": c.title,
                            "section_heading": c.section_heading,
                            "page_number": c.page_number if c.page_number is not None else -1,
                            "chunk_index": c.chunk_index,
                            "strategy": c.strategy,
                        }
                        for c in missing
                    ],
                )
            return int(self._finetuned_collection.count())

    def get_bm25_index(self, strategy: ChunkingStrategy) -> dict[str, Any]:
        return self._bm25_indices.get(strategy, {"chunk_ids": [], "bm25": None})

    def _row_to_doc(self, row: sqlite3.Row) -> DocumentMetadata:
        return DocumentMetadata(
            doc_id=row["doc_id"],
            filename=row["filename"],
            title=row["title"],
            file_type=row["file_type"],
            size_bytes=row["size_bytes"],
            semantic_chunk_count=row["semantic_chunk_count"],
            fixed_chunk_count=row["fixed_chunk_count"],
            page_count=row["page_count"],
            uploaded_at=row["uploaded_at"],
            corpus_tag=row["corpus_tag"],
            sha256=row["sha256"],
        )

    def _row_to_chunk(self, row: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            filename=row["filename"],
            title=row["title"],
            strategy=row["strategy"],
            chunk_index=row["chunk_index"],
            page_number=row["page_number"],
            section_heading=row["section_heading"],
            text=row["text"],
            context_text=row["context_text"],
            word_count=row["word_count"],
            char_count=row["char_count"],
            token_estimate=row["token_estimate"],
        )

    def list_documents(self) -> list[DocumentMetadata]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY filename ASC"
            ).fetchall()
        return [self._row_to_doc(r) for r in rows]

    def get_document(self, doc_id: str) -> DocumentMetadata | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return self._row_to_doc(row) if row else None

    def find_by_filename_or_hash(self, filename: str, sha256: str) -> DocumentMetadata | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE filename = ? OR sha256 = ? LIMIT 1",
                (filename, sha256),
            ).fetchone()
        return self._row_to_doc(row) if row else None

    def get_document_chunks(
        self, doc_id: str, strategy: ChunkingStrategy = "semantic"
    ) -> list[Chunk]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chunks
                WHERE doc_id = ? AND strategy = ?
                ORDER BY chunk_index ASC
                """,
                (doc_id, strategy),
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_all_chunks(self, strategy: ChunkingStrategy = "semantic") -> list[Chunk]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chunks
                WHERE strategy = ?
                ORDER BY filename ASC, chunk_index ASC
                """,
                (strategy,),
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
        return {row["chunk_id"]: self._row_to_chunk(row) for row in rows}

    def ingest_bytes(
        self,
        *,
        filename: str,
        content: bytes,
        corpus_tag: str = "user_upload",
        force: bool = False,
    ) -> UploadResponse:
        """Parse, dual-chunk, embed, and persist a document into SQLite, ChromaDB, and BM25."""
        with self._lock:
            sha256 = hashlib.sha256(content).hexdigest()
            existing = self.find_by_filename_or_hash(filename, sha256)
            if existing is not None:
                if not force:
                    preview = self.get_document_chunks(existing.doc_id, "semantic")[:5]
                    return UploadResponse(
                        document=existing,
                        preview_chunks=preview,
                        skipped=True,
                        message=f"'{filename}' is already indexed (skipped duplicate).",
                    )
                self.delete_document(existing.doc_id)

            parsed = parse_document_bytes(filename, content)
            if not parsed.full_text.strip():
                raise ValueError(f"File '{filename}' contains no extractable text.")

            doc_id = f"doc_{uuid.uuid4().hex[:12]}"
            semantic_chunks = chunk_semantic(parsed, doc_id=doc_id, filename=filename)
            fixed_chunks = chunk_fixed(parsed, doc_id=doc_id, filename=filename)

            doc_meta = DocumentMetadata(
                doc_id=doc_id,
                filename=filename,
                title=parsed.title,
                file_type=parsed.file_type,
                size_bytes=len(content),
                semantic_chunk_count=len(semantic_chunks),
                fixed_chunk_count=len(fixed_chunks),
                page_count=parsed.page_count,
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                corpus_tag=corpus_tag,
                sha256=sha256,
            )

            # Compute dense embeddings for both strategies
            for strategy, chunks in (("semantic", semantic_chunks), ("fixed", fixed_chunks)):
                if not chunks:
                    continue
                embeddings = self.models.embed_passages([c.context_text for c in chunks])
                collection = self._collections[strategy]  # type: ignore[index]
                collection.upsert(
                    ids=[c.chunk_id for c in chunks],
                    embeddings=embeddings,
                    documents=[c.context_text for c in chunks],
                    metadatas=[
                        {
                            "doc_id": c.doc_id,
                            "filename": c.filename,
                            "title": c.title,
                            "section_heading": c.section_heading,
                            "page_number": c.page_number if c.page_number is not None else -1,
                            "chunk_index": c.chunk_index,
                            "strategy": c.strategy,
                        }
                        for c in chunks
                    ],
                )

            # Persist document and chunks in SQLite
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, filename, title, file_type, size_bytes,
                        semantic_chunk_count, fixed_chunk_count, page_count,
                        uploaded_at, corpus_tag, sha256
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_meta.doc_id,
                        doc_meta.filename,
                        doc_meta.title,
                        doc_meta.file_type,
                        doc_meta.size_bytes,
                        doc_meta.semantic_chunk_count,
                        doc_meta.fixed_chunk_count,
                        doc_meta.page_count,
                        doc_meta.uploaded_at,
                        doc_meta.corpus_tag,
                        doc_meta.sha256,
                    ),
                )
                all_chunks = semantic_chunks + fixed_chunks
                conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, filename, title, strategy, chunk_index,
                        page_number, section_heading, text, context_text,
                        word_count, char_count, token_estimate
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            c.chunk_id,
                            c.doc_id,
                            c.filename,
                            c.title,
                            c.strategy,
                            c.chunk_index,
                            c.page_number,
                            c.section_heading,
                            c.text,
                            c.context_text,
                            c.word_count,
                            c.char_count,
                            c.token_estimate,
                        )
                        for c in all_chunks
                    ],
                )

            # Rebuild and persist BM25 indices for both strategies
            self._rebuild_bm25("semantic")
            self._rebuild_bm25("fixed")

            # Also keep fine-tuned semantic collection synced if trained weights exist
            if semantic_chunks and self.models.has_finetuned_embedder:
                try:
                    ft_embeddings = self.models.embed_passages_finetuned(
                        [c.context_text for c in semantic_chunks]
                    )
                    self._finetuned_collection.upsert(
                        ids=[c.chunk_id for c in semantic_chunks],
                        embeddings=ft_embeddings,
                        documents=[c.context_text for c in semantic_chunks],
                        metadatas=[
                            {
                                "doc_id": c.doc_id,
                                "filename": c.filename,
                                "title": c.title,
                                "section_heading": c.section_heading,
                                "page_number": c.page_number if c.page_number is not None else -1,
                                "chunk_index": c.chunk_index,
                                "strategy": c.strategy,
                            }
                            for c in semantic_chunks
                        ],
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Skipped syncing fine-tuned collection on ingest: %s", exc)

            return UploadResponse(
                document=doc_meta,
                preview_chunks=semantic_chunks[:5],
                skipped=False,
                message=(
                    f"Indexed '{filename}' into {len(semantic_chunks)} semantic chunks "
                    f"and {len(fixed_chunks)} fixed chunks."
                ),
            )

    def delete_document(self, doc_id: str) -> bool:
        """Remove document and all its chunks from SQLite, ChromaDB, and BM25."""
        with self._lock:
            existing = self.get_document(doc_id)
            if existing is None:
                return False

            for strategy in ("semantic", "fixed"):
                chunks = self.get_document_chunks(doc_id, strategy)  # type: ignore[arg-type]
                if chunks:
                    collection = self._collections[strategy]  # type: ignore[index]
                    collection.delete(ids=[c.chunk_id for c in chunks])
                    if strategy == "semantic" and self._finetuned_collection.count() > 0:
                        try:
                            self._finetuned_collection.delete(ids=[c.chunk_id for c in chunks])
                        except Exception:  # noqa: BLE001
                            pass

            with self._connect() as conn:
                conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

            self._rebuild_bm25("semantic")
            self._rebuild_bm25("fixed")
            return True

    def load_benchmark_corpus(self, force: bool = False) -> LoadCorpusResponse:
        """Idempotently ingest all curated Markdown academic documents from data/corpus/."""
        corpus_dir = self.settings.corpus_dir
        if not corpus_dir.exists():
            raise FileNotFoundError(f"Benchmark corpus directory not found: {corpus_dir}")

        files = sorted(
            p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
        )
        loaded_count = 0
        skipped_count = 0
        docs: list[DocumentMetadata] = []

        for file_path in files:
            resp = self.ingest_bytes(
                filename=file_path.name,
                content=file_path.read_bytes(),
                corpus_tag="benchmark",
                force=force,
            )
            docs.append(resp.document)
            if resp.skipped:
                skipped_count += 1
            else:
                loaded_count += 1

        return LoadCorpusResponse(
            loaded_count=loaded_count,
            skipped_count=skipped_count,
            documents=docs,
            message=(
                f"Benchmark corpus ready: {loaded_count} loaded, {skipped_count} already indexed "
                f"({len(docs)} total documents)."
            ),
        )
