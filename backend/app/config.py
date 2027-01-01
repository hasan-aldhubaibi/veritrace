"""Application configuration via Pydantic BaseSettings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve repository root (`veritrace/`) reliably from `backend/app/config.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Typed environment-backed configuration for VeriTrace."""

    model_config = SettingsConfigDict(
        env_file=(str(ENV_FILE), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Gemini API
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_fast_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_FAST_MODEL")
    gemini_strong_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_STRONG_MODEL")

    # Local retrieval & reranking models
    embedding_model: str = Field(default="BAAI/bge-base-en-v1.5", alias="EMBEDDING_MODEL")
    reranker_model: str = Field(
        default="BAAI/bge-reranker-base", alias="RERANKER_MODEL"
    )
    device_preference: Literal["auto", "cpu", "cuda"] = Field(
        default="auto", alias="DEVICE_PREFERENCE"
    )
    embedding_batch_size: int = Field(default=16, alias="EMBEDDING_BATCH_SIZE")
    reranker_batch_size: int = Field(default=8, alias="RERANKER_BATCH_SIZE")

    # Agentic pipeline defaults
    crag_threshold: float = Field(default=0.60, alias="CRAG_THRESHOLD")
    hallucination_threshold: float = Field(default=0.15, alias="HALLUCINATION_THRESHOLD")
    max_crag_retries: int = Field(default=1, alias="MAX_CRAG_RETRIES")

    # Rate-limit resilience & concurrency
    max_concurrency: int = Field(default=2, alias="MAX_CONCURRENCY")
    llm_max_retries: int = Field(default=5, alias="LLM_MAX_RETRIES")
    llm_retry_base_delay: float = Field(default=1.5, alias="LLM_RETRY_BASE_DELAY")

    # Paths
    storage_dir: str = Field(default="./storage", alias="STORAGE_DIR")
    data_dir: str = Field(default="./data", alias="DATA_DIR")
    exports_dir: str = Field(default="./exports/report_bundle", alias="EXPORTS_DIR")

    # Server
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173", alias="CORS_ORIGINS"
    )
    backend_host: str = Field(default="0.0.0.0", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT")

    def _resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return (PROJECT_ROOT / path).resolve()

    @property
    def resolved_storage_dir(self) -> Path:
        return self._resolve_path(self.storage_dir)

    @property
    def chroma_dir(self) -> Path:
        return self.resolved_storage_dir / "chroma"

    @property
    def bm25_dir(self) -> Path:
        return self.resolved_storage_dir / "bm25"

    @property
    def registry_db_path(self) -> Path:
        return self.resolved_storage_dir / "documents.db"

    @property
    def eval_cache_db_path(self) -> Path:
        return self.resolved_storage_dir / "eval_cache.db"

    @property
    def eval_runs_dir(self) -> Path:
        return self.resolved_storage_dir / "eval_runs"

    @property
    def training_data_dir(self) -> Path:
        return self.resolved_storage_dir / "training_data"

    @property
    def models_dir(self) -> Path:
        return self.resolved_storage_dir / "models"

    @property
    def finetuned_embedder_dir(self) -> Path:
        return self.models_dir / "veritrace-bge-finetuned"

    @property
    def nli_model_dir(self) -> Path:
        return self.models_dir / "veritrace-nli-auditor"

    @property
    def history_db_path(self) -> Path:
        return self.resolved_storage_dir / "history.db"

    @property
    def knowledge_graph_path(self) -> Path:
        return self.resolved_storage_dir / "knowledge_graph.json"

    @property
    def default_models_dir(self) -> Path:
        return PROJECT_ROOT / "storage" / "models"

    @property
    def resolved_data_dir(self) -> Path:
        return self._resolve_path(self.data_dir)

    @property
    def corpus_dir(self) -> Path:
        return self.resolved_data_dir / "corpus"

    @property
    def benchmark_dataset_path(self) -> Path:
        return self.resolved_data_dir / "benchmark" / "eval_dataset.json"

    @property
    def resolved_exports_dir(self) -> Path:
        return self._resolve_path(self.exports_dir)

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def has_api_key(self) -> bool:
        key = self.gemini_api_key.strip()
        return bool(key and key not in {"your_gemini_api_key_here", "your_real_gemini_api_key"})

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.resolved_storage_dir,
            self.chroma_dir,
            self.bm25_dir,
            self.eval_runs_dir,
            self.training_data_dir,
            self.models_dir,
            self.resolved_exports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
