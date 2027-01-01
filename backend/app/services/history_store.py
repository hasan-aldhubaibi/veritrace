"""SQLite session history store for VeriTrace v2.0 Query Workbench recent runs."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas.pipeline import QueryResponse


class HistoryStore:
    """Persists completed Workbench query executions in `storage/history.db`."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_history (
                    history_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    embedding_source TEXT NOT NULL,
                    auditor_mode TEXT NOT NULL,
                    grounding_mode TEXT NOT NULL,
                    faithfulness_score REAL,
                    hallucination_rate REAL,
                    cohens_kappa REAL,
                    total_latency_ms REAL NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    is_abstention INTEGER NOT NULL,
                    outside_knowledge_base INTEGER NOT NULL,
                    response_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_history_created ON query_history (created_at DESC)"
            )

    def save(self, response: QueryResponse) -> str:
        history_id = f"run_{uuid.uuid4().hex[:10]}"
        response_copy = response.model_copy(update={"history_id": history_id})
        audit = response_copy.final_audit
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_history (
                    history_id, created_at, query, mode, embedding_source,
                    auditor_mode, grounding_mode, faithfulness_score,
                    hallucination_rate, cohens_kappa, total_latency_ms,
                    total_tokens, is_abstention, outside_knowledge_base, response_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    history_id,
                    now,
                    response_copy.query,
                    response_copy.config.mode,
                    response_copy.config.embedding_source,
                    response_copy.config.auditor_mode,
                    response_copy.config.grounding_mode,
                    audit.faithfulness_score if audit else None,
                    audit.hallucination_rate if audit else None,
                    audit.cohens_kappa if audit else None,
                    response_copy.total_latency_ms,
                    response_copy.token_usage.total_tokens,
                    1 if response_copy.is_abstention else 0,
                    1 if response_copy.outside_knowledge_base else 0,
                    response_copy.model_dump_json(),
                ),
            )
        return history_id

    def list_recent(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT history_id, created_at, query, mode, embedding_source,
                       auditor_mode, grounding_mode, faithfulness_score,
                       hallucination_rate, cohens_kappa, total_latency_ms,
                       total_tokens, is_abstention, outside_knowledge_base
                FROM query_history
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (max(1, min(200, limit)),),
            ).fetchall()
        return [
            {
                "history_id": r["history_id"],
                "created_at": r["created_at"],
                "query": r["query"],
                "mode": r["mode"],
                "embedding_source": r["embedding_source"],
                "auditor_mode": r["auditor_mode"],
                "grounding_mode": r["grounding_mode"],
                "faithfulness_score": r["faithfulness_score"],
                "hallucination_rate": r["hallucination_rate"],
                "cohens_kappa": r["cohens_kappa"],
                "total_latency_ms": r["total_latency_ms"],
                "total_tokens": r["total_tokens"],
                "is_abstention": bool(r["is_abstention"]),
                "outside_knowledge_base": bool(r["outside_knowledge_base"]),
            }
            for r in rows
        ]

    def get(self, history_id: str) -> QueryResponse | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM query_history WHERE history_id = ?",
                (history_id,),
            ).fetchone()
        if row is None:
            return None
        return QueryResponse.model_validate_json(row["response_json"])

    def delete(self, history_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM query_history WHERE history_id = ?", (history_id,))
            return cur.rowcount > 0

    def clear(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM query_history")
            return cur.rowcount
