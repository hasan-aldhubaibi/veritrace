"""End-to-end API smoke tests covering documents, explorer, sync query, and SSE streaming."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.evaluation.judge import _RawJudgeOutput
from app.main import create_app
from app.schemas.pipeline import ChunkGrade, QueryPlan, VerifiedClaim
from app.services.claim_auditor import _RawAuditOutput
from app.services.crag_grader import _CragGradesResponse, _RewrittenQueryResponse
from app.services.llm_client import GeminiClient, LLMCallMetrics


class DeterministicMockGemini(GeminiClient):
    """Test double exercising the full 7-stage pipeline including CRAG rewrite & Stage 7 self-correction."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.crag_calls = 0
        self.audit_calls = 0
        self.gen_calls = 0

    async def generate_structured(
        self,
        prompt: str,
        response_schema: type[Any],
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
    ) -> tuple[Any, LLMCallMetrics]:
        metrics = LLMCallMetrics(
            model=self.fast_model,
            prompt_tokens=120,
            completion_tokens=45,
            total_tokens=165,
            latency_ms=12.5,
        )
        if response_schema is QueryPlan:
            return (
                QueryPlan(
                    query_type="MULTI_HOP_REASONING",
                    reasoning="Combines QLoRA NF4 and Double Quantization metrics.",
                    sub_queries=[
                        "QLoRA 4-bit NormalFloat NF4",
                        "QLoRA Double Quantization bits per parameter savings",
                    ],
                ),
                metrics,
            )
        if response_schema is _CragGradesResponse:
            self.crag_calls += 1
            if self.crag_calls == 1:
                # Force CRAG sufficiency below 0.60 on pass 1 to verify rewrite loop
                grades = [
                    ChunkGrade(chunk_index=1, grade="RELEVANT", reason="Covers QLoRA NF4."),
                    ChunkGrade(chunk_index=2, grade="IRRELEVANT", reason="Off-topic."),
                    ChunkGrade(chunk_index=3, grade="IRRELEVANT", reason="Off-topic."),
                    ChunkGrade(chunk_index=4, grade="IRRELEVANT", reason="Off-topic."),
                    ChunkGrade(chunk_index=5, grade="IRRELEVANT", reason="Off-topic."),
                ]
            else:
                grades = [
                    ChunkGrade(chunk_index=1, grade="RELEVANT", reason="Direct QLoRA evidence."),
                    ChunkGrade(chunk_index=2, grade="RELEVANT", reason="Double quantization math."),
                    ChunkGrade(chunk_index=3, grade="RELEVANT", reason="LoRA context."),
                    ChunkGrade(chunk_index=4, grade="AMBIGUOUS", reason="Related PEFT context."),
                    ChunkGrade(chunk_index=5, grade="IRRELEVANT", reason="Other topic."),
                ]
            return _CragGradesResponse(grades=grades), metrics
        if response_schema is _RewrittenQueryResponse:
            return (
                _RewrittenQueryResponse(
                    rewritten_query="QLoRA NF4 Double Quantization 0.127 bits per parameter 65B model",
                    missing_aspects="Exact Double Quantization bits per parameter savings.",
                ),
                metrics,
            )
        if response_schema is _RawAuditOutput:
            self.audit_calls += 1
            if self.audit_calls == 1:
                # Initial audit detects 1 unsupported hallucinated claim -> triggers Stage 7
                return (
                    _RawAuditOutput(
                        is_abstention=False,
                        claims=[
                            VerifiedClaim(
                                claim_id=1,
                                claim_text="Double Quantization reduces metadata overhead to 0.127 bits/param.",
                                verdict="SUPPORTED",
                                confidence=0.97,
                                supporting_chunk_index=1,
                                supporting_quote="0.127 bits/param",
                                explanation="Explicitly stated in chunk [1].",
                            ),
                            VerifiedClaim(
                                claim_id=2,
                                claim_text="QLoRA requires a 128 GB GPU for a 65B model.",
                                verdict="UNSUPPORTED",
                                confidence=0.95,
                                supporting_chunk_index=None,
                                supporting_quote=None,
                                explanation="Contradicts source, which states a single 48 GB GPU.",
                            ),
                        ],
                    ),
                    metrics,
                )
            # Re-audit after Stage 7 confirms 0 hallucinations
            return (
                _RawAuditOutput(
                    is_abstention=False,
                    claims=[
                        VerifiedClaim(
                            claim_id=1,
                            claim_text="Double Quantization reduces metadata overhead to 0.127 bits/param.",
                            verdict="SUPPORTED",
                            confidence=0.98,
                            supporting_chunk_index=1,
                            supporting_quote="0.127 bits/param",
                            explanation="Explicitly stated in chunk [1].",
                        ),
                        VerifiedClaim(
                            claim_id=2,
                            claim_text="QLoRA fine-tunes a 65B model on a single 48 GB GPU.",
                            verdict="SUPPORTED",
                            confidence=0.99,
                            supporting_chunk_index=1,
                            supporting_quote="48 GB GPU",
                            explanation="Verified verbatim in chunk [1].",
                        ),
                    ],
                ),
                metrics,
            )
        if response_schema is _RawJudgeOutput:
            is_unans = "is_unanswerable: true" in prompt.lower()
            return (
                _RawJudgeOutput(
                    answer_accuracy="1.0",
                    accuracy_reasoning="Verified exact technical alignment in deterministic test double.",
                    abstention_detected=is_unans,
                    supported_claims=2 if not is_unans else 1,
                    partially_supported_claims=0,
                    unsupported_claims=0,
                ),
                metrics,
            )
        raise AssertionError(f"Unexpected schema requested: {response_schema}")

    async def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> tuple[str, LLMCallMetrics]:
        self.gen_calls += 1
        metrics = LLMCallMetrics(
            model=self.fast_model,
            prompt_tokens=240,
            completion_tokens=60,
            total_tokens=300,
            latency_ms=18.0,
        )
        if self.gen_calls == 1:
            return (
                "Double Quantization reduces metadata overhead to 0.127 bits/param [1]. "
                "QLoRA requires a 128 GB GPU for a 65B model [1].",
                metrics,
            )
        return (
            "Double Quantization reduces metadata overhead to 0.127 bits/param [1]. "
            "QLoRA fine-tunes a 65B model on a single 48 GB GPU [1].",
            metrics,
        )


def test_api_smoke_end_to_end(tmp_path: Path) -> None:
    test_settings = Settings(
        STORAGE_DIR=str(tmp_path / "storage"),
        EXPORTS_DIR=str(tmp_path / "exports"),
        GEMINI_API_KEY="test-key-placeholder-for-mock",
    )
    app = create_app(test_settings)

    with TestClient(app) as client:
        # Inject deterministic mock LLM so tests verify real retrieval + full 7-stage orchestration offline
        mock_llm = DeterministicMockGemini(test_settings)
        app.state.llm_client = mock_llm
        app.state.orchestrator.llm = mock_llm
        app.state.orchestrator.planner.llm = mock_llm
        app.state.orchestrator.crag.llm = mock_llm
        app.state.orchestrator.generator.llm = mock_llm
        app.state.orchestrator.auditor.llm = mock_llm

        # 1. Health endpoint
        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["models_loaded"] is True
        assert hdata["embedding_model"] == test_settings.embedding_model

        # 2. Load 5-doc benchmark corpus (idempotent)
        load_resp = client.post("/api/documents/load-benchmark-corpus")
        assert load_resp.status_code == 200
        ldata = load_resp.json()
        assert ldata["loaded_count"] == 5
        assert len(ldata["documents"]) == 5

        docs_resp = client.get("/api/documents")
        assert docs_resp.status_code == 200
        docs = docs_resp.json()
        assert len(docs) == 5

        # 3. Inspect chunks (semantic vs fixed)
        first_doc_id = docs[0]["doc_id"]
        sem_resp = client.get(f"/api/documents/{first_doc_id}/chunks?strategy=semantic")
        fix_resp = client.get(f"/api/documents/{first_doc_id}/chunks?strategy=fixed")
        assert sem_resp.status_code == 200 and len(sem_resp.json()["chunks"]) >= 3
        assert fix_resp.status_code == 200 and len(fix_resp.json()["chunks"]) >= 3

        # 4. Upload custom markdown doc & delete it
        upload_resp = client.post(
            "/api/documents/upload",
            files={"file": ("custom_note.md", b"# Custom Note\n\n## Test\nHello VeriTrace.", "text/markdown")},
        )
        assert upload_resp.status_code == 200
        custom_id = upload_resp.json()["document"]["doc_id"]
        del_resp = client.delete(f"/api/documents/{custom_id}")
        assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True

        # 5. Side-by-side retriever comparison
        cmp_resp = client.post(
            "/api/explorer/compare-retrieval",
            json={"query": "QLoRA NF4 double quantization 0.127", "strategy": "semantic", "top_k": 5},
        )
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.json()
        assert len(cmp_data["dense_only"]) == 5
        assert len(cmp_data["bm25_only"]) >= 1
        assert len(cmp_data["hybrid_reranked"]) == 5
        assert cmp_data["hybrid_reranked"][0]["chunk"]["filename"] == "03_llm_alignment_and_finetuning.md"

        # 6. Full 7-stage SSE stream verifying CRAG rewrite + Stage 7 self-correction
        with client.stream(
            "POST",
            "/api/query/stream",
            json={"query": "How much metadata overhead does QLoRA Double Quantization save?"},
        ) as stream_resp:
            assert stream_resp.status_code == 200
            events = []
            for raw_line in stream_resp.iter_lines():
                if raw_line.startswith("data: "):
                    events.append(json.loads(raw_line[len("data: "):]))

        event_types = [e["type"] for e in events]
        assert "stage_start" in event_types
        assert "stage_complete" in event_types
        assert "crag_rewrite" in event_types
        assert "self_correction_triggered" in event_types
        assert event_types[-1] == "final_response"

        final_payload = events[-1]["response"]
        assert final_payload["crag_evaluation"]["triggered_rewrite"] is True
        assert final_payload["self_correction"]["triggered"] is True
        assert final_payload["initial_audit"]["hallucination_rate"] == pytest.approx(0.5)
        assert final_payload["final_audit"]["hallucination_rate"] == pytest.approx(0.0)
        assert final_payload["final_audit"]["faithfulness_score"] == pytest.approx(1.0)
        assert final_payload["token_usage"]["total_tokens"] > 0

        # 7. Evaluation dataset, SSE ablation stream, SQLite cache hit, and ZIP bundle export
        ds_resp = client.get("/api/eval/dataset")
        assert ds_resp.status_code == 200
        assert ds_resp.json()["total"] == 25

        with client.stream(
            "POST",
            "/api/eval/run/stream",
            json={"configs": ["plain_llm", "naive_rag", "veritrace_full"], "max_questions": 2, "use_cache": True},
        ) as eval_stream:
            assert eval_stream.status_code == 200
            eval_events = [
                json.loads(line[len("data: "):])
                for line in eval_stream.iter_lines()
                if line.startswith("data: ")
            ]
        assert any(e["type"] == "eval_start" for e in eval_events)
        assert eval_events[-1]["type"] == "eval_complete"
        assert len(eval_events[-1]["report"]["summaries"]) == 3

        # Re-run with cache=True and confirm SQLite disk cache hits
        with client.stream(
            "POST",
            "/api/eval/run/stream",
            json={"configs": ["plain_llm", "veritrace_full"], "max_questions": 2, "use_cache": True},
        ) as eval_stream2:
            assert eval_stream2.status_code == 200
            eval_events2 = [
                json.loads(line[len("data: "):])
                for line in eval_stream2.iter_lines()
                if line.startswith("data: ")
            ]
        q_completes = [e for e in eval_events2 if e["type"] == "question_complete"]
        assert len(q_completes) == 4
        assert all(e["from_cache"] is True for e in q_completes)

        latest_resp = client.get("/api/eval/latest")
        assert latest_resp.status_code == 200
        assert latest_resp.json()["has_report"] is True

        export_resp = client.post("/api/eval/export-report")
        assert export_resp.status_code == 200
        assert export_resp.headers["content-type"] == "application/zip"
        assert len(export_resp.content) > 5000
