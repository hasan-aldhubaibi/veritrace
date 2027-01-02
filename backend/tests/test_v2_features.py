"""Tests for VeriTrace v2.0: zero-leakage datasets, Cohen's Kappa, Local NLI, History, Knowledge Graph."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config import get_settings
from app.schemas.evaluation import BenchmarkQuestion
from app.schemas.pipeline import PipelineConfig, QueryResponse, TokenUsage
from app.services.claim_auditor import compute_cohens_kappa
from app.services.history_store import HistoryStore
from app.services.local_nli import LocalNliVerifier, extract_evidence_window
from app.training.dataset_builder import build_training_datasets, is_leaked_against_eval


def test_zero_leakage_against_benchmark_dataset() -> None:
    """Confirm zero exact/fuzzy overlap between all 25 eval questions and v2.0 training datasets."""
    settings = get_settings()
    build_training_datasets(settings, force=False)

    eval_raw = json.loads(settings.benchmark_dataset_path.read_text(encoding="utf-8"))
    eval_questions = [BenchmarkQuestion.model_validate(item) for item in eval_raw]

    triplets_path = settings.training_data_dir / "retrieval_triplets.json"
    nli_path = settings.training_data_dir / "nli_claims.json"
    assert triplets_path.exists()
    assert nli_path.exists()

    triplets = json.loads(triplets_path.read_text(encoding="utf-8"))
    nli_claims = json.loads(nli_path.read_text(encoding="utf-8"))
    assert len(triplets) >= 120
    assert len(nli_claims) >= 180

    for t in triplets:
        leaked, sim = is_leaked_against_eval(t["query"], eval_questions)
        assert not leaked, f"Retrieval triplet leaked eval question (sim={sim}): {t['query']}"

    for c in nli_claims:
        leaked, sim = is_leaked_against_eval(c["claim"], eval_questions)
        assert not leaked, f"NLI claim leaked eval question (sim={sim}): {c['claim']}"


def test_cohens_kappa_math() -> None:
    assert compute_cohens_kappa(["SUPPORTED", "SUPPORTED"], ["SUPPORTED", "SUPPORTED"]) == 1.0
    assert compute_cohens_kappa(["SUPPORTED", "UNSUPPORTED"], ["SUPPORTED", "UNSUPPORTED"]) == 1.0
    assert compute_cohens_kappa(
        ["SUPPORTED", "SUPPORTED", "UNSUPPORTED", "UNSUPPORTED"],
        ["SUPPORTED", "UNSUPPORTED", "SUPPORTED", "UNSUPPORTED"],
    ) == 0.0
    kappa_partial = compute_cohens_kappa(
        ["SUPPORTED", "SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"],
        ["SUPPORTED", "SUPPORTED", "UNSUPPORTED", "UNSUPPORTED"],
    )
    assert 0.5 <= kappa_partial <= 0.8


def test_evidence_window_preserves_target_sentence() -> None:
    filler = " ".join(["Background text about unrelated neural tensor operations."] * 35)
    target = "The default Okapi BM25 hyperparameter k1 equals 1.5 and b equals 0.75."
    evidence = f"{filler} {target} {filler}"
    window = extract_evidence_window(evidence, "Okapi BM25 k1 1.5 b 0.75", max_chars=500)
    assert "k1 equals 1.5" in window


def test_local_nli_verifier_inference() -> None:
    verifier = LocalNliVerifier(get_settings())
    if not verifier.is_available:
        pytest.skip("Local NLI weights not trained in this environment.")

    res = verifier.predict_pair(
        "The default Okapi BM25 hyperparameters are k1 = 1.5 and b = 0.75.",
        "Okapi BM25 uses k1 = 1.5 and b = 0.75 by default.",
    )
    assert res["verdict"] in {"SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"}
    assert 0.0 <= float(res["confidence"]) <= 1.0
    probs = res["probabilities"]
    assert isinstance(probs, dict)
    assert abs(sum(float(v) for v in probs.values()) - 1.0) < 0.02
    assert float(res["latency_ms"]) < 500.0


def test_history_store_crud(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "history.db")
    sample = QueryResponse(
        query="What is RRF?",
        config=PipelineConfig(),
        initial_draft="RRF fuses ranks.",
        final_answer="RRF fuses ranks [1].",
        total_latency_ms=420.5,
        token_usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120, llm_calls=1),
        model_used="gemini-3.1-flash-lite",
    )
    hid = store.save(sample)
    items = store.list_recent(limit=10)
    assert len(items) == 1
    assert items[0]["history_id"] == hid

    loaded = store.get(hid)
    assert loaded is not None
    assert loaded.query == "What is RRF?"

    assert store.delete(hid) is True
    assert store.get(hid) is None
    assert store.clear() == 0


def test_selective_uncertainty_audit_and_api_savings() -> None:
    """Verify selective_uncertainty skips Gemini completely when all claims have low epistemic sigma."""
    import asyncio

    from app.schemas.documents import RetrievedChunk
    from app.services.claim_auditor import ClaimAuditor

    class _FakeLowUncertaintyNli:
        is_available = True

        def predict_batch_with_uncertainty(self, pairs, mc_passes=10):
            return (
                [
                    {
                        "verdict": "SUPPORTED",
                        "confidence": 0.94,
                        "epistemic_uncertainty": 0.02,
                        "predictive_entropy": 0.18,
                        "should_escalate": False,
                        "calibration_temperature": 1.35,
                        "mc_passes": mc_passes,
                        "probabilities": {
                            "SUPPORTED": 0.94,
                            "PARTIALLY_SUPPORTED": 0.04,
                            "UNSUPPORTED": 0.02,
                        },
                    }
                    for _ in pairs
                ],
                38.5,
            )

    class _ShouldNotCallLlm:
        fast_model = "fake-fast"

        async def generate_structured(self, *args, **kwargs):
            raise AssertionError("Gemini LLM should NOT be called when all claims are confident locally!")

    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="02_rag.md",
            title="RAG",
            section_heading="BM25",
            chunk_index=0,
            text="The default Okapi BM25 hyperparameters are k1 = 1.5 and b = 0.75. RRF uses smoothing constant k = 60.",
            rank=1,
        )
    ]
    auditor = ClaimAuditor(_ShouldNotCallLlm(), local_nli=_FakeLowUncertaintyNli())  # type: ignore[arg-type]
    report, metrics = asyncio.run(
        auditor.audit(
            "What are BM25 defaults?",
            "The default Okapi BM25 hyperparameters are k1 = 1.5 and b = 0.75. RRF uses smoothing constant k = 60.",
            chunks,
            auditor_mode="selective_uncertainty",
        )
    )
    assert metrics is None
    assert report.auditor_mode == "selective_uncertainty"
    assert report.api_calls_saved_pct == 100.0
    assert report.local_verified_count == len(report.claims)
    assert report.escalated_count == 0
    assert report.calibration_temperature == 1.35
    assert all(c.verified_by == "local_deberta" for c in report.claims)
    assert all(c.epistemic_uncertainty == 0.02 for c in report.claims)


def test_selective_uncertainty_escalates_only_uncertain_claims() -> None:
    """Verify selective_uncertainty escalates ONLY high-uncertainty claims in a single batched Gemini call."""
    import asyncio

    from app.schemas.documents import RetrievedChunk
    from app.schemas.pipeline import VerifiedClaim
    from app.services.claim_auditor import ClaimAuditor, _RawAuditOutput
    from app.services.llm_client import LLMCallMetrics

    class _MixedUncertaintyNli:
        is_available = True

        def predict_batch_with_uncertainty(self, pairs, mc_passes=10):
            out = []
            for idx, _ in enumerate(pairs):
                if idx == 0:
                    out.append(
                        {
                            "verdict": "SUPPORTED",
                            "confidence": 0.95,
                            "epistemic_uncertainty": 0.015,
                            "predictive_entropy": 0.12,
                            "should_escalate": False,
                            "calibration_temperature": 1.25,
                            "mc_passes": mc_passes,
                            "probabilities": {"SUPPORTED": 0.95, "PARTIALLY_SUPPORTED": 0.03, "UNSUPPORTED": 0.02},
                        }
                    )
                else:
                    out.append(
                        {
                            "verdict": "PARTIALLY_SUPPORTED",
                            "confidence": 0.54,
                            "epistemic_uncertainty": 0.14,
                            "predictive_entropy": 0.92,
                            "should_escalate": True,
                            "calibration_temperature": 1.25,
                            "mc_passes": mc_passes,
                            "probabilities": {"SUPPORTED": 0.30, "PARTIALLY_SUPPORTED": 0.54, "UNSUPPORTED": 0.16},
                        }
                    )
            return out, 42.0

    class _RecordingLlm:
        fast_model = "fake-fast"
        calls = 0

        async def generate_structured(self, prompt, response_schema, **kwargs):
            self.calls += 1
            assert "claim_id=2" in prompt
            assert "claim_id=1" not in prompt
            return (
                _RawAuditOutput(
                    is_abstention=False,
                    claims=[
                        VerifiedClaim(
                            claim_id=2,
                            claim_text="RRF uses smoothing constant k = 10 by default.",
                            verdict="UNSUPPORTED",
                            confidence=0.97,
                            explanation="Source states k = 60, not k = 10.",
                        )
                    ],
                ),
                LLMCallMetrics(prompt_tokens=80, completion_tokens=20, total_tokens=100, latency_ms=150.0, model="fake"),
            )

    llm = _RecordingLlm()
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="02_rag.md",
            title="RAG",
            section_heading="BM25",
            chunk_index=0,
            text="The default Okapi BM25 hyperparameters are k1 = 1.5 and b = 0.75. RRF uses smoothing constant k = 60.",
            rank=1,
        )
    ]
    auditor = ClaimAuditor(llm, local_nli=_MixedUncertaintyNli())  # type: ignore[arg-type]
    report, metrics = asyncio.run(
        auditor.audit(
            "What are BM25 and RRF defaults?",
            "The default Okapi BM25 hyperparameters are k1 = 1.5 and b = 0.75. RRF uses smoothing constant k = 10 by default.",
            chunks,
            auditor_mode="selective_uncertainty",
        )
    )
    assert llm.calls == 1
    assert metrics is not None
    assert report.local_verified_count == 1
    assert report.escalated_count == 1
    assert report.api_calls_saved_pct == 50.0
    assert report.unsupported_count == 1
    assert report.claims[0].verified_by == "local_deberta"
    assert report.claims[1].verified_by == "gemini_escalated"
    assert report.claims[1].escalated_to_gemini is True


def test_mc_dropout_local_nli_fields() -> None:
    verifier = LocalNliVerifier(get_settings())
    if not verifier.is_available:
        pytest.skip("Local NLI weights not trained in this environment.")

    res = verifier.predict_with_uncertainty(
        "The default Okapi BM25 hyperparameters are k1 = 1.5 and b = 0.75.",
        "Okapi BM25 uses k1 = 1.5 and b = 0.75 by default.",
        mc_passes=5,
    )
    assert "epistemic_uncertainty" in res
    assert "predictive_entropy" in res
    assert "should_escalate" in res
    assert "calibration_temperature" in res
    assert res["mc_passes"] == 5
    assert 0.0 <= float(res["epistemic_uncertainty"]) <= 1.0
