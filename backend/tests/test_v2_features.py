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
