"""Unit tests for Reciprocal Rank Fusion (RRF), sigmoid calibration, and hybrid retrieval."""

from __future__ import annotations

import math

import pytest

from app.services.retriever import RankedHit, reciprocal_rank_fusion, sigmoid


def test_rrf_exact_formula_and_consensus_boost() -> None:
    """Verify RRF(d) = sum(1 / (60 + rank_r(d))) promotes consensus hits above single-retriever #1."""
    dense = [
        RankedHit(chunk_id="c_dense_only", score=0.95),  # rank 1 -> 1/61
        RankedHit(chunk_id="c_consensus", score=0.90),   # rank 2 -> 1/62
        RankedHit(chunk_id="c_third", score=0.82),       # rank 3 -> 1/63
    ]
    bm25 = [
        RankedHit(chunk_id="c_bm25_only", score=18.5),   # rank 1 -> 1/61
        RankedHit(chunk_id="c_third", score=14.2),       # rank 2 -> 1/62
        RankedHit(chunk_id="c_consensus", score=12.1),   # rank 3 -> 1/63
    ]

    fused = reciprocal_rank_fusion(dense, bm25, k=60)
    by_id = {c.chunk_id: c for c in fused}

    expected_consensus = (1.0 / 62.0) + (1.0 / 63.0)
    expected_third = (1.0 / 63.0) + (1.0 / 62.0)
    expected_single = 1.0 / 61.0

    assert by_id["c_consensus"].rrf_score == pytest.approx(expected_consensus, rel=1e-9)
    assert by_id["c_third"].rrf_score == pytest.approx(expected_third, rel=1e-9)
    assert by_id["c_dense_only"].rrf_score == pytest.approx(expected_single, rel=1e-9)
    assert by_id["c_bm25_only"].rrf_score == pytest.approx(expected_single, rel=1e-9)

    # Consensus docs must outrank single-signal #1 docs
    assert fused[0].chunk_id in {"c_consensus", "c_third"}
    assert fused[1].chunk_id in {"c_consensus", "c_third"}
    assert by_id["c_consensus"].dense_rank == 2
    assert by_id["c_consensus"].bm25_rank == 3


def test_rrf_dense_only_when_bm25_empty() -> None:
    dense = [
        RankedHit(chunk_id="a", score=0.88),
        RankedHit(chunk_id="b", score=0.77),
    ]
    fused = reciprocal_rank_fusion(dense, [], k=60)
    assert [c.chunk_id for c in fused] == ["a", "b"]
    assert fused[0].rrf_score == pytest.approx(1.0 / 61.0)
    assert fused[0].bm25_score is None


def test_sigmoid_bounds_and_stability() -> None:
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(10.0) == pytest.approx(1.0 / (1.0 + math.exp(-10.0)))
    assert 0.0 <= sigmoid(-1000.0) < 1e-10
    assert 1.0 - 1e-10 < sigmoid(1000.0) <= 1.0
