"""Deterministic Information Retrieval and NLG Evaluation Metrics."""

from __future__ import annotations

import math
import re
import string
from collections import Counter

import numpy as np
from rouge_score import rouge_scorer

from app.schemas.documents import RetrievedChunk
from app.schemas.evaluation import BenchmarkQuestion, RetrievalMetrics

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def normalize_answer_text(text: str) -> list[str]:
    """Standard SQuAD-style text normalization for Token F1."""
    lowered = text.lower()
    no_punct = lowered.translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return [tok for tok in no_articles.split() if tok]


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Compute SQuAD-style unigram Token F1 in [0.0, 1.0]."""
    pred_tokens = normalize_answer_text(prediction)
    gold_tokens = normalize_answer_text(ground_truth)
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return round((2.0 * precision * recall) / (precision + recall), 4)


def compute_rouge_l(prediction: str, ground_truth: str) -> float:
    """Compute ROUGE-L F1 (Longest Common Subsequence) in [0.0, 1.0]."""
    pred = prediction.strip()
    gold = ground_truth.strip()
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    score = _ROUGE.score(gold, pred)["rougeL"].fmeasure
    return round(float(score), 4)


def compute_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors clamped to [0.0, 1.0]."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return round(max(0.0, min(1.0, sim)), 4)


def compute_recall_at_k(found_items: set[str], required_items: list[str]) -> float:
    """Fraction of required gold evidence items present in the top-K retrieved chunks."""
    if not required_items:
        return 1.0
    return round(len(found_items) / len(required_items), 4)


def compute_precision_at_k(relevances: list[int], k: int = 5) -> float:
    """Fraction of top-K retrieved chunks that are relevant (rel > 0)."""
    if k <= 0 or not relevances:
        return 0.0
    window = relevances[:k]
    relevant_count = sum(1 for r in window if r > 0)
    return round(relevant_count / len(window), 4)


def compute_mrr(relevances: list[int], k: int = 5) -> float:
    """Reciprocal rank of the first relevant chunk (1-indexed) within top-K."""
    for rank, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            return round(1.0 / rank, 4)
    return 0.0


def compute_ndcg_at_k(
    relevances: list[int],
    k: int = 5,
    ideal_relevances: list[int] | None = None,
) -> float:
    """Normalized Discounted Cumulative Gain at rank K using exact DCG = sum((2^rel - 1) / log2(i + 1))."""
    window = relevances[:k]
    if not window or all(r <= 0 for r in window):
        return 0.0

    def _dcg(rels: list[int]) -> float:
        return sum((2**r - 1.0) / math.log2(rank + 1.0) for rank, r in enumerate(rels, start=1))

    dcg = _dcg(window)
    ideal_source = ideal_relevances if ideal_relevances is not None else sorted(window, reverse=True)
    idcg = _dcg(sorted(ideal_source, reverse=True)[:k])
    if idcg <= 0.0:
        return 0.0
    return round(min(1.0, dcg / idcg), 4)


def evaluate_retrieval_for_question(
    question: BenchmarkQuestion,
    chunks: list[RetrievedChunk],
    *,
    k: int = 5,
) -> RetrievalMetrics:
    """Compute Recall@K, Precision@K, MRR, and NDCG@K against expected docs and evidence phrases."""
    if question.is_unanswerable or not question.expected_docs:
        return RetrievalMetrics()

    if not chunks:
        return RetrievalMetrics(recall_at_5=0.0, precision_at_5=0.0, mrr=0.0, ndcg_at_5=0.0)

    expected_docs_set = set(question.expected_docs)
    phrases = question.required_evidence_phrases
    top_chunks = chunks[:k]

    relevances: list[int] = []
    found_phrases: set[str] = set()

    for ch in top_chunks:
        if ch.filename not in expected_docs_set:
            relevances.append(0)
            continue

        haystack = f"{ch.title} {ch.section_heading}\n{ch.text}".lower()
        matched_here = [p for p in phrases if p.lower() in haystack]
        for p in matched_here:
            found_phrases.add(p)

        if not phrases:
            relevances.append(2)
        elif len(matched_here) >= 2 or len(matched_here) == len(phrases):
            relevances.append(2)
        elif len(matched_here) == 1:
            relevances.append(1)
        else:
            relevances.append(0)

    recall = compute_recall_at_k(found_phrases, phrases)
    precision = compute_precision_at_k(relevances, k=k)
    mrr = compute_mrr(relevances, k=k)

    # Ideal ranking places a top-relevance (2) passage for each expected document at ranks 1..m
    min_ideal_hits = max(len(expected_docs_set), sum(1 for r in relevances if r > 0))
    ideal_rels = sorted(
        [2] * min(k, len(expected_docs_set))
        + [r for r in relevances if r > 0][len(expected_docs_set) :],
        reverse=True,
    )
    if len(ideal_rels) < min(k, min_ideal_hits):
        ideal_rels = [2] * min(k, min_ideal_hits)

    ndcg = compute_ndcg_at_k(relevances, k=k, ideal_relevances=ideal_rels)

    return RetrievalMetrics(
        recall_at_5=recall,
        precision_at_5=precision,
        mrr=mrr,
        ndcg_at_5=ndcg,
    )
