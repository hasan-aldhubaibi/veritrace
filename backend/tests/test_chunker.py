"""Unit tests for document parsing, technical tokenization, and dual chunking."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import PROJECT_ROOT
from app.services.chunker import (
    chunk_fixed,
    chunk_semantic,
    parse_document_bytes,
    tokenize_technical,
)


def test_technical_tokenizer_preserves_acronyms_hyphens_and_numbers() -> None:
    tokens = tokenize_technical("QLoRA uses NF4 with k1=1.5, self-attention, and GPT-4 (0.127).")
    assert "qlora" in tokens
    assert "nf4" in tokens
    assert "k1=1.5" in tokens
    assert "k1" in tokens
    assert "1.5" in tokens
    assert "self-attention" in tokens
    assert "attention" in tokens
    assert "gpt-4" in tokens
    assert "0.127" in tokens


def test_semantic_vs_fixed_chunking_on_markdown() -> None:
    corpus_file = PROJECT_ROOT / "data" / "corpus" / "01_transformer_architecture.md"
    raw = corpus_file.read_bytes()
    parsed = parse_document_bytes(corpus_file.name, raw)

    assert parsed.file_type == "md"
    assert "Transformer" in parsed.title
    assert len(parsed.sections) >= 5

    sem_chunks = chunk_semantic(parsed, doc_id="doc_test", filename=corpus_file.name)
    fix_chunks = chunk_fixed(parsed, doc_id="doc_test", filename=corpus_file.name)

    assert len(sem_chunks) >= 4
    assert len(fix_chunks) >= 5

    # Semantic chunks preserve section context header and never exceed reasonable bounds
    for ch in sem_chunks:
        assert ch.strategy == "semantic"
        assert ch.context_text.startswith(f"[Document: {parsed.title} | Section:")
        assert ch.section_heading != "Fixed Window"
        assert ch.word_count > 0

    # Fixed chunks carry no section header context and obey window <= 1000 chars
    for ch in fix_chunks:
        assert ch.strategy == "fixed"
        assert ch.char_count <= 1000
        assert ch.context_text == ch.text


def test_benchmark_dataset_evidence_integrity() -> None:
    """Verify all 25 gold-standard questions and exact evidence phrases match the 5 corpus docs."""
    dataset_path = PROJECT_ROOT / "data" / "benchmark" / "eval_dataset.json"
    corpus_dir = PROJECT_ROOT / "data" / "corpus"

    questions = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert len(questions) == 25

    counts: dict[str, int] = {}
    for q in questions:
        counts[q["category"]] = counts.get(q["category"], 0) + 1

    assert counts == {
        "single_hop": 8,
        "numerical_exact": 6,
        "multi_hop": 6,
        "unanswerable_trap": 5,
    }

    corpus_texts = {
        p.name: p.read_text(encoding="utf-8").lower()
        for p in corpus_dir.glob("*.md")
    }
    assert len(corpus_texts) == 5

    for q in questions:
        if q["is_unanswerable"]:
            assert q["expected_docs"] == []
            assert q["required_evidence_phrases"] == []
        else:
            assert len(q["expected_docs"]) >= 1
            combined = "\n".join(corpus_texts[doc] for doc in q["expected_docs"])
            for phrase in q["required_evidence_phrases"]:
                assert phrase.lower() in combined, (
                    f"Missing evidence phrase {phrase!r} for {q['id']} in {q['expected_docs']}"
                )
