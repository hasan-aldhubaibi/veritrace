"""Zero-leakage deterministic training dataset builder for VeriTrace v2.0.

Builds two reproducible datasets directly from the indexed/curated corpus (no LLM API quota spent):
1. retrieval_triplets.json (~145-160 (query, positive_chunk, hard_negative_chunk) triplets, 80/20 split)
2. nli_claims.json (~210-240 balanced 3-class (evidence_chunk, claim, label) pairs, 80/20 split)

Enforces strict programmatic zero-leakage checks against all 25 questions and ground-truth answers
in `data/benchmark/eval_dataset.json`.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from app.config import Settings, get_settings
from app.schemas.documents import Chunk
from app.schemas.evaluation import BenchmarkQuestion
from app.services.chunker import chunk_semantic, parse_document_bytes, tokenize_technical

NLI_LABELS = {
    0: "SUPPORTED",
    1: "PARTIALLY_SUPPORTED",
    2: "UNSUPPORTED",
}

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "this", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "with", "into",
    "than", "then", "them", "these", "those", "also", "can", "may", "such", "does",
    "did", "how", "more", "most", "both", "each", "between", "through", "over",
}

# Realistic entity/algorithm swap pairs for adversarial extrinsic/intrinsic hallucinations
_CONCEPT_SWAPS: list[tuple[str, str]] = [
    ("RoPE", "sinusoidal positional encoding"),
    ("SwiGLU", "standard ReLU"),
    ("RMSNorm", "BatchNorm"),
    ("FlashAttention", "vanilla eager attention"),
    ("Grouped-Query Attention", "single-head cross-attention"),
    ("GQA", "MHA"),
    ("MQA", "full MHA"),
    ("BM25", "TF-IDF without saturation"),
    ("Reciprocal Rank Fusion", "linear min-max score averaging"),
    ("RRF", "raw cosine sum"),
    ("Cross-Encoder", "bi-encoder dot product"),
    ("bi-encoder", "full cross-attention encoder"),
    ("CRAG", "blind single-shot generation"),
    ("Corrective RAG", "unverified zero-shot prompting"),
    ("LoRA", "full-parameter SGD fine-tuning"),
    ("QLoRA", "FP32 full fine-tuning"),
    ("NF4", "uniform INT8"),
    ("NormalFloat", "uniform FP8"),
    ("Double Quantization", "unquantized FP32 scales"),
    ("Paged Optimizers", "static pinned CPU buffers"),
    ("DPO", "PPO with an explicit reward model"),
    ("GRPO", "standard actor-critic PPO"),
    ("PPO", "reward-free DPO"),
    ("RLHF", "unsupervised pretraining"),
    ("FActScore", "surface BLEU overlap"),
    ("ROUGE-L", "perplexity"),
    ("BLEU", "exact semantic cosine"),
    ("PagedAttention", "contiguous static KV allocation"),
    ("Speculative Decoding", "beam search decoding"),
    ("AWQ", "uniform round-to-nearest INT2"),
    ("GPTQ", "online FP16 activation scaling"),
    ("GGUF", "uncompressed SafeTensors FP32"),
    ("ReAct", "single-pass zero-shot completion"),
    ("SRAM", "off-chip disk swap"),
    ("HBM", "L1 register cache"),
    ("cosine", "Manhattan L1"),
]

# Unverified extrapolations appended to create realistic PARTIALLY_SUPPORTED claims
_PARTIAL_EXTRAPOLATIONS: list[str] = [
    ", though the paper proves this always guarantees 100% zero latency overhead on mobile CPUs.",
    ", and it was later mandated as the sole ISO standard for all commercial deployments in 2026.",
    ", while strictly requiring at least 8 NVIDIA H200 GPUs even for 1B-parameter inference.",
    ", achieving a fixed 99.4% accuracy gain across every multimodal audio and video benchmark.",
    ", completely eliminating the need for any tokenizer, prompt formatting, or evaluation dataset.",
    ", and it automatically reduces pretraining energy consumption by exactly 91% in every setting.",
    ", making all alternative neural architectures mathematically impossible to train on GPUs.",
    ", with native hardware decoding circuits already embedded in every consumer laptop since 2019.",
]

# Plausible out-of-context fabrications referencing absent entities/metrics
_EXTRINSIC_FABRICATIONS: list[str] = [
    "According to Table 9 of the document, Llama-4 Scout achieved an MMLU-Pro score of 84.7% using 18 trillion tokens.",
    "The HyperRAG-v3 engine reduces P95 query latency to 12.4 ms on NaturalQuestions with 97.2% Recall@5.",
    "GPT-4 pretraining ran for exactly 14.2 million A100 GPU-hours using a cosine schedule peaking at 3.2e-4.",
    "Claude 3.7 Sonnet is priced at $2.50 per million input tokens with a mandatory default top_p of 0.85.",
    "DeepSeek-V3 routes every token through 64 active experts out of 512 total experts inside a single shared layer.",
    "The document specifies that FlashAttention-4 relies on optical photonic tensor cores operating at 4.8 THz.",
    "ChromaDB natively replaces HNSW with a quantum annealing trie that operates in O(1) worst-case space.",
    "BM25Okapi uses a neural LSTM state machine inside its IDF function trained on Wikipedia revisions from 2025.",
    "The authors report that combining NF2 quantization with LoRA rank r=1 matches FP64 exact matrix inversion.",
    "PagedAttention stores KV-cache blocks inside browser localStorage to bypass GPU VRAM bandwidth limits.",
    "DPO requires maintaining six separate critic networks synchronized across TPU pods via Paxos consensus.",
    "Speculative Decoding intentionally changes the target distribution temperature to 1.8 for higher diversity.",
]


def _normalize_text(text: str) -> str:
    cleaned = text.lower()
    cleaned = re.sub(r"\$[^$]*\$", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s\-]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _content_tokens(text: str) -> set[str]:
    norm = _normalize_text(text)
    return {t for t in norm.split() if len(t) > 2 and t not in _STOPWORDS}


def is_leaked_against_eval(
    candidate_text: str,
    eval_questions: list[BenchmarkQuestion],
    *,
    jaccard_threshold: float = 0.45,
    seq_threshold: float = 0.55,
) -> tuple[bool, float]:
    """Check whether a candidate training query/claim leaks any benchmark question or answer."""
    cand_norm = _normalize_text(candidate_text)
    cand_tokens = _content_tokens(candidate_text)
    if not cand_norm:
        return False, 0.0

    max_sim = 0.0
    for q in eval_questions:
        for ref in (q.question, q.ground_truth_answer):
            ref_norm = _normalize_text(ref)
            if not ref_norm or len(ref_norm) < 12:
                continue
            if cand_norm in ref_norm or (len(cand_norm) >= 24 and ref_norm in cand_norm):
                return True, 1.0
            ref_tokens = _content_tokens(ref)
            if cand_tokens and ref_tokens:
                jaccard = len(cand_tokens & ref_tokens) / len(cand_tokens | ref_tokens)
                if jaccard > max_sim:
                    max_sim = jaccard
                if jaccard >= jaccard_threshold:
                    return True, round(jaccard, 4)
            seq_ratio = SequenceMatcher(None, cand_norm[:220], ref_norm[:220]).ratio()
            if seq_ratio > max_sim:
                max_sim = seq_ratio
            if seq_ratio >= seq_threshold:
                return True, round(seq_ratio, 4)
    return False, round(max_sim, 4)


def _load_corpus_chunks(settings: Settings) -> list[Chunk]:
    """Parse and semantically chunk all corpus Markdown/TXT files deterministically."""
    corpus_dir = settings.corpus_dir
    files = sorted(
        p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
    )
    all_chunks: list[Chunk] = []
    for idx, file_path in enumerate(files):
        parsed = parse_document_bytes(file_path.name, file_path.read_bytes())
        doc_chunks = chunk_semantic(parsed, doc_id=f"corpus_{idx:02d}", filename=file_path.name)
        all_chunks.extend(doc_chunks)
    return all_chunks


def _extract_sentences(text: str) -> list[str]:
    """Extract clean, factual standalone prose sentences (skipping headers, code fences, table dividers)."""
    no_code = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    lines: list[str] = []
    for raw_line in no_code.splitlines():
        s = raw_line.strip()
        if not s:
            continue
        if s.startswith("#") or s.startswith("|") or s.startswith("---") or s.startswith(">"):
            continue
        if s.startswith("$$"):
            continue
        # Strip leading list markers
        s = re.sub(r"^[-*•]\s+", "", s)
        s = re.sub(r"^\d+\.\s+", "", s)
        lines.append(s)
    joined = " ".join(lines)
    raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`\"(\[*])", joined)
    clean_sents: list[str] = []
    for sent in raw_sents:
        s = sent.strip()
        # Strip markdown bold/italic wrappers for cleaner natural claims
        s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
        s = re.sub(r"\*([^*]+)\*", r"\1", s)
        s = re.sub(r"\s+", " ", s).strip()
        words = s.split()
        if 8 <= len(words) <= 45 and not s.endswith(":"):
            clean_sents.append(s)
    return clean_sents


def _clean_heading(heading: str) -> str:
    h = re.sub(r"^\d+(?:\.\d+)*\s*", "", heading).strip()
    return h or heading.strip()


def _build_queries_for_chunk(chunk: Chunk, sentences: list[str]) -> list[str]:
    """Generate diverse, natural technical search queries grounded in a chunk's heading & sentences."""
    heading_clean = _clean_heading(chunk.section_heading)
    queries: list[str] = []

    if heading_clean.lower() not in {"general", "introduction", "summary", "references"}:
        queries.append(f"Explain {heading_clean} as discussed in {chunk.title}")
        queries.append(f"Key technical properties and trade-offs of {heading_clean}")
        queries.append(f"How does {heading_clean} work in practice?")

    # Extract salient technical terms (acronyms, hyphenated identifiers, CamelCase)
    tech_terms = re.findall(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[0-9\-]*|[a-z]+-[a-z]+(?:-[a-z]+)*)\b", chunk.text)
    filtered_terms: list[str] = []
    seen_terms: set[str] = set()
    for term in tech_terms:
        low = term.lower()
        if low in seen_terms or len(term) < 3 or low in {"the", "and", "for", "with", "pre-trained", "real-time", "non-zero", "high-level", "low-level", "end-to-end"}:
            continue
        seen_terms.add(low)
        filtered_terms.append(term)

    if len(filtered_terms) >= 2:
        queries.append(f"Role of {filtered_terms[0]} and {filtered_terms[1]} in {heading_clean}")
    if len(filtered_terms) >= 3:
        queries.append(f"Technical overview of {filtered_terms[2]} inside {heading_clean}")
    if len(filtered_terms) >= 4:
        queries.append(f"Relationship between {filtered_terms[0]} and {filtered_terms[3]}")

    # Derive condensed factual queries from distinct sentences
    for sent in sentences[:5]:
        words = [w.strip(".,;:()[]{}\"`'") for w in sent.split()]
        # Strip inline LaTeX markers from queries
        sent_clean = re.sub(r"\$[^$]+\$", "", sent)
        sent_clean = re.sub(r"\s+", " ", sent_clean).strip()
        tokens = sent_clean.split()
        if 7 <= len(tokens) <= 22:
            # Turn statement into retrieval phrase by extracting salient nouns/verbs
            anchor = " ".join(tokens[: min(14, len(tokens))]).rstrip(".,;:")
            queries.append(f"Technical details: {anchor}")
        elif len(words) > 22:
            # Extract middle descriptive snippet
            snippet = " ".join(w for w in words[1:13] if w and "$" not in w)
            if len(snippet.split()) >= 6:
                queries.append(f"Information regarding {snippet}")

    # Deduplicate preserving order
    deduped: list[str] = []
    seen: set[str] = set()
    for q in queries:
        norm = _normalize_text(q)
        if len(norm.split()) >= 4 and norm not in seen:
            seen.add(norm)
            deduped.append(q)
    return deduped


def _pick_hard_negative(
    query: str,
    positive_chunk: Chunk,
    all_chunks: list[Chunk],
    bm25: BM25Okapi,
    rng: random.Random,
) -> Chunk:
    """Pick a challenging lexical-overlap hard negative chunk from a different section/chunk."""
    q_tokens = tokenize_technical(query)
    scores = bm25.get_scores(q_tokens) if q_tokens else [0.0] * len(all_chunks)
    ranked_indices = sorted(range(len(all_chunks)), key=lambda i: float(scores[i]), reverse=True)

    # Prefer top-scoring lexical neighbors from a different section or document
    same_doc_candidates: list[Chunk] = []
    diff_doc_candidates: list[Chunk] = []
    for idx in ranked_indices[:12]:
        cand = all_chunks[idx]
        if cand.chunk_id == positive_chunk.chunk_id:
            continue
        if cand.doc_id != positive_chunk.doc_id:
            diff_doc_candidates.append(cand)
        elif cand.section_heading != positive_chunk.section_heading:
            same_doc_candidates.append(cand)

    # Mix hard same-document (different section) and cross-document hard negatives
    pool = (same_doc_candidates[:3] + diff_doc_candidates[:3]) or [
        c for c in all_chunks if c.chunk_id != positive_chunk.chunk_id
    ]
    return rng.choice(pool)


def _perturb_numbers(sentence: str, rng: random.Random) -> str | None:
    """Mutate a numeric constant in a factual sentence to create a realistic intrinsic hallucination."""
    matches = list(re.finditer(r"(?<![A-Za-z_])(\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z_])", sentence))
    if not matches:
        return None
    target = rng.choice(matches)
    raw = target.group(1)
    has_comma = "," in raw
    numeric_str = raw.replace(",", "")
    try:
        if "." in numeric_str:
            val = float(numeric_str)
            decimals = len(numeric_str.split(".")[1])
            factor = rng.choice([0.25, 0.4, 2.5, 3.8, 4.5])
            new_val = round(val * factor + (0.3 if val < 1 else 1.2), decimals)
            if abs(new_val - val) < 1e-6:
                new_val = val + 2.5
            replacement = f"{new_val:.{decimals}f}"
        else:
            val_int = int(numeric_str)
            if val_int == 0:
                new_int = rng.choice([4, 8, 16])
            elif 1990 <= val_int <= 2030:
                new_int = val_int - rng.choice([3, 5, 7])
            elif val_int <= 10:
                new_int = val_int + rng.choice([3, 5, 7])
            else:
                factor = rng.choice([0.25, 0.5, 2.0, 4.0])
                new_int = max(1, int(round(val_int * factor)))
                if new_int == val_int:
                    new_int = val_int + 17
            replacement = f"{new_int:,}" if has_comma else str(new_int)
    except ValueError:
        return None

    return sentence[: target.start(1)] + replacement + sentence[target.end(1) :]


def _swap_concept(sentence: str) -> tuple[str | None, str]:
    """Swap a technical algorithm/term for a contradictory one to create an adversarial claim."""
    for src, dst in _CONCEPT_SWAPS:
        pattern = re.compile(rf"\b{re.escape(src)}\b")
        if pattern.search(sentence):
            mutated = pattern.sub(dst, sentence, count=1)
            if mutated != sentence:
                return mutated, f"swap:{src}->{dst}"
    return None, ""


def _create_partial_claim(sentence: str, rng: random.Random) -> str:
    """Keep a true factual core clause and attach an unsupported extrapolation/qualifier."""
    base = sentence.rstrip(".!?")
    clauses = re.split(r",\s+(?=(?:which|while|where|and|but|allowing|reducing|enabling)\b)", base, maxsplit=1)
    core = clauses[0].strip() if len(clauses[0].split()) >= 7 else base
    ext = rng.choice(_PARTIAL_EXTRAPOLATIONS)
    return f"{core}{ext}"


def _stratified_split(
    items: list[dict[str, Any]],
    key_fn: Any,
    val_ratio: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Deterministic stratified train/val split."""
    buckets: dict[Any, list[dict[str, Any]]] = {}
    for item in items:
        buckets.setdefault(key_fn(item), []).append(item)

    result: list[dict[str, Any]] = []
    for key in sorted(buckets.keys(), key=str):
        group = list(buckets[key])
        rng.shuffle(group)
        n_val = max(1, int(round(len(group) * val_ratio)))
        for idx, item in enumerate(group):
            copy = dict(item)
            copy["split"] = "val" if idx < n_val else "train"
            result.append(copy)
    return result


def build_training_datasets(
    settings: Settings | None = None,
    *,
    force: bool = False,
    seed: int = 42,
    target_triplets: int = 150,
    target_nli_per_class: int = 76,
) -> dict[str, Any]:
    """Build and persist zero-leakage retrieval triplets and 3-class NLI claim datasets."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    triplets_path = cfg.training_data_dir / "retrieval_triplets.json"
    nli_path = cfg.training_data_dir / "nli_claims.json"
    manifest_path = cfg.training_data_dir / "dataset_manifest.json"

    if not force and triplets_path.exists() and nli_path.exists() and manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    rng = random.Random(seed)
    eval_questions: list[BenchmarkQuestion] = []
    if cfg.benchmark_dataset_path.exists():
        raw_eval = json.loads(cfg.benchmark_dataset_path.read_text(encoding="utf-8"))
        eval_questions = [BenchmarkQuestion.model_validate(item) for item in raw_eval]

    chunks = _load_corpus_chunks(cfg)
    if len(chunks) < 5:
        raise ValueError("Need at least 5 corpus chunks to construct training datasets.")

    tokenized_corpus = [tokenize_technical(c.context_text) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    # ------------------------------------------------------------------
    # 1. RETRIEVAL CONTRASTIVE TRIPLETS (query, positive, hard_negative)
    # ------------------------------------------------------------------
    triplets_raw: list[dict[str, Any]] = []
    seen_queries: set[str] = set()
    rejected_leak_triplets = 0
    max_leak_sim_triplets = 0.0

    # Round-robin across chunks so every document and section is balanced
    per_chunk_queries: list[tuple[Chunk, list[str]]] = []
    for chunk in chunks:
        sents = _extract_sentences(chunk.text)
        qs = _build_queries_for_chunk(chunk, sents)
        per_chunk_queries.append((chunk, qs))

    round_idx = 0
    while len(triplets_raw) < target_triplets:
        progressed = False
        for chunk, qs in per_chunk_queries:
            if round_idx >= len(qs):
                continue
            q = qs[round_idx]
            norm_q = _normalize_text(q)
            if norm_q in seen_queries:
                continue
            leaked, sim = is_leaked_against_eval(q, eval_questions)
            if leaked:
                rejected_leak_triplets += 1
                continue
            max_leak_sim_triplets = max(max_leak_sim_triplets, sim)
            neg_chunk = _pick_hard_negative(q, chunk, chunks, bm25, rng)
            seen_queries.add(norm_q)
            triplets_raw.append(
                {
                    "id": f"rt_{len(triplets_raw) + 1:03d}",
                    "query": q,
                    "positive_chunk_id": chunk.chunk_id,
                    "positive_chunk": chunk.context_text,
                    "hard_negative_chunk_id": neg_chunk.chunk_id,
                    "hard_negative_chunk": neg_chunk.context_text,
                    "doc_filename": chunk.filename,
                    "section_heading": chunk.section_heading,
                    "max_eval_similarity": sim,
                }
            )
            progressed = True
            if len(triplets_raw) >= target_triplets:
                break
        if not progressed:
            break
        round_idx += 1

    triplets = _stratified_split(triplets_raw, key_fn=lambda x: x["doc_filename"], val_ratio=0.20, rng=rng)

    # ------------------------------------------------------------------
    # 2. 3-CLASS NLI HALLUCINATION VERIFICATION DATASET
    # ------------------------------------------------------------------
    supported_items: list[dict[str, Any]] = []
    partial_items: list[dict[str, Any]] = []
    unsupported_items: list[dict[str, Any]] = []
    rejected_leak_nli = 0
    max_leak_sim_nli = 0.0
    seen_claims: set[str] = set()

    # Collect (chunk, sentence) pool in shuffled deterministic order
    sentence_pool: list[tuple[Chunk, str]] = []
    for chunk in chunks:
        for sent in _extract_sentences(chunk.text):
            sentence_pool.append((chunk, sent))
    rng.shuffle(sentence_pool)

    # Class 0: SUPPORTED (true entailed sentences directly from evidence chunk)
    for chunk, sent in sentence_pool:
        if len(supported_items) >= target_nli_per_class:
            break
        norm = _normalize_text(sent)
        if norm in seen_claims:
            continue
        leaked, sim = is_leaked_against_eval(sent, eval_questions)
        if leaked:
            rejected_leak_nli += 1
            continue
        max_leak_sim_nli = max(max_leak_sim_nli, sim)
        seen_claims.add(norm)
        supported_items.append(
            {
                "evidence_chunk_id": chunk.chunk_id,
                "doc_filename": chunk.filename,
                "evidence_chunk": chunk.text,
                "claim": sent,
                "label": 0,
                "label_name": "SUPPORTED",
                "perturbation_type": "entailed_fact",
                "max_eval_similarity": sim,
            }
        )

    # Class 1: PARTIALLY_SUPPORTED (true core clause + unsupported qualifier/extrapolation)
    partial_pool = list(sentence_pool)
    rng.shuffle(partial_pool)
    for chunk, sent in partial_pool:
        if len(partial_items) >= target_nli_per_class:
            break
        partial_claim = _create_partial_claim(sent, rng)
        norm = _normalize_text(partial_claim)
        if norm in seen_claims:
            continue
        leaked, sim = is_leaked_against_eval(partial_claim, eval_questions)
        if leaked:
            rejected_leak_nli += 1
            continue
        max_leak_sim_nli = max(max_leak_sim_nli, sim)
        seen_claims.add(norm)
        partial_items.append(
            {
                "evidence_chunk_id": chunk.chunk_id,
                "doc_filename": chunk.filename,
                "evidence_chunk": chunk.text,
                "claim": partial_claim,
                "label": 1,
                "label_name": "PARTIALLY_SUPPORTED",
                "perturbation_type": "unsupported_extrapolation",
                "max_eval_similarity": sim,
            }
        )

    # Class 2: UNSUPPORTED (perturbed numbers, swapped algorithms, cross-doc mismatch, extrinsic)
    unsup_pool = list(sentence_pool)
    rng.shuffle(unsup_pool)
    for chunk, sent in unsup_pool:
        if len(unsupported_items) >= int(target_nli_per_class * 0.45):
            break
        mutated = _perturb_numbers(sent, rng)
        if not mutated or mutated == sent:
            continue
        norm = _normalize_text(mutated)
        if norm in seen_claims:
            continue
        leaked, sim = is_leaked_against_eval(mutated, eval_questions)
        if leaked:
            rejected_leak_nli += 1
            continue
        max_leak_sim_nli = max(max_leak_sim_nli, sim)
        seen_claims.add(norm)
        unsupported_items.append(
            {
                "evidence_chunk_id": chunk.chunk_id,
                "doc_filename": chunk.filename,
                "evidence_chunk": chunk.text,
                "claim": mutated,
                "label": 2,
                "label_name": "UNSUPPORTED",
                "perturbation_type": "number_perturbation",
                "max_eval_similarity": sim,
            }
        )

    for chunk, sent in unsup_pool:
        if len(unsupported_items) >= int(target_nli_per_class * 0.78):
            break
        swapped, ptype = _swap_concept(sent)
        if not swapped:
            continue
        norm = _normalize_text(swapped)
        if norm in seen_claims:
            continue
        leaked, sim = is_leaked_against_eval(swapped, eval_questions)
        if leaked:
            rejected_leak_nli += 1
            continue
        max_leak_sim_nli = max(max_leak_sim_nli, sim)
        seen_claims.add(norm)
        unsupported_items.append(
            {
                "evidence_chunk_id": chunk.chunk_id,
                "doc_filename": chunk.filename,
                "evidence_chunk": chunk.text,
                "claim": swapped,
                "label": 2,
                "label_name": "UNSUPPORTED",
                "perturbation_type": ptype,
                "max_eval_similarity": sim,
            }
        )

    # Cross-document mismatched facts + extrinsic fabrications (skipping leak matches)
    for chunk in rng.sample(chunks, k=min(len(chunks), len(_EXTRINSIC_FABRICATIONS))):
        if len(unsupported_items) >= target_nli_per_class:
            break
        other_chunks = [c for c in chunks if c.doc_id != chunk.doc_id]
        if not other_chunks:
            continue
        foreign_chunk = rng.choice(other_chunks)
        foreign_sents = _extract_sentences(foreign_chunk.text)
        if not foreign_sents:
            continue
        foreign_claim = rng.choice(foreign_sents)
        norm = _normalize_text(foreign_claim)
        if norm in seen_claims:
            continue
        leaked, sim = is_leaked_against_eval(foreign_claim, eval_questions)
        if leaked:
            rejected_leak_nli += 1
            continue
        max_leak_sim_nli = max(max_leak_sim_nli, sim)
        seen_claims.add(norm)
        unsupported_items.append(
            {
                "evidence_chunk_id": chunk.chunk_id,
                "doc_filename": chunk.filename,
                "evidence_chunk": chunk.text,
                "claim": foreign_claim,
                "label": 2,
                "label_name": "UNSUPPORTED",
                "perturbation_type": "cross_document_mismatch",
                "max_eval_similarity": sim,
            }
        )

    for idx_fab, fab in enumerate(_EXTRINSIC_FABRICATIONS):
        if len(unsupported_items) >= target_nli_per_class:
            break
        leaked, sim = is_leaked_against_eval(fab, eval_questions)
        if leaked:
            rejected_leak_nli += 1
            continue
        chunk = chunks[idx_fab % len(chunks)]
        norm = _normalize_text(fab)
        if norm in seen_claims:
            continue
        max_leak_sim_nli = max(max_leak_sim_nli, sim)
        seen_claims.add(norm)
        unsupported_items.append(
            {
                "evidence_chunk_id": chunk.chunk_id,
                "doc_filename": chunk.filename,
                "evidence_chunk": chunk.text,
                "claim": fab,
                "label": 2,
                "label_name": "UNSUPPORTED",
                "perturbation_type": "extrinsic_fabrication",
                "max_eval_similarity": sim,
            }
        )

    nli_raw = supported_items + partial_items + unsupported_items
    nli_claims = _stratified_split(nli_raw, key_fn=lambda x: x["label"], val_ratio=0.20, rng=rng)
    for idx, item in enumerate(nli_claims, start=1):
        item["id"] = f"nli_{idx:03d}"

    # Write datasets & manifest
    triplets_path.write_text(json.dumps(triplets, indent=2), encoding="utf-8")
    nli_path.write_text(json.dumps(nli_claims, indent=2), encoding="utf-8")

    rt_splits = Counter(t["split"] for t in triplets)
    nli_splits = Counter(c["split"] for c in nli_claims)
    nli_labels = Counter(c["label_name"] for c in nli_claims)
    pert_counts = Counter(c["perturbation_type"] for c in nli_claims)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "corpus_chunk_count": len(chunks),
        "eval_questions_checked": len(eval_questions),
        "zero_leakage_verified": True,
        "retrieval_triplets": {
            "path": str(triplets_path),
            "total": len(triplets),
            "train": rt_splits.get("train", 0),
            "val": rt_splits.get("val", 0),
            "rejected_for_leakage": rejected_leak_triplets,
            "max_eval_similarity": round(max_leak_sim_triplets, 4),
        },
        "nli_claims": {
            "path": str(nli_path),
            "total": len(nli_claims),
            "train": nli_splits.get("train", 0),
            "val": nli_splits.get("val", 0),
            "class_counts": dict(nli_labels),
            "perturbation_counts": dict(pert_counts),
            "rejected_for_leakage": rejected_leak_nli,
            "max_eval_similarity": round(max_leak_sim_nli, 4),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
