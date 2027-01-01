"""Document parsing, technical tokenization, and dual chunking (semantic vs fixed)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.schemas.documents import Chunk, FileType

# Abbreviations that should not trigger sentence splits
_ABBREV_PATTERN = re.compile(
    r"\b(?:et al|e\.g|i\.e|vs|Dr|Mr|Mrs|Ms|Prof|Fig|Eq|Sec|No|Vol|approx)\.$",
    re.IGNORECASE,
)

# Technical token regex: keeps hyphenated terms, version strings, assignments (k1=1.5),
# acronyms (NF4, Q4_K_M), decimals (0.127), and standard words.
_TECH_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[._/=-][A-Za-z0-9]+)*"
)


@dataclass(slots=True)
class ParsedSection:
    """Intermediate structural block extracted from a PDF, Markdown, or TXT file."""

    heading: str
    text: str
    page_number: int | None = None


@dataclass(slots=True)
class ParsedDocument:
    """Normalized structural representation of an uploaded document."""

    title: str
    file_type: FileType
    page_count: int
    full_text: str
    sections: list[ParsedSection]


def tokenize_technical(text: str) -> list[str]:
    """Domain-aware BM25 tokenizer preserving acronyms, hyphens, numbers, and compound tokens.

    For compound tokens like `self-attention`, `k1=1.5`, `BGE-small`, or `Q4_K_M`,
    emits BOTH the full compound token and its alphanumeric sub-components so exact
    technical queries and partial queries both achieve strong BM25 recall.
    """
    tokens: list[str] = []
    for match in _TECH_TOKEN_RE.finditer(text):
        raw = match.group(0).lower()
        if not raw:
            continue
        tokens.append(raw)
        # Emit sub-tokens for hyphenated/underscored/assignment identifiers (not plain decimals like 0.60)
        if any(sep in raw for sep in ("-", "_", "=", "/")):
            parts = [p for p in re.split(r"[-_=/]+", raw) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


def estimate_tokens(text: str) -> int:
    """Approximate subword token count (~1.33 tokens per English/technical word)."""
    words = len(text.split())
    return max(1, int(math.ceil(words * 1.33)))


def _split_sentences(text: str) -> list[str]:
    """Split prose into sentences without breaking decimals, abbreviations, or Markdown tables."""
    stripped = text.strip()
    if not stripped:
        return []

    # Keep Markdown tables and fenced code blocks intact as single atomic units
    if stripped.startswith("|") or stripped.startswith("```") or stripped.startswith("$$"):
        return [stripped]

    # Split on sentence-ending punctuation followed by whitespace and likely sentence start
    candidates = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'`$*])", stripped)
    sentences: list[str] = []
    for cand in candidates:
        part = cand.strip()
        if not part:
            continue
        if sentences and _ABBREV_PATTERN.search(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences if sentences else [stripped]


def _extract_paragraphs(text: str) -> list[str]:
    """Split section body into paragraphs while preserving fenced code blocks and tables."""
    lines = text.splitlines()
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    in_math = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            current.append(line)
            continue
        if stripped == "$$":
            in_math = not in_math
            current.append(line)
            continue

        if not in_fence and not in_math and stripped == "":
            if current:
                blocks.append("\n".join(current).strip())
                current = []
        else:
            current.append(line)

    if current:
        blocks.append("\n".join(current).strip())

    return [b for b in blocks if b]


def _detect_pdf_heading(line: str) -> bool:
    """Heuristic for section headings in extracted PDF text blocks."""
    cleaned = line.strip()
    if not cleaned or len(cleaned) > 110 or cleaned.endswith("."):
        return False
    # Numbered academic headings like "1. Introduction" or "2.3 Method"
    if re.match(r"^(?:\d+(?:\.\d+)*\.?\s+)[A-Z][A-Za-z0-9\s:()\-/]+$", cleaned):
        return True
    # Short ALL-CAPS heading
    if cleaned.isupper() and 2 <= len(cleaned.split()) <= 10:
        return True
    return False


def parse_document_bytes(filename: str, content: bytes) -> ParsedDocument:
    """Parse PDF, Markdown, or plain-text bytes into structured sections."""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in {"pdf", "md", "txt"}:
        raise ValueError(f"Unsupported file type '.{ext}'. Supported types: .pdf, .md, .txt")

    file_type: FileType = ext  # type: ignore[assignment]
    default_title = Path(filename).stem.replace("_", " ").replace("-", " ").strip().title()

    if file_type == "pdf":
        return _parse_pdf(content, default_title)
    text = content.decode("utf-8", errors="replace")
    if file_type == "md":
        return _parse_markdown(text, default_title)
    return _parse_plain_text(text, default_title)


def _parse_pdf(content: bytes, default_title: str) -> ParsedDocument:
    sections: list[ParsedSection] = []
    full_pages: list[str] = []
    current_heading = "Introduction"
    doc_title = default_title

    with pymupdf.open(stream=content, filetype="pdf") as pdf:
        page_count = max(1, len(pdf))
        meta_title = (pdf.metadata or {}).get("title", "").strip()
        if meta_title and len(meta_title) > 3:
            doc_title = meta_title

        for page_idx, page in enumerate(pdf, start=1):
            page_text = page.get_text("text").strip()
            if not page_text:
                continue
            full_pages.append(page_text)
            page_lines = page_text.splitlines()
            buffer: list[str] = []

            for raw_line in page_lines:
                line = raw_line.strip()
                if _detect_pdf_heading(line):
                    if buffer:
                        sections.append(
                            ParsedSection(
                                heading=current_heading,
                                text="\n".join(buffer).strip(),
                                page_number=page_idx,
                            )
                        )
                        buffer = []
                    current_heading = line
                else:
                    buffer.append(raw_line)

            if buffer:
                sections.append(
                    ParsedSection(
                        heading=current_heading,
                        text="\n".join(buffer).strip(),
                        page_number=page_idx,
                    )
                )

    full_text = "\n\n".join(full_pages).strip()
    if not sections and full_text:
        sections.append(ParsedSection(heading="Document Body", text=full_text, page_number=1))

    return ParsedDocument(
        title=doc_title,
        file_type="pdf",
        page_count=page_count,
        full_text=full_text,
        sections=sections,
    )


def _parse_markdown(text: str, default_title: str) -> ParsedDocument:
    lines = text.splitlines()
    title = default_title
    sections: list[ParsedSection] = []
    h2_heading = ""
    current_heading = "Overview"
    buffer: list[str] = []

    for line in lines:
        h1_match = re.match(r"^#\s+(.+)$", line.strip())
        h2_match = re.match(r"^##\s+(.+)$", line.strip())
        h3_match = re.match(r"^###\s+(.+)$", line.strip())

        if h1_match:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append(ParsedSection(heading=current_heading, text=body, page_number=None))
                buffer = []
            title = h1_match.group(1).strip()
            current_heading = "Overview"
            continue

        if h2_match:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append(ParsedSection(heading=current_heading, text=body, page_number=None))
                buffer = []
            h2_heading = h2_match.group(1).strip()
            current_heading = h2_heading
            continue

        if h3_match:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append(ParsedSection(heading=current_heading, text=body, page_number=None))
                buffer = []
            sub = h3_match.group(1).strip()
            current_heading = f"{h2_heading} > {sub}" if h2_heading else sub
            continue

        buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(ParsedSection(heading=current_heading, text=body, page_number=None))

    if not sections and text.strip():
        sections.append(ParsedSection(heading="Document Body", text=text.strip(), page_number=None))

    return ParsedDocument(
        title=title,
        file_type="md",
        page_count=1,
        full_text=text.strip(),
        sections=sections,
    )


def _parse_plain_text(text: str, default_title: str) -> ParsedDocument:
    cleaned = text.strip()
    sections = [ParsedSection(heading="Document Body", text=cleaned, page_number=None)] if cleaned else []
    return ParsedDocument(
        title=default_title,
        file_type="txt",
        page_count=1,
        full_text=cleaned,
        sections=sections,
    )


def _tail_sentences_overlap(units: list[str], overlap_words: int) -> list[str]:
    """Collect whole trailing sentences/units up to ~overlap_words without breaking mid-sentence."""
    if not units or overlap_words <= 0:
        return []
    selected: list[str] = []
    word_acc = 0
    for unit in reversed(units):
        unit_words = len(unit.split())
        if selected and word_acc + unit_words > overlap_words + 25:
            break
        selected.append(unit)
        word_acc += unit_words
        if word_acc >= overlap_words:
            break
    selected.reverse()
    return selected


def chunk_semantic(
    parsed: ParsedDocument,
    *,
    doc_id: str,
    filename: str,
    target_words: int = 400,
    max_words: int = 450,
    overlap_words: int = 60,
) -> list[Chunk]:
    """Structure-aware semantic chunker preserving headings, paragraphs, and sentence boundaries.

    Prepends `[Document: <title> | Section: <heading>]` context header to `context_text`
    before embedding and BM25 indexing.
    """
    chunks: list[Chunk] = []
    chunk_idx = 0

    for section in parsed.sections:
        paragraphs = _extract_paragraphs(section.text)
        if not paragraphs:
            continue

        # Convert paragraphs into atomic sentence/block units so we never cut mid-sentence
        units: list[str] = []
        for para in paragraphs:
            para_words = len(para.split())
            if para_words <= max_words:
                units.append(para)
            else:
                units.extend(_split_sentences(para))

        current_units: list[str] = []
        current_words = 0

        for unit in units:
            unit_words = len(unit.split())

            # Emit current chunk if adding unit exceeds target/max bounds
            if current_units and (current_words + unit_words > max_words or current_words >= target_words):
                body_text = "\n\n".join(current_units).strip()
                chunks.append(
                    _build_chunk(
                        doc_id=doc_id,
                        filename=filename,
                        title=parsed.title,
                        strategy="semantic",
                        chunk_index=chunk_idx,
                        page_number=section.page_number,
                        section_heading=section.heading,
                        text=body_text,
                        prepend_header=True,
                    )
                )
                chunk_idx += 1

                # Compute sentence-aligned overlap from the previous chunk
                overlap_units = _tail_sentences_overlap(current_units, overlap_words)
                # Ensure we always make forward progress even if a single unit is very large
                if overlap_units == current_units:
                    overlap_units = []
                current_units = list(overlap_units)
                current_words = sum(len(u.split()) for u in current_units)

            current_units.append(unit)
            current_words += unit_words

        if current_units:
            body_text = "\n\n".join(current_units).strip()
            chunks.append(
                _build_chunk(
                    doc_id=doc_id,
                    filename=filename,
                    title=parsed.title,
                    strategy="semantic",
                    chunk_index=chunk_idx,
                    page_number=section.page_number,
                    section_heading=section.heading,
                    text=body_text,
                    prepend_header=True,
                )
            )
            chunk_idx += 1

    return chunks


def chunk_fixed(
    parsed: ParsedDocument,
    *,
    doc_id: str,
    filename: str,
    window_chars: int = 1000,
    overlap_chars: int = 100,
) -> list[Chunk]:
    """Naive fixed-size character-window chunker (baseline for naive_rag ablation)."""
    text = parsed.full_text.strip()
    if not text:
        return []

    step = max(1, window_chars - overlap_chars)
    chunks: list[Chunk] = []
    chunk_idx = 0
    total_len = len(text)

    for start in range(0, total_len, step):
        end = min(total_len, start + window_chars)
        slice_text = text[start:end].strip()
        if not slice_text:
            continue
        chunks.append(
            _build_chunk(
                doc_id=doc_id,
                filename=filename,
                title=parsed.title,
                strategy="fixed",
                chunk_index=chunk_idx,
                page_number=None,
                section_heading="Fixed Window",
                text=slice_text,
                prepend_header=False,
            )
        )
        chunk_idx += 1
        if end >= total_len:
            break

    return chunks


def _build_chunk(
    *,
    doc_id: str,
    filename: str,
    title: str,
    strategy: str,
    chunk_index: int,
    page_number: int | None,
    section_heading: str,
    text: str,
    prepend_header: bool,
) -> Chunk:
    if prepend_header:
        page_suffix = f" | Page: {page_number}" if page_number is not None else ""
        context_text = f"[Document: {title} | Section: {section_heading}{page_suffix}]\n{text}"
    else:
        context_text = text

    return Chunk(
        chunk_id=f"{doc_id}_{strategy}_{chunk_index:04d}",
        doc_id=doc_id,
        filename=filename,
        title=title,
        strategy=strategy,  # type: ignore[arg-type]
        chunk_index=chunk_index,
        page_number=page_number,
        section_heading=section_heading,
        text=text,
        context_text=context_text,
        word_count=len(text.split()),
        char_count=len(text),
        token_estimate=estimate_tokens(context_text),
    )
