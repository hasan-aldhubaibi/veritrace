"""Stage 5: Grounded Cited Answer Generator and Plain LLM Baseline Generator."""

from __future__ import annotations

import re

from app.schemas.documents import RetrievedChunk
from app.services.llm_client import GeminiClient, LLMCallMetrics

CANONICAL_ABSTENTION = (
    "The provided documents do not contain sufficient information to answer this question."
)

_ABSTENTION_PATTERNS = (
    re.compile(r"do\s+not\s+contain\s+(?:sufficient\s+)?information", re.IGNORECASE),
    re.compile(r"does\s+not\s+contain\s+(?:sufficient\s+)?information", re.IGNORECASE),
    re.compile(r"insufficient\s+information\s+to\s+answer", re.IGNORECASE),
    re.compile(r"not\s+(?:mentioned|specified|provided|reported|found|included)\s+in\s+the\s+(?:provided\s+)?(?:documents|sources|corpus|context)", re.IGNORECASE),
    re.compile(r"cannot\s+(?:be\s+answered|answer\s+this\s+question)\s+(?:from|based\s+on)\s+the\s+(?:provided\s+)?(?:documents|sources|context)", re.IGNORECASE),
    re.compile(r"no\s+(?:information|evidence|data)\s+(?:is\s+)?(?:provided|available|found)\s+in\s+the\s+(?:provided\s+)?(?:documents|sources|corpus|context)", re.IGNORECASE),
)

_PLAIN_LLM_SYSTEM_PROMPT = """You are a helpful AI assistant answering technical questions about Large Language Models.
Provide a concise, direct, factual answer to the user's question."""

_GROUNDED_RAG_SYSTEM_PROMPT = f"""You are VeriTrace, a strictly grounded scientific RAG answer generator.

NON-NEGOTIABLE GROUNDING RULES:
1. Answer ONLY using facts, equations, numbers, and relationships EXPLICITLY present in the numbered source passages [1]..[N] below.
2. NEVER use outside parametric memory, guesses, or unstated background knowledge.
3. Attach inline numeric citations like [1] or [1][3] to EVERY factual sentence or bullet item.
4. FORMATTING FOR READABILITY: For multi-part explanations, comparisons, or quantitative derivations, use clean **bold section headers** and **scannable bullet points** (matching a crisp technical summary layout). Keep short single-fact answers concise. Preserve exact numerical values and LaTeX equations verbatim.
5. CRITICAL ABSTENTION RULE: If the provided sources do NOT contain the specific answer asked by the user—or if the system flags INSUFFICIENT_EVIDENCE=TRUE—respond with ONLY this exact sentence and nothing else:
"{CANONICAL_ABSTENTION}"
Do NOT speculate, do NOT provide answers from outside knowledge, and do NOT cite irrelevant sources when abstaining."""


def detect_abstention(text: str) -> bool:
    """Detect whether a model response abstained due to missing corpus evidence."""
    cleaned = text.strip()
    if not cleaned:
        return True
    return any(pattern.search(cleaned) for pattern in _ABSTENTION_PATTERNS)


def format_numbered_sources(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with 1-based citation tags and provenance headers."""
    parts: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        page_str = f" | Page {ch.page_number}" if ch.page_number is not None else ""
        grade_str = f" | CRAG: {ch.crag_grade}" if ch.crag_grade else ""
        parts.append(
            f"[{idx}] Source: {ch.filename} | Section: {ch.section_heading}{page_str}{grade_str}\n"
            f"{ch.text}"
        )
    return "\n\n---\n\n".join(parts)


class AnswerGenerator:
    """Generates either Plain LLM baseline answers or strictly cited RAG answers."""

    def __init__(self, llm_client: GeminiClient) -> None:
        self.llm = llm_client

    async def _generate_with_strong_fallback(
        self,
        prompt: str,
        *,
        system_instruction: str,
        temperature: float,
        max_output_tokens: int,
    ) -> tuple[str, LLMCallMetrics]:
        """Prefer strong_model for final synthesis, falling back to fast_model if distinct and failing."""
        try:
            return await self.llm.generate_text(
                prompt=prompt,
                system_instruction=system_instruction,
                model=self.llm.strong_model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        except Exception:  # noqa: BLE001
            if self.llm.strong_model == self.llm.fast_model:
                raise
            return await self.llm.generate_text(
                prompt=prompt,
                system_instruction=system_instruction,
                model=self.llm.fast_model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )

    async def generate_plain(self, query: str) -> tuple[str, LLMCallMetrics]:
        """Plain LLM mode (`mode='plain_llm'`): raw Gemini knowledge with zero retrieval."""
        return await self._generate_with_strong_fallback(
            prompt=query.strip(),
            system_instruction=_PLAIN_LLM_SYSTEM_PROMPT,
            temperature=0.2,
            max_output_tokens=1024,
        )

    async def generate_hybrid_assistant(self, query: str) -> tuple[str, LLMCallMetrics]:
        """Hybrid assistant fallback for out-of-scope queries when `grounding_mode='hybrid_assistant'`."""
        return await self._generate_with_strong_fallback(
            prompt=query.strip(),
            system_instruction=(
                "You are a helpful, accurate AI assistant. The user's question is outside the uploaded "
                "document corpus. Answer it clearly and concisely from general knowledge without "
                "claiming that it came from the uploaded documents."
            ),
            temperature=0.2,
            max_output_tokens=1024,
        )

    async def generate_grounded(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        insufficient_evidence: bool = False,
    ) -> tuple[str, LLMCallMetrics]:
        """RAG mode: strictly grounded answer with inline [1]..[N] citations."""
        if not chunks:
            prompt = (
                f"INSUFFICIENT_EVIDENCE=TRUE\n"
                f"Retrieved Sources: NONE\n\n"
                f"User Question:\n{query.strip()}\n\n"
                f"Follow the abstention rule strictly."
            )
        else:
            flag = "TRUE" if insufficient_evidence else "FALSE"
            sources_block = format_numbered_sources(chunks)
            prompt = (
                f"INSUFFICIENT_EVIDENCE={flag}\n\n"
                f"Retrieved Sources:\n{sources_block}\n\n"
                f"User Question:\n{query.strip()}\n\n"
                f"Write a strictly grounded answer citing [1]..[{len(chunks)}], "
                f"or output the exact abstention statement if the sources do not answer the question."
            )

        return await self._generate_with_strong_fallback(
            prompt=prompt,
            system_instruction=_GROUNDED_RAG_SYSTEM_PROMPT,
            temperature=0.1,
            max_output_tokens=1024,
        )
