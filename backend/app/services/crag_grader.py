"""Stage 4: Corrective RAG (CRAG) Relevance Grader and Corrective Query Rewriter."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.documents import RetrievedChunk
from app.schemas.pipeline import ChunkGrade, CragEvaluation
from app.services.llm_client import GeminiClient, LLMCallMetrics


class _CragGradesResponse(BaseModel):
    grades: list[ChunkGrade] = Field(..., min_length=1)


class _RewrittenQueryResponse(BaseModel):
    rewritten_query: str = Field(..., min_length=3)
    missing_aspects: str


_GRADER_SYSTEM_PROMPT = """You are a strict Corrective RAG (CRAG) Evidence Relevance Grader.
Given a user question and numbered candidate passages [1]..[N], grade EVERY passage independently:
- "RELEVANT": Directly contains concrete facts, definitions, formulas, or numbers needed to answer the question (or a required part of a multi-hop question).
- "AMBIGUOUS": Topically related to the general domain, but lacks the specific facts, entities, or numbers asked for by the user.
- "IRRELEVANT": Does not answer the question or discusses a different model/method/entity than asked (for example, if the user asks about Llama-4 Scout, GPT-4 pretraining schedule, HyperRAG-v3, Claude 3.7 Sonnet, or DeepSeek-V3 and the chunk does not mention that specific entity/metric at all, mark it IRRELEVANT!).

Be strict and honest: superficial keyword overlap without actual answer evidence is IRRELEVANT or AMBIGUOUS, never RELEVANT."""

_REWRITER_SYSTEM_PROMPT = """You are a Corrective RAG (CRAG) Query Rewriter.
The initial retrieval did not obtain sufficient evidence for the user's question.
Inspect the original question and the initial chunk grading reasons, identify what specific concepts, formulas, or second-hop entities were missed, and write ONE sharper, keyword-enriched retrieval query designed to surface the missing passages from an academic LLM corpus. Do not invent fake facts."""


def _format_chunks_for_grading(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        blocks.append(
            f"[{idx}] Document: {ch.filename} | Section: {ch.section_heading}\n"
            f"{ch.text[:1400]}"
        )
    return "\n\n---\n\n".join(blocks)


class CragGrader:
    """Grades chunk relevance, computes evidence sufficiency, and rewrites weak queries."""

    def __init__(self, llm_client: GeminiClient) -> None:
        self.llm = llm_client

    async def grade_chunks(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[CragEvaluation, LLMCallMetrics | None]:
        """Grade every candidate chunk and compute evidence_sufficiency_score."""
        if not chunks:
            return (
                CragEvaluation(
                    grades=[],
                    evidence_sufficiency_score=0.0,
                    relevant_count=0,
                    ambiguous_count=0,
                    irrelevant_count=0,
                    insufficient_evidence=True,
                ),
                None,
            )

        prompt = (
            f"User Question:\n{query.strip()}\n\n"
            f"Candidate Passages:\n{_format_chunks_for_grading(chunks)}\n\n"
            f"Return a grade for every passage index 1 through {len(chunks)}."
        )
        raw, metrics = await self.llm.generate_structured(
            prompt=prompt,
            response_schema=_CragGradesResponse,
            system_instruction=_GRADER_SYSTEM_PROMPT,
            model=self.llm.fast_model,
            temperature=0.0,
            max_output_tokens=1024,
        )

        # Normalize grades to cover indices 1..len(chunks) deterministically
        grade_by_idx: dict[int, ChunkGrade] = {}
        for g in raw.grades:
            if 1 <= g.chunk_index <= len(chunks) and g.chunk_index not in grade_by_idx:
                grade_by_idx[g.chunk_index] = g

        ordered_grades: list[ChunkGrade] = []
        for idx in range(1, len(chunks) + 1):
            g = grade_by_idx.get(idx)
            if g is None:
                g = ChunkGrade(
                    chunk_index=idx,
                    grade="AMBIGUOUS",
                    reason="No explicit grader entry; defaulted conservatively to AMBIGUOUS.",
                )
            ordered_grades.append(g)
            # Attach grades directly onto RetrievedChunk objects for Glass-Box UI
            chunks[idx - 1].crag_grade = g.grade
            chunks[idx - 1].crag_reason = g.reason

        relevant_count = sum(1 for g in ordered_grades if g.grade == "RELEVANT")
        ambiguous_count = sum(1 for g in ordered_grades if g.grade == "AMBIGUOUS")
        irrelevant_count = sum(1 for g in ordered_grades if g.grade == "IRRELEVANT")
        sufficiency = round((relevant_count + 0.5 * ambiguous_count) / len(ordered_grades), 4)

        rerank_scores = [c.rerank_score for c in chunks if c.rerank_score is not None]
        max_rerank = max(rerank_scores) if rerank_scores else 1.0
        insufficient = (relevant_count == 0 and max_rerank < 0.20) or (
            relevant_count == 0 and ambiguous_count == 0
        )

        return (
            CragEvaluation(
                grades=ordered_grades,
                evidence_sufficiency_score=sufficiency,
                relevant_count=relevant_count,
                ambiguous_count=ambiguous_count,
                irrelevant_count=irrelevant_count,
                triggered_rewrite=False,
                rewritten_query=None,
                insufficient_evidence=insufficient,
            ),
            metrics,
        )

    async def rewrite_query(
        self,
        original_query: str,
        chunks: list[RetrievedChunk],
        evaluation: CragEvaluation,
    ) -> tuple[str, LLMCallMetrics]:
        """Generate a sharper, keyword-enriched query targeting missing evidence."""
        grade_lines = [
            f"- [{g.chunk_index}] {g.grade} ({chunks[g.chunk_index - 1].filename} - "
            f"{chunks[g.chunk_index - 1].section_heading}): {g.reason}"
            for g in evaluation.grades
            if 1 <= g.chunk_index <= len(chunks)
        ]
        prompt = (
            f"Original Question:\n{original_query.strip()}\n\n"
            f"Initial Retrieval Grades (sufficiency={evaluation.evidence_sufficiency_score:.2f}):\n"
            + "\n".join(grade_lines)
            + "\n\nProduce a sharper rewritten search query targeting the missing evidence."
        )
        res, metrics = await self.llm.generate_structured(
            prompt=prompt,
            response_schema=_RewrittenQueryResponse,
            system_instruction=_REWRITER_SYSTEM_PROMPT,
            model=self.llm.fast_model,
            temperature=0.0,
            max_output_tokens=256,
        )
        return res.rewritten_query.strip(), metrics
