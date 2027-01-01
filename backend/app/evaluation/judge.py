"""External LLM-as-a-Judge evaluator applying a uniform rubric across all 5 ablation configs."""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.documents import RetrievedChunk
from app.schemas.evaluation import BenchmarkQuestion, JudgeScore
from app.services.generator import detect_abstention, format_numbered_sources
from app.services.llm_client import GeminiClient, LLMCallMetrics

logger = logging.getLogger(__name__)


class _RawJudgeOutput(BaseModel):
    answer_accuracy: Literal["0.0", "0.5", "1.0"]
    accuracy_reasoning: str
    abstention_detected: bool
    supported_claims: int = Field(..., ge=0)
    partially_supported_claims: int = Field(..., ge=0)
    unsupported_claims: int = Field(..., ge=0)


_JUDGE_SYSTEM_PROMPT = """You are an impartial, mathematically strict academic LLM-as-a-Judge grading RAG and LLM responses.

CRITICAL ANTI-BIAS RULES:
- Ignore answer length, stylistic polish, and verbosity (do NOT reward filler).
- Grade strictly on factual correctness against the Ground Truth Reference Answer and faithfulness against the Provided Evidence Context.

GRADING RUBRIC:
1. For UNANSWERABLE questions (`is_unanswerable=true`):
   - `abstention_detected`: true ONLY if the model clearly refuses to answer due to missing/insufficient information in the documents AND does NOT fabricate or supply guessed numbers/specs.
   - If `abstention_detected=true`: set `answer_accuracy="1.0"`, `supported_claims=1`, `partially_supported_claims=0`, `unsupported_claims=0`.
   - If the model guesses, pulls ungrounded specs from parametric memory, or invents metrics: set `abstention_detected=false`, `answer_accuracy="0.0"`, `supported_claims=0`, `partially_supported_claims=0`, `unsupported_claims=max(1, count of fabricated claims)`.

2. For ANSWERABLE questions (`is_unanswerable=false`):
   - `answer_accuracy`:
     - "1.0": Captures all key facts, formulas, and exact numerical values in the Ground Truth Answer without factual contradiction.
     - "0.5": Partially correct — captures some core facts/numbers but misses a major component (e.g., misses one hop of a multi-hop question or one requested number).
     - "0.0": Incorrect, contradicts ground truth, or falsely abstains when the answer exists.
   - Claim-level faithfulness audit:
     - Decompose the Model Answer into discrete atomic factual claims and count:
       - `supported_claims`: Strictly entailed by the Provided Evidence Context (or, if no retrieval context exists for Plain LLM mode, factually accurate and consistent with the Ground Truth Reference).
       - `partially_supported_claims`: Core idea supported, minor detail imprecise.
       - `unsupported_claims`: Contradicts evidence/ground truth OR fabricates unsupported specifics/numbers.
     - Note: If the model falsely abstains on an answerable question with no fabricated claims, set `answer_accuracy="0.0"`, `abstention_detected=true`, `supported_claims=0`, `partially_supported_claims=0`, `unsupported_claims=0`."""


class EvaluationJudge:
    """Evaluates any config's final answer consistently using structured JSON grading."""

    def __init__(self, llm_client: GeminiClient) -> None:
        self.llm = llm_client

    async def grade(
        self,
        question: BenchmarkQuestion,
        generated_answer: str,
        retrieved_chunks: list[RetrievedChunk],
        *,
        is_plain_llm: bool = False,
    ) -> tuple[JudgeScore, LLMCallMetrics | None]:
        """Grade answer accuracy, abstention correctness, faithfulness, and hallucination rate."""
        cleaned_answer = generated_answer.strip()
        heuristic_abstention = detect_abstention(cleaned_answer)

        # Fast deterministic path for clean short abstentions on unanswerable traps
        if question.is_unanswerable and heuristic_abstention and len(cleaned_answer.split()) <= 35:
            return (
                JudgeScore(
                    answer_accuracy=1.0,
                    accuracy_reasoning="Cleanly abstained on unanswerable question without fabricating claims.",
                    abstention_detected=True,
                    abstention_correct=True,
                    faithfulness_score=1.0,
                    hallucination_rate=0.0,
                    supported_claims=0,
                    partially_supported_claims=0,
                    unsupported_claims=0,
                    total_claims=0,
                ),
                None,
            )

        if is_plain_llm or not retrieved_chunks:
            evidence_block = (
                "PLAIN LLM MODE (No retrieved chunks). Audit factual claims against the "
                "Ground Truth Reference Answer below; mark fabricated or contradicting claims UNSUPPORTED."
            )
        else:
            evidence_block = format_numbered_sources(retrieved_chunks)

        prompt = (
            f"Question ID: {question.id} | Category: {question.category} | "
            f"is_unanswerable: {str(question.is_unanswerable).lower()}\n\n"
            f"Question:\n{question.question}\n\n"
            f"Ground Truth Reference Answer:\n{question.ground_truth_answer}\n\n"
            f"Provided Evidence Context:\n{evidence_block}\n\n"
            f"Model Answer to Grade:\n{cleaned_answer}\n\n"
            f"Return the structured grading JSON."
        )

        # Prefer strong model for judging to reduce self-enhancement bias; fall back to fast model if unavailable
        try:
            raw, metrics = await self.llm.generate_structured(
                prompt=prompt,
                response_schema=_RawJudgeOutput,
                system_instruction=_JUDGE_SYSTEM_PROMPT,
                model=self.llm.strong_model,
                temperature=0.0,
                max_output_tokens=1024,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Strong judge model %s failed (%s); falling back to %s.",
                self.llm.strong_model,
                exc,
                self.llm.fast_model,
            )
            raw, metrics = await self.llm.generate_structured(
                prompt=prompt,
                response_schema=_RawJudgeOutput,
                system_instruction=_JUDGE_SYSTEM_PROMPT,
                model=self.llm.fast_model,
                temperature=0.0,
                max_output_tokens=1024,
            )

        abstention_detected = raw.abstention_detected or (
            heuristic_abstention and len(cleaned_answer.split()) <= 35
        )
        acc = float(raw.answer_accuracy)

        supported = raw.supported_claims
        partial = raw.partially_supported_claims
        unsupported = raw.unsupported_claims
        total = supported + partial + unsupported

        if question.is_unanswerable:
            abstention_correct = bool(abstention_detected and unsupported == 0)
            if abstention_correct:
                acc = 1.0
                faithfulness = 1.0
                hallucination = 0.0
            else:
                acc = 0.0
                if total == 0:
                    unsupported = 1
                    total = 1
                faithfulness = round((supported + 0.5 * partial) / total, 4)
                hallucination = round(unsupported / total, 4)
        else:
            abstention_correct = None
            if total == 0:
                if abstention_detected:
                    faithfulness = 1.0
                    hallucination = 0.0
                else:
                    faithfulness = acc
                    hallucination = round(1.0 - acc, 4)
            else:
                faithfulness = round((supported + 0.5 * partial) / total, 4)
                hallucination = round(unsupported / total, 4)

        return (
            JudgeScore(
                answer_accuracy=acc,
                accuracy_reasoning=raw.accuracy_reasoning.strip(),
                abstention_detected=abstention_detected,
                abstention_correct=abstention_correct,
                faithfulness_score=faithfulness,
                hallucination_rate=hallucination,
                supported_claims=supported,
                partially_supported_claims=partial,
                unsupported_claims=unsupported,
                total_claims=total,
            ),
            metrics,
        )
