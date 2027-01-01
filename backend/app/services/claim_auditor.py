"""Stages 6 & 7: Atomic Claim Decomposition, Evidence Verifier, and Self-Correction Loop."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from pydantic import BaseModel, Field

from app.schemas.documents import RetrievedChunk
from app.schemas.pipeline import AuditReport, VerifiedClaim
from app.services.generator import CANONICAL_ABSTENTION, detect_abstention, format_numbered_sources
from app.services.llm_client import GeminiClient, LLMCallMetrics


class _RawAuditOutput(BaseModel):
    is_abstention: bool
    claims: list[VerifiedClaim] = Field(default_factory=list)


_AUDITOR_SYSTEM_PROMPT = """You are VeriTrace's Atomic Claim Decomposition & Hallucination Auditor (FactScore-style NLI verifier).

Given a User Question, numbered Retrieved Sources [1]..[N], and a Draft Answer:
1. First check whether the Draft Answer is a clean abstention stating that the provided documents do not contain sufficient information to answer the question (with NO fabricated facts). If so, set `is_abstention=true` and `claims=[]`.
2. Otherwise, set `is_abstention=false` and decompose the Draft Answer into minimal, self-contained atomic factual claims (typically 2 to 10 claims covering every factual statement in the answer).
3. For EACH atomic claim, verify it strictly against ONLY the provided Retrieved Sources [1]..[N]:
   - "SUPPORTED": Every entity, number, formula, and relationship in the claim is explicitly entailed by the cited/supporting source chunk.
   - "PARTIALLY_SUPPORTED": The core idea is present in a source chunk, but a detail, number, scope, or qualifier is imprecise or only partly stated.
   - "UNSUPPORTED": The claim contradicts the sources (intrinsic hallucination), fabricates details not present in any source chunk (extrinsic hallucination), or cites facts from outside memory.
4. For every SUPPORTED or PARTIALLY_SUPPORTED claim:
   - Set `supporting_chunk_index` to the 1-based source number (1..N) that best entails the claim.
   - Copy `supporting_quote` as an EXACT VERBATIM contiguous substring (10 to 35 words) directly from that source chunk's text so the UI can highlight it verbatim!
5. For UNSUPPORTED claims: set `supporting_chunk_index=null` and `supporting_quote=null`.
6. Provide a concise `explanation` and calibrated `confidence` in [0.0, 1.0]."""

_SELF_CORRECTION_SYSTEM_PROMPT = f"""You are VeriTrace's Self-Correction Regenerator (Stage 7).
You receive:
- The User Question
- The numbered Retrieved Sources [1]..[N]
- An Initial Draft Answer
- An Auditor Feedback Report listing exact UNSUPPORTED and PARTIALLY_SUPPORTED claims.

Your job is to regenerate a STRICTLY FAITHFUL final answer that:
1. Retains ALL SUPPORTED facts and their accurate inline numeric citations [1]..[N].
2. Fixes or completely removes EVERY UNSUPPORTED claim so ZERO hallucinations remain.
3. Tightens any PARTIALLY_SUPPORTED claims to match the exact verbatim facts and numbers in the sources.
4. Adds ZERO new unverified claims or outside parametric knowledge.
5. If removing unsupported claims leaves no valid evidence answering the question, output ONLY:
"{CANONICAL_ABSTENTION}" """


def _align_verbatim_quote(quote: str | None, chunk_text: str) -> str | None:
    """Ensure supporting_quote matches an exact contiguous substring in chunk_text for UI highlighting."""
    if not quote or not chunk_text:
        return None
    cleaned = quote.strip().strip("\"'")
    if len(cleaned) < 4:
        return None

    # Exact case-insensitive substring match -> return exact casing from chunk
    lower_chunk = chunk_text.lower()
    pos = lower_chunk.find(cleaned.lower())
    if pos != -1:
        return chunk_text[pos : pos + len(cleaned)]

    # Whitespace-normalized match
    tokens = [re.escape(tok) for tok in cleaned.split() if tok]
    if tokens:
        pattern = re.compile(r"\s+".join(tokens), re.IGNORECASE)
        match = pattern.search(chunk_text)
        if match:
            return match.group(0)

    # Best matching sentence/clause from chunk via SequenceMatcher
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", chunk_text) if len(s.strip()) >= 12]
    best_sent = None
    best_ratio = 0.0
    for sent in sentences:
        ratio = SequenceMatcher(None, cleaned.lower(), sent.lower()).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_sent = sent
    if best_sent and best_ratio >= 0.45:
        return best_sent[:220]
    return cleaned


def build_audit_report(
    *,
    claims: list[VerifiedClaim],
    is_abstention: bool,
    chunks: list[RetrievedChunk],
) -> AuditReport:
    """Deterministically compute AuditReport counts, faithfulness_score, and hallucination_rate."""
    normalized_claims: list[VerifiedClaim] = []
    for idx, claim in enumerate(claims, start=1):
        chunk_idx = claim.supporting_chunk_index
        quote = claim.supporting_quote
        if claim.verdict == "UNSUPPORTED":
            chunk_idx = None
            quote = None
        elif chunk_idx is not None and 1 <= chunk_idx <= len(chunks):
            quote = _align_verbatim_quote(quote, chunks[chunk_idx - 1].text)
        else:
            chunk_idx = None
            quote = None

        normalized_claims.append(
            VerifiedClaim(
                claim_id=idx,
                claim_text=claim.claim_text.strip(),
                verdict=claim.verdict,
                confidence=round(max(0.0, min(1.0, float(claim.confidence))), 3),
                supporting_chunk_index=chunk_idx,
                supporting_quote=quote,
                explanation=claim.explanation.strip(),
            )
        )

    supported = sum(1 for c in normalized_claims if c.verdict == "SUPPORTED")
    partial = sum(1 for c in normalized_claims if c.verdict == "PARTIALLY_SUPPORTED")
    unsupported = sum(1 for c in normalized_claims if c.verdict == "UNSUPPORTED")
    total = len(normalized_claims)

    if total == 0:
        if is_abstention:
            faithfulness = 1.0
            hallucination = 0.0
        else:
            faithfulness = 0.0
            hallucination = 1.0
    else:
        faithfulness = round((supported + 0.5 * partial) / total, 4)
        hallucination = round(unsupported / total, 4)

    return AuditReport(
        claims=normalized_claims,
        supported_count=supported,
        partially_supported_count=partial,
        unsupported_count=unsupported,
        faithfulness_score=faithfulness,
        hallucination_rate=hallucination,
        is_abstention=is_abstention and unsupported == 0,
    )


class ClaimAuditor:
    """Executes Stage 6 (Atomic Claim Verification) and Stage 7 (Self-Correction Regeneration)."""

    def __init__(self, llm_client: GeminiClient) -> None:
        self.llm = llm_client

    async def audit(
        self,
        query: str,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[AuditReport, LLMCallMetrics | None]:
        """Decompose answer into atomic claims and audit every claim against retrieved chunks."""
        cleaned = answer.strip()
        if detect_abstention(cleaned) and len(cleaned.split()) <= 35:
            return (
                AuditReport(
                    claims=[],
                    supported_count=0,
                    partially_supported_count=0,
                    unsupported_count=0,
                    faithfulness_score=1.0,
                    hallucination_rate=0.0,
                    is_abstention=True,
                ),
                None,
            )

        sources_block = (
            format_numbered_sources(chunks)
            if chunks
            else "NO RETRIEVED SOURCES AVAILABLE."
        )
        prompt = (
            f"User Question:\n{query.strip()}\n\n"
            f"Retrieved Sources:\n{sources_block}\n\n"
            f"Draft Answer to Audit:\n{cleaned}\n\n"
            f"Decompose into atomic claims and verify every claim strictly against the sources."
        )
        raw, metrics = await self.llm.generate_structured(
            prompt=prompt,
            response_schema=_RawAuditOutput,
            system_instruction=_AUDITOR_SYSTEM_PROMPT,
            model=self.llm.fast_model,
            temperature=0.0,
            max_output_tokens=4096,
        )
        is_abs = raw.is_abstention or (detect_abstention(cleaned) and len(raw.claims) == 0)
        report = build_audit_report(claims=raw.claims, is_abstention=is_abs, chunks=chunks)
        return report, metrics

    async def self_correct(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        initial_draft: str,
        initial_audit: AuditReport,
    ) -> tuple[str, LLMCallMetrics]:
        """Stage 7: Regenerate a strictly grounded answer removing/fixing flagged hallucinations."""
        flagged_lines: list[str] = []
        supported_lines: list[str] = []

        for claim in initial_audit.claims:
            if claim.verdict in {"UNSUPPORTED", "PARTIALLY_SUPPORTED"}:
                flagged_lines.append(
                    f"- [{claim.verdict}] \"{claim.claim_text}\" -> Auditor reason: {claim.explanation}"
                )
            else:
                src = f"[{claim.supporting_chunk_index}]" if claim.supporting_chunk_index else ""
                supported_lines.append(f"- [SUPPORTED {src}] \"{claim.claim_text}\"")

        sources_block = (
            format_numbered_sources(chunks)
            if chunks
            else "NO RETRIEVED SOURCES AVAILABLE."
        )
        prompt = (
            f"User Question:\n{query.strip()}\n\n"
            f"Retrieved Sources:\n{sources_block}\n\n"
            f"Initial Draft Answer:\n{initial_draft.strip()}\n\n"
            f"Flagged Claims Requiring Removal or Correction:\n"
            + ("\n".join(flagged_lines) if flagged_lines else "- None")
            + "\n\nVerified Supported Claims to Preserve:\n"
            + ("\n".join(supported_lines) if supported_lines else "- None")
            + "\n\nWrite the corrected, strictly grounded final answer with inline citations."
        )

        return await self.llm.generate_text(
            prompt=prompt,
            system_instruction=_SELF_CORRECTION_SYSTEM_PROMPT,
            model=self.llm.fast_model,
            temperature=0.05,
            max_output_tokens=1024,
        )
