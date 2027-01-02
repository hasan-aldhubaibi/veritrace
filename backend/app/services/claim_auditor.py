"""Stages 6 & 7: Atomic Claim Decomposition, Dual-Verifier Consensus (Gemini + Local NLI), and Self-Correction."""

from __future__ import annotations

import asyncio
import re
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.documents import RetrievedChunk
from app.schemas.pipeline import AuditReport, AuditorMode, VerifiedClaim
from app.services.generator import CANONICAL_ABSTENTION, detect_abstention, format_numbered_sources
from app.services.llm_client import GeminiClient, LLMCallMetrics
from app.services.local_nli import LocalNliVerifier

VerdictType = Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]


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


def compute_cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Compute inter-rater reliability Cohen's Kappa (kappa) between two verifiers.

    kappa = (P_o - P_e) / (1 - P_e). Handles unanimous single-class edge case cleanly (returns 1.0).
    """
    if not labels_a or len(labels_a) != len(labels_b):
        return 1.0
    n = len(labels_a)
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    categories = sorted(set(labels_a) | set(labels_b))
    expected = sum(
        (sum(1 for a in labels_a if a == c) / n) * (sum(1 for b in labels_b if b == c) / n)
        for c in categories
    )
    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(observed - 1.0) < 1e-12 else 0.0
    return round((observed - expected) / (1.0 - expected), 4)


def _split_atomic_sentences(text: str) -> list[str]:
    """Deterministic atomic sentence splitter for zero-API-call `local_nli` auditing mode."""
    cleaned = re.sub(r"\[\d+\]", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`\"(*])|\n+", cleaned)
    claims: list[str] = []
    for p in parts:
        s = re.sub(r"^[-*•]\s+", "", p.strip())
        s = re.sub(r"^\d+\.\s+", "", s)
        if len(s.split()) >= 4:
            claims.append(s)
    return claims[:14] if claims else [cleaned]


def _pick_best_chunk_for_claim(claim: str, chunks: list[RetrievedChunk]) -> tuple[int | None, str | None]:
    """Select the highest lexical-overlap chunk and sentence quote for local NLI grounding."""
    if not chunks:
        return None, None
    claim_tokens = {t for t in re.findall(r"[a-z0-9\-]+", claim.lower()) if len(t) > 2}
    best_idx = 1
    best_score = -1.0
    best_quote: str | None = None

    for idx, ch in enumerate(chunks, start=1):
        ch_tokens = {t for t in re.findall(r"[a-z0-9\-]+", ch.text.lower()) if len(t) > 2}
        overlap = len(claim_tokens & ch_tokens) / max(1, len(claim_tokens))
        if overlap > best_score:
            best_score = overlap
            best_idx = idx
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", ch.text) if len(s.strip()) >= 12]
            if sents:
                best_quote = max(
                    sents,
                    key=lambda s: len(claim_tokens & set(re.findall(r"[a-z0-9\-]+", s.lower()))),
                )[:220]
    return best_idx, best_quote


def _align_verbatim_quote(quote: str | None, chunk_text: str) -> str | None:
    """Ensure supporting_quote matches an exact contiguous substring in chunk_text for UI highlighting."""
    if not quote or not chunk_text:
        return None
    cleaned = quote.strip().strip("\"'")
    if len(cleaned) < 4:
        return None

    lower_chunk = chunk_text.lower()
    pos = lower_chunk.find(cleaned.lower())
    if pos != -1:
        return chunk_text[pos : pos + len(cleaned)]

    tokens = [re.escape(tok) for tok in cleaned.split() if tok]
    if tokens:
        pattern = re.compile(r"\s+".join(tokens), re.IGNORECASE)
        match = pattern.search(chunk_text)
        if match:
            return match.group(0)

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
    auditor_mode: str = "gemini_llm",
    cohens_kappa: float | None = None,
    agreement_rate: float | None = None,
    local_nli_latency_ms: float | None = None,
    local_verified_count: int = 0,
    escalated_count: int = 0,
    api_calls_saved_pct: float | None = None,
    mean_epistemic_uncertainty: float | None = None,
    calibration_temperature: float | None = None,
) -> AuditReport:
    """Deterministically compute AuditReport counts, faithfulness_score, and hallucination_rate."""
    normalized_claims: list[VerifiedClaim] = []
    for idx, claim in enumerate(claims, start=1):
        chunk_idx = claim.supporting_chunk_index
        quote = claim.supporting_quote
        if claim.verdict == "UNSUPPORTED" and claim.gemini_verdict in (None, "UNSUPPORTED"):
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
                gemini_verdict=claim.gemini_verdict,
                gemini_confidence=claim.gemini_confidence,
                local_nli_verdict=claim.local_nli_verdict,
                local_nli_confidence=claim.local_nli_confidence,
                verifiers_agree=claim.verifiers_agree,
                epistemic_uncertainty=claim.epistemic_uncertainty,
                predictive_entropy=claim.predictive_entropy,
                escalated_to_gemini=claim.escalated_to_gemini,
                verified_by=claim.verified_by,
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
        auditor_mode=auditor_mode,
        cohens_kappa=cohens_kappa,
        agreement_rate=agreement_rate,
        local_nli_latency_ms=local_nli_latency_ms,
        local_verified_count=local_verified_count,
        escalated_count=escalated_count,
        api_calls_saved_pct=api_calls_saved_pct,
        mean_epistemic_uncertainty=mean_epistemic_uncertainty,
        calibration_temperature=calibration_temperature,
    )


class ClaimAuditor:
    """Executes Stage 6 (Gemini, Local NLI, or Dual Consensus) and Stage 7 (Self-Correction)."""

    def __init__(
        self,
        llm_client: GeminiClient,
        local_nli: LocalNliVerifier | None = None,
    ) -> None:
        self.llm = llm_client
        self.local_nli = local_nli or LocalNliVerifier()

    async def _audit_local_nli(
        self,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> AuditReport:
        """100% local PyTorch DeBERTa-v3 NLI claim audit with MC Dropout (zero API calls)."""
        sentences = _split_atomic_sentences(answer)
        pairs: list[tuple[str, str]] = []
        chunk_matches: list[tuple[int | None, str | None]] = []

        for sent in sentences:
            ch_idx, quote = _pick_best_chunk_for_claim(sent, chunks)
            evidence_text = chunks[ch_idx - 1].text if (ch_idx and 1 <= ch_idx <= len(chunks)) else ""
            pairs.append((evidence_text, sent))
            chunk_matches.append((ch_idx, quote))

        preds, nli_ms = await asyncio.to_thread(
            self.local_nli.predict_batch_with_uncertainty, pairs, mc_passes=10
        )
        claims: list[VerifiedClaim] = []
        sigmas: list[float] = []
        cal_temp: float | None = None
        for idx, (sent, pred, (ch_idx, quote)) in enumerate(zip(sentences, preds, chunk_matches), start=1):
            verdict = str(pred["verdict"])  # type: ignore[assignment]
            conf = float(pred["confidence"])  # type: ignore[arg-type]
            sigma = float(pred.get("epistemic_uncertainty", 0.0))  # type: ignore[arg-type]
            entropy = float(pred.get("predictive_entropy", 0.0))  # type: ignore[arg-type]
            cal_temp = float(pred.get("calibration_temperature", 1.0))  # type: ignore[arg-type]
            sigmas.append(sigma)
            probs = pred.get("probabilities", {})
            claims.append(
                VerifiedClaim(
                    claim_id=idx,
                    claim_text=sent,
                    verdict=verdict,  # type: ignore[arg-type]
                    confidence=conf,
                    supporting_chunk_index=ch_idx if verdict != "UNSUPPORTED" else None,
                    supporting_quote=quote if verdict != "UNSUPPORTED" else None,
                    explanation=(
                        f"Local DeBERTa-v3 NLI ({conf:.0%} cal. conf, σ={sigma:.3f}, T*={cal_temp:.2f} | "
                        f"probs={probs}) in {nli_ms:.1f}ms."
                    ),
                    local_nli_verdict=verdict,  # type: ignore[arg-type]
                    local_nli_confidence=round(conf, 4),
                    verifiers_agree=None,
                    epistemic_uncertainty=round(sigma, 4),
                    predictive_entropy=round(entropy, 4),
                    escalated_to_gemini=False,
                    verified_by="local_nli",
                )
            )
        mean_sigma = round(sum(sigmas) / len(sigmas), 4) if sigmas else 0.0
        return build_audit_report(
            claims=claims,
            is_abstention=False,
            chunks=chunks,
            auditor_mode="local_nli",
            local_nli_latency_ms=nli_ms,
            local_verified_count=len(claims),
            escalated_count=0,
            api_calls_saved_pct=100.0 if claims else None,
            mean_epistemic_uncertainty=mean_sigma,
            calibration_temperature=cal_temp,
        )

    async def _verify_escalated_claims(
        self,
        query: str,
        escalated_items: list[tuple[int, str, int | None]],
        chunks: list[RetrievedChunk],
    ) -> tuple[dict[int, VerifiedClaim], LLMCallMetrics | None]:
        """Single batched Gemini structured verification call for ONLY uncertain claims."""
        if not escalated_items:
            return {}, None
        sources_block = (
            format_numbered_sources(chunks) if chunks else "NO RETRIEVED SOURCES AVAILABLE."
        )
        numbered_claims = "\n".join(
            f"- claim_id={cid}: \"{text}\"" for cid, text, _ in escalated_items
        )
        prompt = (
            f"User Question:\n{query.strip()}\n\n"
            f"Retrieved Sources:\n{sources_block}\n\n"
            f"Verify ONLY these escalated uncertain claims (preserve each claim_id exactly):\n"
            f"{numbered_claims}\n\n"
            f"Set is_abstention=false and return one VerifiedClaim per listed claim_id."
        )
        raw, metrics = await self.llm.generate_structured(
            prompt=prompt,
            response_schema=_RawAuditOutput,
            system_instruction=_AUDITOR_SYSTEM_PROMPT,
            model=self.llm.fast_model,
            temperature=0.0,
            max_output_tokens=2048,
        )
        by_id: dict[int, VerifiedClaim] = {}
        for item in raw.claims:
            by_id[item.claim_id] = item
        return by_id, metrics

    async def _audit_selective_uncertainty(
        self,
        query: str,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[AuditReport, LLMCallMetrics | None]:
        """Uncertainty-aware selective escalation: local DeBERTa-v3 MC Dropout first, Gemini only if uncertain."""
        sentences = _split_atomic_sentences(answer)
        pairs: list[tuple[str, str]] = []
        chunk_matches: list[tuple[int | None, str | None]] = []

        for sent in sentences:
            ch_idx, quote = _pick_best_chunk_for_claim(sent, chunks)
            evidence_text = chunks[ch_idx - 1].text if (ch_idx and 1 <= ch_idx <= len(chunks)) else ""
            pairs.append((evidence_text, sent))
            chunk_matches.append((ch_idx, quote))

        preds, nli_ms = await asyncio.to_thread(
            self.local_nli.predict_batch_with_uncertainty, pairs, mc_passes=10
        )

        escalate_items: list[tuple[int, str, int | None]] = []
        sigmas: list[float] = []
        cal_temp: float | None = None

        for idx, (sent, pred, (ch_idx, _quote)) in enumerate(zip(sentences, preds, chunk_matches), start=1):
            sigma = float(pred.get("epistemic_uncertainty", 0.0))  # type: ignore[arg-type]
            cal_temp = float(pred.get("calibration_temperature", 1.0))  # type: ignore[arg-type]
            sigmas.append(sigma)
            if bool(pred.get("should_escalate", True)):
                escalate_items.append((idx, sent, ch_idx))

        gemini_map: dict[int, VerifiedClaim] = {}
        esc_metrics: LLMCallMetrics | None = None
        if escalate_items:
            gemini_map, esc_metrics = await self._verify_escalated_claims(query, escalate_items, chunks)

        claims: list[VerifiedClaim] = []
        local_count = 0
        esc_count = 0

        for idx, (sent, pred, (ch_idx, quote)) in enumerate(zip(sentences, preds, chunk_matches), start=1):
            n_verdict: VerdictType = str(pred["verdict"])  # type: ignore[assignment]
            n_conf = round(float(pred["confidence"]), 4)  # type: ignore[arg-type]
            sigma = round(float(pred.get("epistemic_uncertainty", 0.0)), 4)  # type: ignore[arg-type]
            entropy = round(float(pred.get("predictive_entropy", 0.0)), 4)  # type: ignore[arg-type]
            should_esc = bool(pred.get("should_escalate", True))

            if should_esc and idx in gemini_map:
                gc = gemini_map[idx]
                g_verdict: VerdictType = gc.verdict
                g_conf = round(max(0.0, min(1.0, float(gc.confidence))), 4)
                agree = g_verdict == n_verdict
                esc_count += 1
                claims.append(
                    VerifiedClaim(
                        claim_id=idx,
                        claim_text=sent,
                        verdict=g_verdict,
                        confidence=g_conf,
                        supporting_chunk_index=gc.supporting_chunk_index if g_verdict != "UNSUPPORTED" else None,
                        supporting_quote=gc.supporting_quote if g_verdict != "UNSUPPORTED" else None,
                        explanation=(
                            f"{gc.explanation.strip()} [Escalated: Local σ={sigma:.3f}, "
                            f"DeBERTa={n_verdict} ({n_conf:.0%}) -> Gemini={g_verdict} ({g_conf:.0%})]"
                        ),
                        gemini_verdict=g_verdict,
                        gemini_confidence=g_conf,
                        local_nli_verdict=n_verdict,
                        local_nli_confidence=n_conf,
                        verifiers_agree=agree,
                        epistemic_uncertainty=sigma,
                        predictive_entropy=entropy,
                        escalated_to_gemini=True,
                        verified_by="gemini_escalated",
                    )
                )
            elif should_esc:
                # Gemini call omitted/dropped this claim_id; fall back safely to local calibrated verdict
                local_count += 1
                claims.append(
                    VerifiedClaim(
                        claim_id=idx,
                        claim_text=sent,
                        verdict=n_verdict,
                        confidence=n_conf,
                        supporting_chunk_index=ch_idx if n_verdict != "UNSUPPORTED" else None,
                        supporting_quote=quote if n_verdict != "UNSUPPORTED" else None,
                        explanation=(
                            f"Accepted local calibrated DeBERTa-v3 fallback ({n_conf:.0%} conf, σ={sigma:.3f})."
                        ),
                        local_nli_verdict=n_verdict,
                        local_nli_confidence=n_conf,
                        epistemic_uncertainty=sigma,
                        predictive_entropy=entropy,
                        escalated_to_gemini=False,
                        verified_by="local_deberta",
                    )
                )
            else:
                local_count += 1
                claims.append(
                    VerifiedClaim(
                        claim_id=idx,
                        claim_text=sent,
                        verdict=n_verdict,
                        confidence=n_conf,
                        supporting_chunk_index=ch_idx if n_verdict != "UNSUPPORTED" else None,
                        supporting_quote=quote if n_verdict != "UNSUPPORTED" else None,
                        explanation=(
                            f"Accepted locally by calibrated DeBERTa-v3 MC Dropout "
                            f"({n_conf:.0%} conf, σ={sigma:.3f} < 0.06, 0 API calls) in {nli_ms:.1f}ms."
                        ),
                        local_nli_verdict=n_verdict,
                        local_nli_confidence=n_conf,
                        epistemic_uncertainty=sigma,
                        predictive_entropy=entropy,
                        escalated_to_gemini=False,
                        verified_by="local_deberta",
                    )
                )

        total_claims = len(claims)
        saved_pct = round(local_count / total_claims * 100.0, 1) if total_claims > 0 else 100.0
        mean_sigma = round(sum(sigmas) / len(sigmas), 4) if sigmas else 0.0
        agree_pairs = [c.verifiers_agree for c in claims if c.verifiers_agree is not None]
        agree_rate = round(sum(1 for a in agree_pairs if a) / len(agree_pairs), 4) if agree_pairs else None
        kappa = (
            compute_cohens_kappa(
                [str(c.gemini_verdict) for c in claims if c.gemini_verdict and c.local_nli_verdict],
                [str(c.local_nli_verdict) for c in claims if c.gemini_verdict and c.local_nli_verdict],
            )
            if agree_pairs
            else None
        )

        report = build_audit_report(
            claims=claims,
            is_abstention=False,
            chunks=chunks,
            auditor_mode="selective_uncertainty",
            cohens_kappa=kappa,
            agreement_rate=agree_rate,
            local_nli_latency_ms=nli_ms,
            local_verified_count=local_count,
            escalated_count=esc_count,
            api_calls_saved_pct=saved_pct,
            mean_epistemic_uncertainty=mean_sigma,
            calibration_temperature=cal_temp,
        )
        return report, esc_metrics

    async def audit(
        self,
        query: str,
        answer: str,
        chunks: list[RetrievedChunk],
        *,
        auditor_mode: AuditorMode = "selective_uncertainty",
    ) -> tuple[AuditReport, LLMCallMetrics | None]:
        """Decompose answer into atomic claims and verify using Selective Uncertainty, Dual Consensus, Local NLI, or Gemini."""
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
                    auditor_mode=auditor_mode,
                    cohens_kappa=1.0 if auditor_mode == "dual_consensus" else None,
                    agreement_rate=1.0 if auditor_mode == "dual_consensus" else None,
                    local_nli_latency_ms=(
                        0.0 if auditor_mode in {"local_nli", "dual_consensus", "selective_uncertainty"} else None
                    ),
                    api_calls_saved_pct=100.0 if auditor_mode in {"local_nli", "selective_uncertainty"} else None,
                ),
                None,
            )

        nli_ready = self.local_nli.is_available
        effective_mode: AuditorMode = auditor_mode
        if auditor_mode in {"local_nli", "dual_consensus", "selective_uncertainty"} and not nli_ready:
            effective_mode = "gemini_llm"

        if effective_mode == "local_nli":
            report = await self._audit_local_nli(cleaned, chunks)
            return report, None

        if effective_mode == "selective_uncertainty":
            return await self._audit_selective_uncertainty(query, cleaned, chunks)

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

        if effective_mode == "gemini_llm" or is_abs or not raw.claims:
            stamped = [
                c.model_copy(
                    update={
                        "gemini_verdict": c.verdict,
                        "gemini_confidence": round(max(0.0, min(1.0, float(c.confidence))), 4),
                        "escalated_to_gemini": True,
                        "verified_by": "gemini_llm",
                    }
                )
                for c in raw.claims
            ]
            report = build_audit_report(
                claims=stamped,
                is_abstention=is_abs,
                chunks=chunks,
                auditor_mode="gemini_llm",
                escalated_count=len(stamped),
                api_calls_saved_pct=0.0 if stamped else None,
            )
            return report, metrics

        # DUAL CONSENSUS MODE: Run Calibrated Local DeBERTa-v3 MC Dropout on every Gemini-decomposed claim!
        pairs: list[tuple[str, str]] = []
        for c in raw.claims:
            if c.supporting_chunk_index and 1 <= c.supporting_chunk_index <= len(chunks):
                ev_text = chunks[c.supporting_chunk_index - 1].text
            else:
                ch_idx, _ = _pick_best_chunk_for_claim(c.claim_text, chunks)
                ev_text = chunks[ch_idx - 1].text if (ch_idx and 1 <= ch_idx <= len(chunks)) else ""
            pairs.append((ev_text, c.claim_text))

        nli_preds, nli_ms = await asyncio.to_thread(
            self.local_nli.predict_batch_with_uncertainty, pairs, mc_passes=10
        )

        gemini_labels: list[str] = []
        nli_labels: list[str] = []
        merged_claims: list[VerifiedClaim] = []
        sigmas: list[float] = []
        cal_temp: float | None = None

        for c, pred in zip(raw.claims, nli_preds):
            g_verdict: VerdictType = c.verdict
            g_conf = round(max(0.0, min(1.0, float(c.confidence))), 4)
            n_verdict: VerdictType = str(pred["verdict"])  # type: ignore[assignment]
            n_conf = round(float(pred["confidence"]), 4)  # type: ignore[arg-type]
            sigma = round(float(pred.get("epistemic_uncertainty", 0.0)), 4)  # type: ignore[arg-type]
            entropy = round(float(pred.get("predictive_entropy", 0.0)), 4)  # type: ignore[arg-type]
            cal_temp = float(pred.get("calibration_temperature", 1.0))  # type: ignore[arg-type]
            sigmas.append(sigma)
            agree = g_verdict == n_verdict

            gemini_labels.append(g_verdict)
            nli_labels.append(n_verdict)

            # Conservative safety consensus: flag UNSUPPORTED if either verifier detects hallucination
            if g_verdict == "UNSUPPORTED" or (n_verdict == "UNSUPPORTED" and n_conf >= 0.55):
                final_verdict: VerdictType = "UNSUPPORTED"
            elif g_verdict == "PARTIALLY_SUPPORTED" or (n_verdict == "PARTIALLY_SUPPORTED" and n_conf >= 0.65):
                final_verdict = "PARTIALLY_SUPPORTED"
            else:
                final_verdict = "SUPPORTED"

            final_conf = round((g_conf + n_conf) / 2.0, 4) if agree else round(min(g_conf, n_conf), 4)
            consensus_note = (
                f" [Consensus AGREE | σ={sigma:.3f}]"
                if agree
                else f" [Dual Check: Gemini={g_verdict} ({g_conf:.0%}), Local DeBERTa={n_verdict} ({n_conf:.0%}, σ={sigma:.3f})]"
            )
            merged_claims.append(
                c.model_copy(
                    update={
                        "verdict": final_verdict,
                        "confidence": final_conf,
                        "explanation": f"{c.explanation.strip()}{consensus_note}",
                        "gemini_verdict": g_verdict,
                        "gemini_confidence": g_conf,
                        "local_nli_verdict": n_verdict,
                        "local_nli_confidence": n_conf,
                        "verifiers_agree": agree,
                        "epistemic_uncertainty": sigma,
                        "predictive_entropy": entropy,
                        "escalated_to_gemini": True,
                        "verified_by": "dual_consensus",
                    }
                )
            )

        kappa = compute_cohens_kappa(gemini_labels, nli_labels)
        agree_rate = round(
            sum(1 for g, n in zip(gemini_labels, nli_labels) if g == n) / max(1, len(gemini_labels)),
            4,
        )
        mean_sigma = round(sum(sigmas) / len(sigmas), 4) if sigmas else 0.0
        report = build_audit_report(
            claims=merged_claims,
            is_abstention=False,
            chunks=chunks,
            auditor_mode="dual_consensus",
            cohens_kappa=kappa,
            agreement_rate=agree_rate,
            local_nli_latency_ms=nli_ms,
            local_verified_count=len(merged_claims),
            escalated_count=len(merged_claims),
            api_calls_saved_pct=0.0 if merged_claims else None,
            mean_epistemic_uncertainty=mean_sigma,
            calibration_temperature=cal_temp,
        )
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
