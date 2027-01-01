"""Fast local PyTorch NLI hallucination verification service (<50ms CUDA inference)."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

VerdictLiteral = Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
LABEL_NAMES: tuple[VerdictLiteral, ...] = ("SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED")


def extract_evidence_window(evidence: str, claim: str, max_chars: int = 900) -> str:
    """Keep the most relevant sentences of `evidence` around `claim` so truncation never drops evidence."""
    ev = evidence.strip()
    if len(ev) <= max_chars:
        return ev
    import re

    claim_tokens = {t for t in re.findall(r"[a-z0-9]+", claim.lower()) if len(t) > 2}
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", ev) if s.strip()]
    if not sents:
        return ev[:max_chars]

    scores = [
        len(claim_tokens & set(re.findall(r"[a-z0-9]+", s.lower())))
        for s in sents
    ]
    best_i = max(range(len(sents)), key=lambda i: scores[i])
    window = [sents[best_i]]
    left = best_i - 1
    right = best_i + 1
    while sum(len(x) for x in window) < max_chars and (left >= 0 or right < len(sents)):
        if left >= 0:
            if sum(len(x) for x in window) + len(sents[left]) <= max_chars + 180:
                window.insert(0, sents[left])
            left -= 1
        if right < len(sents):
            if sum(len(x) for x in window) + len(sents[right]) <= max_chars + 180:
                window.append(sents[right])
            right += 1
    return " ".join(window)


class LocalNliVerifier:
    """Lazy-loaded 3-class sequence classifier trained via scripts/train_models.py."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._device = "cpu"
        self._loaded_path: Path | None = None

    def resolve_model_dir(self) -> Path | None:
        """Locate saved local NLI model directory (supports isolated test storage fallback)."""
        primary = self.settings.nli_model_dir
        if (primary / "config.json").exists():
            return primary
        fallback = self.settings.default_models_dir / "veritrace-nli-auditor"
        if (fallback / "config.json").exists():
            return fallback
        return None

    @property
    def is_available(self) -> bool:
        return self.resolve_model_dir() is not None

    @property
    def device(self) -> str:
        return self._device

    def load(self, force: bool = False) -> bool:
        """Load trained checkpoint safely (prefers CUDA if VRAM allows, else CPU)."""
        with self._lock:
            model_dir = self.resolve_model_dir()
            if model_dir is None:
                return False
            if not force and self._model is not None and self._loaded_path == model_dir:
                return True

            target_device = "cpu"
            if self.settings.device_preference != "cpu" and torch.cuda.is_available():
                try:
                    free_bytes, _ = torch.cuda.mem_get_info()
                    if free_bytes / (1024**3) >= 0.4:
                        target_device = "cuda"
                except Exception:  # noqa: BLE001
                    target_device = "cpu"

            logger.info("Loading local NLI hallucination verifier from %s on %s", model_dir, target_device)
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                str(model_dir), local_files_only=True
            )
            model.eval()
            try:
                model.to(target_device)
            except torch.cuda.OutOfMemoryError:
                logger.warning("CUDA OOM loading LocalNliVerifier; falling back to CPU.")
                torch.cuda.empty_cache()
                target_device = "cpu"
                model.to("cpu")

            self._tokenizer = tokenizer
            self._model = model
            self._device = target_device
            self._loaded_path = model_dir
            return True

    def reload(self) -> bool:
        return self.load(force=True)

    @torch.inference_mode()
    def predict_batch(
        self,
        pairs: list[tuple[str, str]],
        *,
        max_length: int = 512,
    ) -> tuple[list[dict[str, object]], float]:
        """Classify a batch of (evidence, claim) pairs locally and return predictions + latency_ms."""
        if not pairs:
            return [], 0.0
        if not self.load():
            raise RuntimeError("Local NLI verifier model is not trained yet. Run scripts/train_models.py.")

        assert self._tokenizer is not None and self._model is not None
        # Order: (claim, focused_evidence) so claim is never truncated out & key evidence stays in window
        claims = [p[1] for p in pairs]
        evidences = [extract_evidence_window(p[0], p[1]) for p in pairs]

        t0 = time.perf_counter()
        enc = self._tokenizer(
            claims,
            evidences,
            padding=True,
            truncation="only_second",
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self._device) for k, v in enc.items()}
        logits = self._model(**enc).logits
        probs = F.softmax(logits.float(), dim=-1).detach().cpu().tolist()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        results: list[dict[str, object]] = []
        for prob_vec in probs:
            best_idx = max(range(len(prob_vec)), key=lambda i: prob_vec[i])
            results.append(
                {
                    "verdict": LABEL_NAMES[best_idx],
                    "confidence": round(float(prob_vec[best_idx]), 4),
                    "probabilities": {
                        "SUPPORTED": round(float(prob_vec[0]), 4),
                        "PARTIALLY_SUPPORTED": round(float(prob_vec[1]), 4),
                        "UNSUPPORTED": round(float(prob_vec[2]), 4),
                    },
                }
            )
        return results, elapsed_ms

    def predict_pair(self, evidence: str, claim: str) -> dict[str, object]:
        preds, elapsed_ms = self.predict_batch([(evidence, claim)])
        out = dict(preds[0])
        out["latency_ms"] = elapsed_ms
        out["device"] = self._device
        return out
