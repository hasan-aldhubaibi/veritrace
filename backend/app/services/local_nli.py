"""Calibrated Local DeBERTa-v3-base NLI Hallucination Verifier with MC Dropout Epistemic Uncertainty."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

VerdictLiteral = Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
LABEL_NAMES: tuple[VerdictLiteral, ...] = ("SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED")

DEFAULT_UNCERTAINTY_THRESHOLD = 0.06
DEFAULT_CONFIDENCE_THRESHOLD = 0.80


def extract_evidence_window(evidence: str, claim: str, max_chars: int = 1400) -> str:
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
            if sum(len(x) for x in window) + len(sents[left]) <= max_chars + 200:
                window.insert(0, sents[left])
            left -= 1
        if right < len(sents):
            if sum(len(x) for x in window) + len(sents[right]) <= max_chars + 200:
                window.append(sents[right])
            right += 1
    return " ".join(window)


def _enable_dropout_only(model: torch.nn.Module) -> None:
    """Keep BatchNorm/LayerNorm in eval mode while enabling Dropout & DeBERTa StableDropout."""
    model.eval()
    for module in model.modules():
        if "dropout" in type(module).__name__.lower():
            module.train()


class LocalNliVerifier:
    """Lazy-loaded calibrated DeBERTa-v3-base NLI verifier supporting MC Dropout uncertainty."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._device = "cpu"
        self._amp_dtype = torch.float32
        self._temperature = 1.0
        self._loaded_path: Path | None = None

    def resolve_model_dir(self) -> Path | None:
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

    @property
    def temperature(self) -> float:
        return self._temperature

    def load(self, force: bool = False) -> bool:
        with self._lock:
            model_dir = self.resolve_model_dir()
            if model_dir is None:
                return False
            if not force and self._model is not None and self._loaded_path == model_dir:
                return True

            target_device = "cpu"
            amp_dtype = torch.float32
            if self.settings.device_preference != "cpu" and torch.cuda.is_available():
                try:
                    free_bytes, _ = torch.cuda.mem_get_info()
                    if free_bytes / (1024**3) >= 0.7:
                        target_device = "cuda"
                        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
                except Exception:  # noqa: BLE001
                    target_device = "cpu"

            logger.info("Loading calibrated local NLI verifier from %s on %s (%s)", model_dir, target_device, amp_dtype)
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
                amp_dtype = torch.float32
                model.to("cpu")

            temp = 1.0
            cal_path = model_dir / "calibration.json"
            if cal_path.exists():
                try:
                    cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
                    temp = float(cal_data.get("temperature", 1.0))
                except Exception:  # noqa: BLE001
                    temp = 1.0

            self._tokenizer = tokenizer
            self._model = model
            self._device = target_device
            self._amp_dtype = amp_dtype
            self._temperature = max(0.25, min(6.0, temp))
            self._loaded_path = model_dir
            return True

    def reload(self) -> bool:
        return self.load(force=True)

    @torch.inference_mode()
    def predict_batch_with_uncertainty(
        self,
        pairs: list[tuple[str, str]],
        *,
        mc_passes: int = 10,
        max_length: int = 512,
        uncertainty_threshold: float = DEFAULT_UNCERTAINTY_THRESHOLD,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> tuple[list[dict[str, object]], float]:
        """Run MC Dropout (T passes) with temperature scaling (T*) returning mean probs & epistemic sigma."""
        if not pairs:
            return [], 0.0
        if not self.load():
            raise RuntimeError("Local NLI verifier model is not trained yet. Run scripts/train_models.py.")

        assert self._tokenizer is not None and self._model is not None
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

        use_amp = self._device == "cuda" and self._amp_dtype == torch.bfloat16
        passes = max(1, min(20, mc_passes))
        samples: list[np.ndarray] = []

        if passes > 1:
            _enable_dropout_only(self._model)
        else:
            self._model.eval()

        try:
            for _ in range(passes):
                with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=use_amp):
                    logits = self._model(**enc).logits
                probs = F.softmax(logits.float() / self._temperature, dim=-1).detach().cpu().numpy()
                samples.append(probs)
        finally:
            self._model.eval()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stacked = np.stack(samples, axis=0)  # (T, B, 3)
        mean_probs = stacked.mean(axis=0)    # (B, 3)
        std_probs = stacked.std(axis=0)      # (B, 3)

        results: list[dict[str, object]] = []
        for bi in range(len(pairs)):
            p_vec = mean_probs[bi]
            s_vec = std_probs[bi]
            best_idx = int(np.argmax(p_vec))
            conf = float(p_vec[best_idx])
            epistemic_sigma = float(s_vec[best_idx])
            entropy = float(-np.sum(np.clip(p_vec, 1e-8, 1.0) * np.log(np.clip(p_vec, 1e-8, 1.0))))
            should_escalate = (epistemic_sigma >= uncertainty_threshold) or (conf < confidence_threshold)
            results.append(
                {
                    "verdict": LABEL_NAMES[best_idx],
                    "confidence": round(conf, 4),
                    "epistemic_uncertainty": round(epistemic_sigma, 4),
                    "predictive_entropy": round(entropy, 4),
                    "should_escalate": bool(should_escalate),
                    "calibration_temperature": self._temperature,
                    "mc_passes": passes,
                    "probabilities": {
                        "SUPPORTED": round(float(p_vec[0]), 4),
                        "PARTIALLY_SUPPORTED": round(float(p_vec[1]), 4),
                        "UNSUPPORTED": round(float(p_vec[2]), 4),
                    },
                }
            )
        return results, elapsed_ms

    def predict_batch(
        self,
        pairs: list[tuple[str, str]],
        *,
        max_length: int = 512,
    ) -> tuple[list[dict[str, object]], float]:
        """Backward-compatible fast deterministic batch prediction (single pass with T* scaling)."""
        return self.predict_batch_with_uncertainty(pairs, mc_passes=1, max_length=max_length)

    def predict_with_uncertainty(
        self,
        evidence: str,
        claim: str,
        *,
        mc_passes: int = 10,
    ) -> dict[str, object]:
        preds, elapsed_ms = self.predict_batch_with_uncertainty([(evidence, claim)], mc_passes=mc_passes)
        out = dict(preds[0])
        out["latency_ms"] = elapsed_ms
        out["device"] = self._device
        return out

    def predict_pair(self, evidence: str, claim: str, *, mc_passes: int = 10) -> dict[str, object]:
        return self.predict_with_uncertainty(evidence, claim, mc_passes=mc_passes)
