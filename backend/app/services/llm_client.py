"""Modern Google GenAI SDK wrapper with structured outputs, retries, and usage tracking."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)


class LLMConfigurationError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or invalid."""


@dataclass(slots=True)
class LLMCallMetrics:
    """Exact token and latency telemetry for one Gemini API call."""

    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


def _extract_json_block(raw_text: str) -> str:
    """Extract clean JSON if a model wraps output in markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _is_retryable_exception(exc: Exception) -> bool:
    """Return True for transient rate limits (RPM/TPM 429), 5xx errors, and timeouts (not daily quota exhaustion)."""
    msg = str(exc)
    msg_upper = msg.upper()
    if any(
        daily_tok in msg_upper
        for daily_tok in ("PER DAY LIMIT", "GENERATEREQUESTSPERDAY", "QUOTA_EXCEEDED_DAILY")
    ):
        return False
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in {429, 500, 502, 503, 504}:
            return True
        status = str(getattr(exc, "status", "") or "").upper()
        if any(
            token in status
            for token in ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED")
        ):
            return True
    return any(
        token in msg_upper
        for token in (
            "429",
            "503",
            "500",
            "RESOURCE_EXHAUSTED",
            "RATE LIMIT",
            "UNAVAILABLE",
            "OVERLOADED",
            "TIMEOUT",
            "CONNECTION RESET",
        )
    )


def _thinking_config_for_model(model: str) -> types.ThinkingConfig | None:
    """Apply LOW thinking level for thinking-heavy Gemini models to prevent 504 timeouts."""
    lowered = model.lower()
    if "helium" in lowered or ("gemini-3.5-flash" in lowered and "lite" not in lowered):
        return types.ThinkingConfig(thinking_level="LOW")
    return None


def _parse_retry_after_seconds(exc: Exception) -> float | None:
    """Extract optional server-suggested retry delay from HTTP 429 error messages."""
    match = re.search(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*s", str(exc), re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


class GeminiClient:
    """Async-safe Gemini wrapper built on the official `google-genai` SDK."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client: genai.Client | None = None
        self._loop_semaphores: dict[int, asyncio.Semaphore] = {}

    @property
    def fast_model(self) -> str:
        return self.settings.gemini_fast_model

    @property
    def strong_model(self) -> str:
        return self.settings.gemini_strong_model

    @property
    def is_configured(self) -> bool:
        return self.settings.has_api_key

    def _get_client(self) -> genai.Client:
        if not self.settings.has_api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and set GEMINI_API_KEY."
            )
        if self._client is None:
            self._client = genai.Client(
                api_key=self.settings.gemini_api_key.strip(),
                http_options=types.HttpOptions(
                    timeout=90_000,
                    retry_options=types.HttpRetryOptions(attempts=2),
                ),
            )
        return self._client

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Bind concurrency semaphore per running event loop for async safety."""
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        sem = self._loop_semaphores.get(loop_id)
        if sem is None:
            sem = asyncio.Semaphore(max(1, self.settings.max_concurrency))
            self._loop_semaphores[loop_id] = sem
        return sem

    def _extract_usage(self, response: types.GenerateContentResponse, model: str, elapsed_ms: float) -> LLMCallMetrics:
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_tokens = int(getattr(usage, "total_token_count", 0) or (prompt_tokens + completion_tokens))
        return LLMCallMetrics(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=elapsed_ms,
        )

    async def _call_with_retry(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ) -> tuple[types.GenerateContentResponse, LLMCallMetrics]:
        client = self._get_client()
        semaphore = self._get_semaphore()
        max_retries = max(1, self.settings.llm_max_retries)
        base_delay = max(0.25, self.settings.llm_retry_base_delay)

        last_exc: Exception | None = None
        async with semaphore:
            for attempt in range(max_retries):
                start = time.perf_counter()
                try:
                    response = await client.aio.models.generate_content(
                        model=model,
                        contents=contents,
                        config=config,
                    )
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    metrics = self._extract_usage(response, model, elapsed_ms)
                    return response, metrics
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if not _is_retryable_exception(exc) or attempt == max_retries - 1:
                        raise
                    exp_delay = min(65.0, base_delay * (2**attempt))
                    hint = _parse_retry_after_seconds(exc)
                    delay = min(65.0, max(exp_delay, hint or 0.0)) + random.uniform(0.15, 0.9)
                    logger.warning(
                        "Gemini transient error on model=%s (attempt %d/%d): %s. Retrying in %.2fs",
                        model,
                        attempt + 1,
                        max_retries,
                        exc,
                        delay,
                    )
                    await asyncio.sleep(delay)

        assert last_exc is not None
        raise last_exc

    async def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> tuple[str, LLMCallMetrics]:
        """Generate grounded or plain text response with token/latency metrics."""
        target_model = model or self.fast_model
        thinking_cfg = _thinking_config_for_model(target_model)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_config=thinking_cfg,
        )
        response, metrics = await self._call_with_retry(
            model=target_model,
            contents=prompt,
            config=config,
        )
        text = (response.text or "").strip()
        return text, metrics

    async def generate_structured(
        self,
        prompt: str,
        response_schema: type[TModel],
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
    ) -> tuple[TModel, LLMCallMetrics]:
        """Generate schema-enforced structured JSON validated into a Pydantic model."""
        target_model = model or self.fast_model
        thinking_cfg = _thinking_config_for_model(target_model)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
            response_schema=response_schema,
            thinking_config=thinking_cfg,
        )
        response, metrics = await self._call_with_retry(
            model=target_model,
            contents=prompt,
            config=config,
        )

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_schema):
            return parsed, metrics
        if isinstance(parsed, dict):
            return response_schema.model_validate(parsed), metrics

        raw_text = response.text or ""
        cleaned = _extract_json_block(raw_text)
        try:
            return response_schema.model_validate_json(cleaned), metrics
        except Exception:
            # Final defensive parse via json.loads in case of trailing text
            data = json.loads(cleaned)
            return response_schema.model_validate(data), metrics
