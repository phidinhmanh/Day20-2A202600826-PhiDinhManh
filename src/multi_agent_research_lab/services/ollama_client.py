"""Ollama LLM client wrapper.

Uses the official `ollama` Python SDK with tenacity retry, JSON mode,
timeout, health check, and token accounting.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import ollama
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from multi_agent_research_lab.core.config import Settings
from multi_agent_research_lab.core.errors import LLMServiceError
from multi_agent_research_lab.services.llm_client import LLMClient, LLMResponse

logger = logging.getLogger(__name__)

# -- Retry configuration for transient errors --
_RETRYABLE_EXCEPTIONS = (
    ollama.ResponseError,
    ConnectionError,
    TimeoutError,
)
_RETRY_ATTEMPTS = 3
_RETRY_MIN_WAIT = 1.0
_RETRY_MAX_WAIT = 10.0


class OllamaClient(LLMClient):
    """Client that talks to a local Ollama instance."""

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.ollama_base_url.rstrip("/")
        self._model = settings.ollama_model
        self._timeout = settings.ollama_timeout
        self._max_tokens = settings.ollama_max_tokens
        self._temperature = settings.ollama_temperature
        self._num_ctx = settings.ollama_num_ctx
        self._seed = settings.ollama_seed

        # Configure the ollama SDK client
        self._client = ollama.Client(
            host=self._base_url,
        )

        # Validate connectivity at init (fail fast)
        self._health_check()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
        stop=stop_after_attempt(_RETRY_ATTEMPTS),
        wait=wait_exponential(multiplier=1, min=_RETRY_MIN_WAIT, max=_RETRY_MAX_WAIT),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Send a non-streaming chat completion to Ollama.

        Raises:
            LLMServiceError: On non-retryable errors or after exhausting retries.
        """
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={
                    "temperature": self._temperature,
                    "num_predict": self._max_tokens,
                    "num_ctx": self._num_ctx,
                    "seed": self._seed,
                },
            )
        except _RETRYABLE_EXCEPTIONS as exc:
            raise LLMServiceError(
                f"Ollama request failed after {_RETRY_ATTEMPTS} retries: {exc}"
            ) from exc
        except Exception as exc:
            raise LLMServiceError(f"Unexpected Ollama error: {exc}") from exc

        content = response.get("message", {}).get("content", "")
        # Token counters may be None when cached or on error
        prompt_tokens = _safe_int(response.get("prompt_eval_count"))
        completion_tokens = _safe_int(response.get("eval_count"))

        return LLMResponse(
            content=content,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            # Local Ollama has no direct API cost
            cost_usd=None,
        )

    @retry(
        retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
        stop=stop_after_attempt(_RETRY_ATTEMPTS),
        wait=wait_exponential(multiplier=1, min=_RETRY_MIN_WAIT, max=_RETRY_MAX_WAIT),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def complete_structured(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any]:
        """Request a JSON-structured response from Ollama.

        Uses Ollama's ``format: "json"`` mode for reliable parsing.
        Returns the parsed JSON dict.
        """
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                format="json",
                options={
                    "temperature": min(self._temperature, 0.3),  # lower = more deterministic
                    "num_predict": self._max_tokens,
                    "num_ctx": self._num_ctx,
                    "seed": self._seed,
                },
            )
        except _RETRYABLE_EXCEPTIONS as exc:
            raise LLMServiceError(
                f"Ollama structured request failed after {_RETRY_ATTEMPTS} retries: {exc}"
            ) from exc
        except Exception as exc:
            raise LLMServiceError(f"Unexpected Ollama error: {exc}") from exc

        raw = response.get("message", {}).get("content", "")
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            raise LLMServiceError(
                f"Failed to parse JSON from Ollama response: {raw[:200]}..."
            ) from exc

    def get_model_name(self) -> str:
        return self._model

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _health_check(self) -> None:
        """Verify Ollama is reachable and the requested model exists."""
        try:
            tags = self._client.list()
        except Exception as exc:
            raise LLMServiceError(
                f"Cannot reach Ollama at {self._base_url}. "
                f"Is it running? Error: {exc}"
            ) from exc

        available = {m.get("name", "") for m in tags.get("models", [])}
        # ollama list names are like "llama3.2:latest", so we also check partial names
        if not any(self._model in name for name in available):
            logger.warning(
                "Model '%s' not found in Ollama. Available: %s. "
                "Run: ollama pull %s",
                self._model,
                sorted(available),
                self._model,
            )


def _safe_int(value: Any) -> int | None:
    """Return int or None if the value is None or not castable."""
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None