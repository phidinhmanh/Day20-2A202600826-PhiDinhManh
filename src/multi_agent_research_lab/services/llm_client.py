"""LLM client abstraction.

Agents depend on this interface instead of importing an SDK directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class LLMClient(ABC):
    """Provider-agnostic LLM client interface."""

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Return a text completion.
        Keep retry, timeout, and token logging here rather than inside agents.
        """

    @abstractmethod
    def complete_structured(
        self, system_prompt: str, user_prompt: str
    ) -> dict[str, Any]:
        """Return a structured (JSON) completion."""

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model identifier (e.g. 'llama3.2', 'gpt-4o-mini')."""