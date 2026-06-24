"""Base agent interface with OTel tracing.

All agents inherit from ``BaseAgent``. Each agent call is wrapped in an OTel span
with GenAI semantic attributes.
"""

from abc import ABC, abstractmethod
import functools

from opentelemetry import trace

from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.trace_helpers import (
    add_llm_events,
    trace_agent_span,
    record_span_error,
)
from multi_agent_research_lab.services.llm_client import LLMClient, LLMResponse


class BaseAgent(ABC):
    """Abstract agent with LLM client injection and OTel tracing."""

    name: str = "base"

    def __init__(
        self,
        llm_client: LLMClient,
        tracer: trace.Tracer | None = None,
    ) -> None:
        self._llm = llm_client
        self._tracer = tracer or trace.get_tracer(__name__)

    @abstractmethod
    def run(self, state: ResearchState) -> ResearchState:
        """Execute the agent's logic.
        Subclasses implement this and call ``self._call_llm`` for LLM interactions.
        """

    # ------------------------------------------------------------------
    # Helpers for subclasses
    # ------------------------------------------------------------------

    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        span_name: str | None = None,
    ):
        """Call the LLM and wrap the request in an OTel span.

        Returns the LLMResponse along with the used span (for further annotation).
        """
        span_name = span_name or f"{self.name}.llm_call"
        with trace_agent_span(
            self._tracer,
            span_name,
            self._llm.get_model_name(),
        ) as span:
            response = self._llm.complete(system_prompt, user_prompt)
            add_llm_events(span, system_prompt, user_prompt, response)
            return response

    def _call_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        span_name: str | None = None,
    ):
        """Call the LLM with JSON structured output, wrapped in an OTel span.

        The structured result is wrapped in a synthetic LLMResponse so that
        ``add_llm_events`` can record token counts and the completion text
        consistently with ``_call_llm``.
        """
        span_name = span_name or f"{self.name}.llm_structured"
        with trace_agent_span(
            self._tracer,
            span_name,
            self._llm.get_model_name(),
        ) as span:
            result = self._llm.complete_structured(system_prompt, user_prompt)
            # Wrap dict result so add_llm_events can record completion + tokens
            synthetic_response = LLMResponse(content=str(result))
            add_llm_events(span, system_prompt, user_prompt, synthetic_response)
            span.add_event("gen_ai.structured_result", {"content": str(result)})
            return result