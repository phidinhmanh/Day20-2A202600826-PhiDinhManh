"""OpenTelemetry span helpers following GenAI semantic conventions.

* Uses ``gen_ai.*`` attribute keys per the OpenTelemetry GenAI semantic conventions.
* Stores prompts/completions as span *events* (not attributes) to avoid attribute bloat
  and enable PII redaction.
* Records errors with ``record_exception`` + ``set_status(StatusCode.ERROR)``.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from multi_agent_research_lab.services.llm_client import LLMResponse

# Regex patterns for common PII — extend as needed
_PII_PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"), "[EMAIL]"),
    (re.compile(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[CARD]"),
]


def redact_pii(text: str) -> str:
    """Replace known PII patterns with placeholders."""
    for pattern, replacement in _PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


@contextmanager
def trace_agent_span(
    tracer: trace.Tracer,
    agent_name: str,
    model_name: str,
    **extra_attributes: Any,
) -> Iterator[Span]:
    """Create a span for an agent call with GenAI semantic attributes.

    Yields the span so callers can add events / set attributes.
    The span is automatically closed on exit.
    """
    with tracer.start_as_current_span(agent_name) as span:
        span.set_attribute("gen_ai.system", "ollama")
        span.set_attribute("gen_ai.request.model", model_name)
        for key, value in extra_attributes.items():
            span.set_attribute(key, value)
        yield span


def add_llm_events(
    span: Span,
    system_prompt: str,
    user_prompt: str,
    response: LLMResponse | None = None,
) -> None:
    """Record prompts and completion as span events (not attributes).

    Prompts are redacted for PII before recording.
    """
    span.add_event("gen_ai.prompt", {"content": redact_pii(system_prompt)})
    span.add_event("gen_ai.prompt", {"content": redact_pii(user_prompt)})

    if response is not None:
        span.add_event("gen_ai.completion", {"content": redact_pii(response.content)})
        if response.input_tokens is not None:
            span.set_attribute("gen_ai.usage.prompt_tokens", response.input_tokens)
        if response.output_tokens is not None:
            span.set_attribute("gen_ai.usage.completion_tokens", response.output_tokens)


def record_span_error(span: Span, exception: Exception) -> None:
    """Record an exception on the span and set its status to ERROR."""
    span.record_exception(exception)
    span.set_status(Status(StatusCode.ERROR, str(exception)))