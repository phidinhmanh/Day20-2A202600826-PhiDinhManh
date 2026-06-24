"""Tracing hooks — re-exports from otel_setup and trace_helpers.

This module is kept for backwards compatibility. New code should import
directly from ``otel_setup`` and ``trace_helpers``.
"""

from multi_agent_research_lab.observability.otel_setup import init_tracing, shutdown_tracing
from multi_agent_research_lab.observability.trace_helpers import (
    add_llm_events,
    record_span_error,
    redact_pii,
    trace_agent_span,
)

__all__ = [
    "add_llm_events",
    "init_tracing",
    "record_span_error",
    "redact_pii",
    "shutdown_tracing",
    "trace_agent_span",
]