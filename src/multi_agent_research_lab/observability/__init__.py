"""Observability: logging, tracing, and OpenTelemetry setup."""

from __future__ import annotations

from opentelemetry.sdk.trace import TracerProvider

from multi_agent_research_lab.core.config import Settings
from multi_agent_research_lab.observability.logging import configure_logging
from multi_agent_research_lab.observability.otel_setup import init_tracing, shutdown_tracing


def init_observability(settings: Settings) -> TracerProvider | None:
    """Configure logging + OpenTelemetry tracing.

    Call once at application startup.
    """
    configure_logging(settings.log_level)

    provider = None
    try:
        provider = init_tracing(settings)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning(
            "Failed to initialize OTel tracing (non-fatal): %s", exc
        )

    return provider


__all__ = [
    "configure_logging",
    "init_observability",
    "init_tracing",
    "shutdown_tracing",
]