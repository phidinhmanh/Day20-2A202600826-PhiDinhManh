"""OpenTelemetry initialization.

Sets up TracerProvider with BatchSpanProcessor and a ConsoleSpanExporter.
Supports optional OTLP exporter for external collectors (Jaeger, SigNoz, etc.).
"""

from __future__ import annotations

import logging

from opentelemetry import trace
try:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    _HAS_OTLP = True
except ImportError:
    _HAS_OTLP = False
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor

from multi_agent_research_lab.core.config import Settings

logger = logging.getLogger(__name__)


def init_tracing(settings: Settings) -> TracerProvider:
    """Configure the global TracerProvider and return it.

    * Always registers a ConsoleSpanExporter (for local debugging).
    * Optionally registers an OTLP exporter if ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set.
    """
    resource = Resource.create({
        SERVICE_NAME: settings.otel_service_name,
        "service.version": "0.1.0",
        "deployment.environment": settings.app_env,
    })

    provider = TracerProvider(resource=resource)

    # --- Console exporter (always on for local dev) ---
    if settings.otel_exporter_console_enabled:
        console_processor = BatchSpanProcessor(ConsoleSpanExporter())
        provider.add_span_processor(console_processor)
        logger.info("OTel ConsoleSpanExporter registered (BatchSpanProcessor)")

    # --- OTLP exporter (optional, for collectors) ---
    if settings.otel_exporter_otlp_endpoint:
        if not _HAS_OTLP:
            logger.warning(
                "OTEL_EXPORTER_OTLP_ENDPOINT is set but opentelemetry-exporter-otlp-proto-http "
                "is not installed. Install with: pip install opentelemetry-exporter-otlp-proto-http"
            )
        else:
            otlp_processor = BatchSpanProcessor(
                OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)
            )
            provider.add_span_processor(otlp_processor)
            logger.info("OTel OTLPSpanExporter registered to %s", settings.otel_exporter_otlp_endpoint)

    # Set as global tracer provider
    trace.set_tracer_provider(provider)

    return provider


def shutdown_tracing(provider: TracerProvider | None = None) -> None:
    """Force-flush and shutdown the tracer provider.

    Call this at application exit to ensure all spans are exported.
    """
    if provider is None:
        provider = trace.get_tracer_provider()
        if not isinstance(provider, TracerProvider):
            logger.warning("No SDK TracerProvider found; skipping shutdown")
            return

    try:
        provider.force_flush()
        provider.shutdown()
        logger.info("OTel tracer provider shut down")
    except Exception as exc:
        logger.warning("OTel shutdown error (non-fatal): %s", exc)