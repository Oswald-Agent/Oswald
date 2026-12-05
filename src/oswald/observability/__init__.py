"""Observability package.

Responsibility:
    Structured logging setup with run_id propagation, and OpenTelemetry instrumentation.

Forbidden imports:
    Must not import from `oswald.api` or `oswald.workers`.
"""

from oswald.observability.otel import configure_otel, get_meter, get_tracer

__all__ = [
    "configure_otel",
    "get_meter",
    "get_tracer",
]
