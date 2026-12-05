"""OpenTelemetry tracer and meter configuration for OSWALD."""

from __future__ import annotations

import os

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider


def configure_otel(
    *,
    service_name: str | None = None,
    tracer_provider: TracerProvider | None = None,
    meter_provider: MeterProvider | None = None,
) -> tuple[TracerProvider, MeterProvider]:
    """Configure OpenTelemetry global TracerProvider and MeterProvider.

    Respects the standard ``OTEL_SERVICE_NAME`` environment variable when
    ``service_name`` is not explicitly provided.
    """
    resolved_service = service_name or os.getenv("OTEL_SERVICE_NAME", "oswald")
    resource = Resource.create({SERVICE_NAME: resolved_service})

    tp = tracer_provider if tracer_provider is not None else TracerProvider(resource=resource)
    mp = meter_provider if meter_provider is not None else MeterProvider(resource=resource)

    trace.set_tracer_provider(tp)
    metrics.set_meter_provider(mp)
    return tp, mp


def get_tracer(name: str = "oswald") -> trace.Tracer:
    """Return an OpenTelemetry Tracer bound to the current global provider."""
    return trace.get_tracer(name)


def get_meter(name: str = "oswald") -> metrics.Meter:
    """Return an OpenTelemetry Meter bound to the current global provider."""
    return metrics.get_meter(name)
