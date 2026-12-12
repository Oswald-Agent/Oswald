"""Base provider profile contract for modular LLM provider configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProviderProfile:
    """Declarative capability and transport defaults for an LLM provider/model family."""

    name: str
    prefixes: tuple[str, ...]
    context_window: int = 128_000
    default_max_tokens: int = 16_384
    default_timeout_seconds: float = 120.0
    default_min_request_interval_seconds: float = 0.0
    default_stream: bool = False
    supports_prompt_caching: bool = False
    thinking_disable_extra_body: dict[str, Any] | None = None
    force_disable_thinking: bool = False
    api_key_env: str | None = None
    fixed_temperature: float | None = None
    fixed_temperature_prefixes: tuple[str, ...] = ()
    gateway_url_env: str | None = None

    def gateway_endpoint(
        self,
        urls: dict[str, str],
        key: str | None,
        entry_url: str | None,
        entry_key: str | None,
    ) -> tuple[str, str]:
        """Never forward a configured gateway key to a different saved endpoint."""
        url = urls.get(self.gateway_url_env or "", "").strip().rstrip("/")
        override = (entry_url or "").strip().rstrip("/")
        if override and override != url:
            return override, (entry_key or "").strip()
        return url, (entry_key or key or "").strip()

    def matches(self, model: str) -> bool:
        """Return True if this profile applies to the given LiteLLM model identifier."""
        lowered = model.strip().lower()
        return any(lowered.startswith(prefix.lower()) for prefix in self.prefixes)

    def resolve_temperature(self, model: str, requested: float) -> float:
        """Return the temperature to send for this model, clamping fixed-temperature models."""
        if self.fixed_temperature is None:
            return requested
        if not self.fixed_temperature_prefixes:
            return self.fixed_temperature
        lowered = model.strip().lower()
        if any(lowered.startswith(prefix.lower()) for prefix in self.fixed_temperature_prefixes):
            return self.fixed_temperature
        return requested

    def extra_body(self, model: str, *, enable_thinking: bool = False) -> dict[str, Any] | None:
        """Return provider-specific extra_body kwargs (e.g., to disable thinking in tool loops)."""
        _ = model
        if (
            self.force_disable_thinking or not enable_thinking
        ) and self.thinking_disable_extra_body is not None:
            return dict(self.thinking_disable_extra_body)
        return None
