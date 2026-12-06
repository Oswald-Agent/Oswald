"""Anthropic Claude provider profile."""

from oswald.core.llm.adapters.providers.base import ProviderProfile

ANTHROPIC_PROFILE = ProviderProfile(
    name="anthropic",
    prefixes=("anthropic/", "claude-"),
    context_window=200_000,
    default_max_tokens=16_384,
    default_timeout_seconds=120.0,
    default_min_request_interval_seconds=0.0,
    default_stream=False,
    supports_prompt_caching=True,
    api_key_env="ANTHROPIC_API_KEY",
)
