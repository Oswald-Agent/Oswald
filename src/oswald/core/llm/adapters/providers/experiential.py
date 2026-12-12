"""Experiential Labs OpenAI-compatible gateway (experiential/<model-id>)."""

from oswald.core.llm.adapters.providers.base import ProviderProfile

EXPERIENTIAL_PROFILE = ProviderProfile(
    name="experiential",
    prefixes=("experiential/",),
    context_window=128_000,
    default_max_tokens=16_384,
    default_timeout_seconds=120.0,
    default_min_request_interval_seconds=0.0,
    default_stream=False,
    supports_prompt_caching=False,
    api_key_env="EXPLABS_API_KEY",
    gateway_url_env="EXPLABS_BASE_URL",
)
