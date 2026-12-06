"""Google Gemini provider profile."""

from oswald.core.llm.adapters.providers.base import ProviderProfile

GEMINI_PROFILE = ProviderProfile(
    name="gemini",
    prefixes=("gemini/",),
    context_window=1_000_000,
    default_max_tokens=16_384,
    default_timeout_seconds=120.0,
    default_min_request_interval_seconds=0.0,
    default_stream=False,
    supports_prompt_caching=False,
    api_key_env="GEMINI_API_KEY",
)
