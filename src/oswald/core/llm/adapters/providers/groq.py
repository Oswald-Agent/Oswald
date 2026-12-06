"""Groq LPU provider profile (e.g. groq/llama-3.3-70b-versatile)."""

from oswald.core.llm.adapters.providers.base import ProviderProfile

GROQ_PROFILE = ProviderProfile(
    name="groq",
    prefixes=("groq/",),
    context_window=131_072,
    default_max_tokens=8_192,
    default_timeout_seconds=120.0,
    default_min_request_interval_seconds=3.0,
    default_stream=False,
    supports_prompt_caching=False,
    api_key_env="GROQ_API_KEY",
)
