"""OpenAI / ChatGPT provider profile (e.g. openai/gpt-4o, gpt-4o, o3, o4-mini)."""

from oswald.core.llm.adapters.providers.base import ProviderProfile

OPENAI_PROFILE = ProviderProfile(
    name="openai",
    prefixes=("openai/", "gpt-", "o1", "o3", "o4"),
    context_window=128_000,
    default_max_tokens=16_384,
    default_timeout_seconds=120.0,
    default_min_request_interval_seconds=0.0,
    default_stream=False,
    supports_prompt_caching=False,
    fixed_temperature=1.0,
    fixed_temperature_prefixes=(
        "o1",
        "o3",
        "o4",
        "gpt-5",
        "openai/o1",
        "openai/o3",
        "openai/o4",
        "openai/gpt-5",
    ),
    api_key_env="OPENAI_API_KEY",
)
