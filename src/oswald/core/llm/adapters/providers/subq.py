"""SubQ / Subquadratic provider profile (e.g. openai/subq-savant-latest, subq-savant-1.4)."""

from oswald.core.llm.adapters.providers.base import ProviderProfile

SUBQ_PROFILE = ProviderProfile(
    name="subq",
    prefixes=("openai/subq-", "subq-"),
    context_window=4_000_000,
    default_max_tokens=16_384,
    default_timeout_seconds=180.0,
    default_min_request_interval_seconds=0.0,
    default_stream=False,
    supports_prompt_caching=False,
    fixed_temperature=1.0,
    api_key_env="SUBQ_API_KEY",
)
