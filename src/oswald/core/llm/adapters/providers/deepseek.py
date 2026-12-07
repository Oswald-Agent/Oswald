"""DeepSeek API provider profile (e.g. deepseek/deepseek-flash, deepseek/deepseek-v4-*)."""

from oswald.core.llm.adapters.providers.base import ProviderProfile

DEEPSEEK_PROFILE = ProviderProfile(
    name="deepseek",
    prefixes=("deepseek/",),
    context_window=1_000_000,
    default_max_tokens=16_384,
    default_timeout_seconds=120.0,
    default_min_request_interval_seconds=0.0,
    default_stream=False,
    supports_prompt_caching=False,
    thinking_disable_extra_body={"thinking": {"type": "disabled"}},
    # Message / _translate_message do not round-trip reasoning_content across tool turns yet.
    force_disable_thinking=True,
    api_key_env="DEEPSEEK_API_KEY",
)
