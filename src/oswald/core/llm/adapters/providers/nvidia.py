"""NVIDIA NIM provider profile (e.g. nvidia/nemotron-3-ultra-550b-a55b)."""

from oswald.core.llm.adapters.providers.base import ProviderProfile

NVIDIA_PROFILE = ProviderProfile(
    name="nvidia",
    prefixes=("nvidia/", "nvidia_nim/"),
    context_window=1_000_000,
    default_max_tokens=16_384,
    default_timeout_seconds=180.0,
    default_min_request_interval_seconds=2.0,
    default_stream=True,
    supports_prompt_caching=False,
    thinking_disable_extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    api_key_env="NVIDIA_API_KEY",
)
