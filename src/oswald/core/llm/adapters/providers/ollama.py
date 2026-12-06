"""Ollama local/hosted model provider profile (e.g. ollama/qwen3.5:9b, ollama_chat/...)."""

from oswald.core.llm.adapters.providers.base import ProviderProfile

OLLAMA_PROFILE = ProviderProfile(
    name="ollama",
    prefixes=("ollama/", "ollama_chat/"),
    context_window=32_768,
    default_max_tokens=8_192,
    default_timeout_seconds=300.0,
    default_min_request_interval_seconds=0.0,
    default_stream=True,
    supports_prompt_caching=False,
)
