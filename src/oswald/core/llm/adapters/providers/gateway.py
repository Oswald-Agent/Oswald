"""User-configured Chat Completions endpoints with opaque model IDs."""

from oswald.core.llm.adapters.providers.base import ProviderProfile

GATEWAY_PROFILE = ProviderProfile(
    name="gateway",
    prefixes=("gateway/",),
    gateway_url_env="LLM_BASE_URL",
)
