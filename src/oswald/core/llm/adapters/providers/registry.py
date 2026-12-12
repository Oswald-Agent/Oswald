"""Registry for resolving LLM provider profiles by model identifier."""

from __future__ import annotations

from oswald.core.llm.adapters.providers.anthropic import ANTHROPIC_PROFILE
from oswald.core.llm.adapters.providers.base import ProviderProfile
from oswald.core.llm.adapters.providers.deepseek import DEEPSEEK_PROFILE
from oswald.core.llm.adapters.providers.experiential import EXPERIENTIAL_PROFILE
from oswald.core.llm.adapters.providers.gateway import GATEWAY_PROFILE
from oswald.core.llm.adapters.providers.gemini import GEMINI_PROFILE
from oswald.core.llm.adapters.providers.groq import GROQ_PROFILE
from oswald.core.llm.adapters.providers.nvidia import NVIDIA_PROFILE
from oswald.core.llm.adapters.providers.ollama import OLLAMA_PROFILE
from oswald.core.llm.adapters.providers.openai import OPENAI_PROFILE
from oswald.core.llm.adapters.providers.subq import SUBQ_PROFILE

DEFAULT_PROFILE = ProviderProfile(
    name="default",
    prefixes=(),
    context_window=128_000,
    default_max_tokens=16_384,
    default_timeout_seconds=90.0,
    default_min_request_interval_seconds=0.0,
    default_stream=False,
    supports_prompt_caching=False,
)

_PROVIDER_PROFILES: list[ProviderProfile] = [
    SUBQ_PROFILE,
    NVIDIA_PROFILE,
    DEEPSEEK_PROFILE,
    EXPERIENTIAL_PROFILE,
    GATEWAY_PROFILE,
    OPENAI_PROFILE,
    ANTHROPIC_PROFILE,
    GEMINI_PROFILE,
    GROQ_PROFILE,
    OLLAMA_PROFILE,
]


def register_provider_profile(profile: ProviderProfile, *, prepend: bool = True) -> None:
    """Register a custom or overridden provider profile in the lookup registry."""
    if prepend:
        _PROVIDER_PROFILES.insert(0, profile)
    else:
        _PROVIDER_PROFILES.append(profile)


def list_provider_profiles() -> tuple[ProviderProfile, ...]:
    """Return all registered provider profiles in resolution order."""
    return tuple(_PROVIDER_PROFILES)


def resolve_provider_profile(model: str) -> ProviderProfile:
    """Resolve the matching ProviderProfile for a model identifier, or DEFAULT_PROFILE."""
    for profile in _PROVIDER_PROFILES:
        if profile.matches(model):
            return profile
    return DEFAULT_PROFILE
