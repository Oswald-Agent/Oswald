"""Modular provider profiles for LiteLLM-backed model routing."""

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
from oswald.core.llm.adapters.providers.registry import (
    DEFAULT_PROFILE,
    list_provider_profiles,
    register_provider_profile,
    resolve_provider_profile,
)
from oswald.core.llm.adapters.providers.subq import SUBQ_PROFILE

__all__ = [
    "ANTHROPIC_PROFILE",
    "DEEPSEEK_PROFILE",
    "DEFAULT_PROFILE",
    "EXPERIENTIAL_PROFILE",
    "GATEWAY_PROFILE",
    "GEMINI_PROFILE",
    "GROQ_PROFILE",
    "NVIDIA_PROFILE",
    "OLLAMA_PROFILE",
    "OPENAI_PROFILE",
    "SUBQ_PROFILE",
    "ProviderProfile",
    "list_provider_profiles",
    "register_provider_profile",
    "resolve_provider_profile",
]
