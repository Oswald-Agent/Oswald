"""Unit tests for create_llm_client factory function."""

from oswald.config import Settings
from oswald.core.llm import create_llm_client
from oswald.core.llm.adapters.litellm_adapter import LiteLLMAdapter
from oswald.core.llm.protocol import LLMClient


def test_create_llm_client_with_custom_settings() -> None:
    """Verify create_llm_client wires API key, base URL, and run_id into LiteLLMAdapter."""
    settings = Settings(
        llm_provider_key="custom-secret-key",
        llm_base_url="http://localhost:11434/v1",
    )

    client = create_llm_client(settings, run_id="run-factory-42")

    assert isinstance(client, LLMClient)
    assert isinstance(client, LiteLLMAdapter)
    assert client._api_key == "custom-secret-key"
    assert client._api_base == "http://localhost:11434/v1"
    assert client._run_id == "run-factory-42"
    assert client._timeout_seconds == settings.llm_timeout_seconds
    assert client._retry_config.max_retries == settings.llm_max_retries


def test_create_llm_client_with_default_settings() -> None:
    """Verify create_llm_client works cleanly with default Settings values."""
    settings = Settings()

    client = create_llm_client(settings)

    assert isinstance(client, LLMClient)
    assert isinstance(client, LiteLLMAdapter)
    assert client._api_key == settings.llm_provider_key
    assert client._api_base is None
    assert client._run_id == ""
    assert client._use_profile_timeout is True
    assert client._use_profile_interval is True


def test_create_llm_client_forwards_provider_api_keys_and_overrides() -> None:
    """Verify create_llm_client forwards provider_api_keys and explicit transport overrides."""
    settings = Settings(
        groq_api_key="gsk-from-settings",
        nvidia_api_key="nvapi-from-settings",
        llm_timeout_seconds=45.0,
        llm_min_request_interval_seconds=1.5,
        llm_enable_thinking=False,
    )

    client = create_llm_client(settings)

    assert isinstance(client, LiteLLMAdapter)
    assert client._provider_api_keys == {
        "GROQ_API_KEY": "gsk-from-settings",
        "NVIDIA_API_KEY": "nvapi-from-settings",
    }
    assert client._timeout_seconds == 45.0
    assert client._min_request_interval_seconds == 1.5
    assert client._use_profile_timeout is False
    assert client._use_profile_interval is False
    assert client._enable_thinking is False
