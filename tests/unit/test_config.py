"""Unit tests for configuration and settings."""

import os
from pathlib import Path

import pytest
from pydantic_settings import SettingsConfigDict

from oswald.config import (
    ModelEndpointConfig,
    Settings,
    UserModelConfig,
    load_user_model_config,
    mask_secret,
    save_user_model_config,
    user_models_config_path,
)


def test_default_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default application settings without external env files."""
    monkeypatch.setattr(Settings, "model_config", SettingsConfigDict(env_file=None, extra="ignore"))
    monkeypatch.delenv("LLM_PROVIDER_KEY", raising=False)
    settings = Settings()
    assert settings.llm_provider_key == "your-llm-provider-key-here"
    assert settings.llm_base_url is None
    assert settings.default_model == "gemini/gemini-2.0-flash"
    assert settings.planner_model == "gemini/gemini-2.0-flash"
    assert settings.coder_model == "gemini/gemini-2.0-flash"
    assert settings.tester_model == "gemini/gemini-2.0-flash"
    assert settings.reviewer_model == "gemini/gemini-2.0-flash"
    assert "postgresql" in settings.database_url
    assert "redis" in settings.redis_url
    assert settings.log_level == "INFO"


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify settings loaded from environment variable overrides."""
    monkeypatch.setattr(Settings, "model_config", SettingsConfigDict(env_file=None, extra="ignore"))
    monkeypatch.setenv("LLM_PROVIDER_KEY", "test-llm-key-12345")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("DEFAULT_MODEL", "openai/gpt-4o")
    monkeypatch.setenv("PLANNER_MODEL", "claude-3-5-sonnet-20241022")
    monkeypatch.setenv("CODER_MODEL", "deepseek/deepseek-coder")
    monkeypatch.setenv("TESTER_MODEL", "openai/gpt-4o-mini")
    monkeypatch.setenv("REVIEWER_MODEL", "gemini/gemini-1.5-pro")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://user:pass@db:5432/testdb")
    monkeypatch.setenv("REDIS_URL", "redis://queue:6379/1")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = Settings()
    assert settings.llm_provider_key == "test-llm-key-12345"
    assert settings.llm_base_url == "http://localhost:11434/v1"
    assert settings.default_model == "openai/gpt-4o"
    assert settings.planner_model == "claude-3-5-sonnet-20241022"
    assert settings.coder_model == "deepseek/deepseek-coder"
    assert settings.tester_model == "openai/gpt-4o-mini"
    assert settings.reviewer_model == "gemini/gemini-1.5-pro"
    assert settings.database_url == "postgresql+asyncpg://user:pass@db:5432/testdb"
    assert settings.redis_url == "redis://queue:6379/1"
    assert settings.log_level == "DEBUG"


def test_user_model_config_persistence_and_secret_masking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify UserModelConfig round-trip persistence, 0o600 permissions, and secret masking."""
    config_file = tmp_path / "oswald" / "models.json"
    monkeypatch.setenv("OSWALD_MODELS_CONFIG", str(config_file))
    assert user_models_config_path() == config_file
    assert load_user_model_config() == UserModelConfig()

    cfg = UserModelConfig(
        entries=[
            ModelEndpointConfig(
                id="work-openai",
                label="Work OpenAI",
                model="openai/gpt-4o",
                api_key="sk-secret-value-1234",
                base_url="https://proxy.example.com/v1",
            )
        ],
        agent_entries={"coder": "work-openai"},
        agent_models={"planner": "anthropic/claude-3-5-sonnet-20241022"},
    )
    assert "sk-secret-value-1234" not in repr(cfg)
    saved_path = save_user_model_config(cfg)
    assert saved_path == config_file
    if os.name == "posix":
        assert (saved_path.stat().st_mode & 0o777) == 0o600

    reloaded = load_user_model_config()
    assert reloaded == cfg
    assert mask_secret("sk-secret-value-1234") == "****1234"
    assert mask_secret("abcd") == "****"
    assert mask_secret(None) == ""


def test_role_models_inherit_default_unless_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_MODEL", "gateway/Org/Model:tag")
    monkeypatch.setenv("REVIEWER_MODEL", "gateway/Reviewer")
    settings = Settings()
    assert (
        settings.planner_model
        == settings.coder_model
        == settings.tester_model
        == "gateway/Org/Model:tag"
    )
    assert settings.reviewer_model == "gateway/Reviewer"
