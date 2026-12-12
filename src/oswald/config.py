"""Application configuration settings."""

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from oswald.core.llm.adapters.providers import ProviderProfile

DEFAULT_GATEWAY_PROVIDER = "openai"
DEFAULT_PLACEHOLDER_KEY = "your-llm-provider-key-here"
AGENT_ROLES: tuple[str, ...] = ("planner", "coder", "tester", "reviewer")


class Settings(BaseSettings):
    """OSWALD application settings loaded from environment variables or .env."""

    # LLM provider configuration
    llm_provider_key: str = Field(
        default=DEFAULT_PLACEHOLDER_KEY,
        validation_alias="LLM_PROVIDER_KEY",
        description="API key for the configured LLM provider",
        repr=False,
    )
    gemini_api_key: str | None = Field(default=None, validation_alias="GEMINI_API_KEY", repr=False)
    groq_api_key: str | None = Field(default=None, validation_alias="GROQ_API_KEY", repr=False)
    nvidia_api_key: str | None = Field(default=None, validation_alias="NVIDIA_API_KEY", repr=False)
    deepseek_api_key: str | None = Field(
        default=None, validation_alias="DEEPSEEK_API_KEY", repr=False
    )
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY", repr=False)
    anthropic_api_key: str | None = Field(
        default=None, validation_alias="ANTHROPIC_API_KEY", repr=False
    )
    explabs_base_url: str | None = Field(default=None, validation_alias="EXPLABS_BASE_URL")
    explabs_api_key: str | None = Field(
        default=None, validation_alias="EXPLABS_API_KEY", repr=False
    )
    subq_api_key: str | None = Field(default=None, validation_alias="SUBQ_API_KEY", repr=False)
    llm_gateway_provider: str = Field(
        default=DEFAULT_GATEWAY_PROVIDER,
        validation_alias="LLM_GATEWAY_PROVIDER",
        pattern=r"^[a-zA-Z0-9_-]+$",
        description="LiteLLM transport for gateway routes, independent of the served model",
    )
    llm_base_url: str | None = Field(
        default=None,
        validation_alias="LLM_BASE_URL",
        description="Optional custom API base URL for local models or proxy",
    )

    llm_timeout_seconds: float = Field(
        default=90,
        gt=0,
        allow_inf_nan=False,
        validation_alias="LLM_TIMEOUT_SECONDS",
        description="Deadline for each model API request, in seconds",
    )
    llm_max_retries: int = Field(
        default=1,
        ge=0,
        validation_alias="LLM_MAX_RETRIES",
        description="Maximum retries for transient provider failures per completion",
    )
    llm_min_request_interval_seconds: float = Field(
        default=0,
        ge=0,
        allow_inf_nan=False,
        validation_alias="LLM_MIN_REQUEST_INTERVAL_SECONDS",
        description="Minimum spacing between provider requests, including retries, per client",
    )
    llm_max_tokens: int | None = Field(
        default=None,
        gt=0,
        validation_alias="LLM_MAX_TOKENS",
        description="Optional override for maximum output tokens per completion",
    )
    llm_context_window: int | None = Field(
        default=None,
        gt=0,
        validation_alias="LLM_CONTEXT_WINDOW",
        description="Optional override for model context window size",
    )
    llm_enable_thinking: bool = Field(
        default=True,
        validation_alias="LLM_ENABLE_THINKING",
        description="Enable internal reasoning/thinking mode on reasoning models (on by default for coding)",
    )
    llm_stream: bool | None = Field(
        default=None,
        validation_alias="LLM_STREAM",
        description="Optional override for streaming completions (None defers to provider profile)",
    )

    # Task budget ceilings & configurable pricing
    task_max_tokens: int | None = Field(
        default=None,
        gt=0,
        validation_alias="TASK_MAX_TOKENS",
        description="Optional maximum cumulative tokens (prompt + completion) per task",
    )
    task_max_cost_usd: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        validation_alias="TASK_MAX_COST_USD",
        description="Optional maximum cumulative cost in USD per task",
    )
    llm_input_cost_per_million: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        validation_alias="LLM_INPUT_COST_PER_MILLION",
        description="Default input token price in USD per 1M tokens",
    )
    llm_output_cost_per_million: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
        validation_alias="LLM_OUTPUT_COST_PER_MILLION",
        description="Default output token price in USD per 1M tokens",
    )
    llm_model_pricing: dict[str, tuple[float, float]] = Field(
        default_factory=dict,
        validation_alias="LLM_MODEL_PRICING",
        description="Optional per-model (input_per_1m, output_per_1m) USD pricing overrides",
    )

    # Agent model configurations (LiteLLM format, e.g., gemini/gemini-2.0-flash, gpt-4o, claude-3-5-sonnet-20241022)
    default_model: str = Field(
        default="gemini/gemini-2.0-flash",
        validation_alias="DEFAULT_MODEL",
        description="Default LLM model identifier across all agents",
    )
    planner_model: str = Field(
        default_factory=lambda data: data["default_model"],
        validation_alias="PLANNER_MODEL",
        description="Model identifier for the Planner agent",
    )
    coder_model: str = Field(
        default_factory=lambda data: data["default_model"],
        validation_alias="CODER_MODEL",
        description="Model identifier for the Coder agent",
    )
    tester_model: str = Field(
        default_factory=lambda data: data["default_model"],
        validation_alias="TESTER_MODEL",
        description="Model identifier for the Tester agent",
    )
    reviewer_model: str = Field(
        default_factory=lambda data: data["default_model"],
        validation_alias="REVIEWER_MODEL",
        description="Model identifier for the Reviewer agent",
    )

    # Turn ceilings
    planner_max_turns: int = Field(
        default=15,
        ge=1,
        validation_alias="PLANNER_MAX_TURNS",
        description="Maximum turn count for the Planner agent",
    )
    coder_max_turns: int = Field(
        default=25,
        ge=1,
        validation_alias="CODER_MAX_TURNS",
        description="Maximum turn count for the Coder agent",
    )
    tester_max_turns: int = Field(
        default=35,
        ge=1,
        validation_alias="TESTER_MAX_TURNS",
        description="Maximum turn count for the Tester agent",
    )
    reviewer_max_turns: int = Field(
        default=10,
        ge=1,
        validation_alias="REVIEWER_MAX_TURNS",
        description="Maximum turn count for the Reviewer agent",
    )

    # Backing services
    database_url: str = Field(
        default="postgresql+asyncpg://oswald:oswald@localhost:5432/oswald",
        validation_alias="DATABASE_URL",
        description="PostgreSQL connection URL",
    )
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        validation_alias="REDIS_URL",
        description="Redis connection URL",
    )
    log_level: str = Field(
        default="INFO",
        validation_alias="LOG_LEVEL",
        description="Structured logging log level",
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def resolve_llm_profile(self, model: str | None = None) -> "ProviderProfile":
        """Resolve the modular ProviderProfile for the given or default model."""
        from oswald.core.llm.adapters.providers import resolve_provider_profile

        return resolve_provider_profile(model or self.default_model)

    def effective_timeout_seconds(self, model: str | None = None) -> float:
        """Return explicit LLM_TIMEOUT_SECONDS or the active provider profile default."""
        if "llm_timeout_seconds" in self.model_fields_set:
            return self.llm_timeout_seconds
        return self.resolve_llm_profile(model).default_timeout_seconds

    def effective_min_request_interval_seconds(self, model: str | None = None) -> float:
        """Return explicit LLM_MIN_REQUEST_INTERVAL_SECONDS or the active provider profile default."""
        if "llm_min_request_interval_seconds" in self.model_fields_set:
            return self.llm_min_request_interval_seconds
        return self.resolve_llm_profile(model).default_min_request_interval_seconds

    def effective_max_tokens(self, model: str | None = None) -> int:
        """Return explicit LLM_MAX_TOKENS or the active provider profile default."""
        if self.llm_max_tokens is not None:
            return self.llm_max_tokens
        return self.resolve_llm_profile(model).default_max_tokens

    def effective_context_window(self, model: str | None = None) -> int:
        """Return explicit LLM_CONTEXT_WINDOW or the active provider profile default."""
        if self.llm_context_window is not None:
            return self.llm_context_window
        return self.resolve_llm_profile(model).context_window

    def effective_stream(self, model: str | None = None) -> bool | None:
        """Return explicit LLM_STREAM if set, otherwise the active provider profile default."""
        if self.llm_stream is not None:
            return self.llm_stream
        return self.resolve_llm_profile(model).default_stream

    def gateway_urls(self) -> dict[str, str]:
        """Return configured gateway URLs independently of model names."""
        urls = {"LLM_BASE_URL": self.llm_base_url, "EXPLABS_BASE_URL": self.explabs_base_url}
        return {name: url for name, url in urls.items() if url}

    def provider_api_keys(self) -> dict[str, str]:
        """Return non-empty per-provider API keys keyed by their env var name."""
        mapping = {
            "GEMINI_API_KEY": self.gemini_api_key,
            "GROQ_API_KEY": self.groq_api_key,
            "NVIDIA_API_KEY": self.nvidia_api_key,
            "DEEPSEEK_API_KEY": self.deepseek_api_key,
            "OPENAI_API_KEY": self.openai_api_key,
            "ANTHROPIC_API_KEY": self.anthropic_api_key,
            "EXPLABS_API_KEY": self.explabs_api_key,
            "SUBQ_API_KEY": self.subq_api_key,
        }
        return {k: v for k, v in mapping.items() if v}

    def known_secrets(self, user_models: "UserModelConfig | None" = None) -> tuple[str, ...]:
        """Collect all configured non-placeholder secrets for error redaction."""
        secrets = [
            value
            for value in (self.llm_provider_key, *self.provider_api_keys().values())
            if value and value != DEFAULT_PLACEHOLDER_KEY
        ]
        if user_models is not None:
            secrets.extend(entry.api_key for entry in user_models.entries if entry.api_key)
        return tuple(dict.fromkeys(secrets))


class ModelEndpointConfig(BaseModel):
    """A user-configured model entry with optional API key and provider base URL."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = ""
    model: str = Field(min_length=1)
    api_key: str | None = Field(default=None, repr=False)
    base_url: str | None = None


class UserModelConfig(BaseModel):
    """Persisted user catalog of model endpoints and per-agent assignments."""

    model_config = ConfigDict(extra="forbid")

    entries: list[ModelEndpointConfig] = Field(default_factory=list)
    agent_entries: dict[str, str] = Field(default_factory=dict)
    agent_models: dict[str, str] = Field(default_factory=dict)


def mask_secret(value: str | None) -> str:
    """Return a masked display representation of an API key."""
    if not value:
        return ""
    stripped = value.strip()
    if not stripped:
        return ""
    if len(stripped) <= 4:
        return "****"
    return f"****{stripped[-4:]}"


def user_models_config_path() -> Path:
    """Return the path to the persisted user model configuration JSON file."""
    override = os.getenv("OSWALD_MODELS_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.getenv("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "oswald" / "models.json"


def load_user_model_config(path: Path | None = None) -> UserModelConfig:
    """Load persisted user model configuration, or return an empty config if absent."""
    target = path or user_models_config_path()
    if not target.is_file():
        return UserModelConfig()
    raw = target.read_text(encoding="utf-8")
    return UserModelConfig.model_validate_json(raw)


def save_user_model_config(config: UserModelConfig, path: Path | None = None) -> Path:
    """Atomically write user model configuration with owner-only permissions."""
    target = path or user_models_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = config.model_dump_json(indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".models.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        if os.name == "posix":
            tmp_path.chmod(0o600)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target
