"""Application configuration settings."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """OSWALD application settings loaded from environment variables or .env."""

    # LLM provider configuration
    llm_provider_key: str = Field(
        default="your-llm-provider-key-here",
        validation_alias="LLM_PROVIDER_KEY",
        description="API key for the configured LLM provider",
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
        default="gemini/gemini-2.0-flash",
        validation_alias="PLANNER_MODEL",
        description="Model identifier for the Planner agent",
    )
    coder_model: str = Field(
        default="gemini/gemini-2.0-flash",
        validation_alias="CODER_MODEL",
        description="Model identifier for the Coder agent",
    )
    tester_model: str = Field(
        default="gemini/gemini-2.0-flash",
        validation_alias="TESTER_MODEL",
        description="Model identifier for the Tester agent",
    )
    reviewer_model: str = Field(
        default="gemini/gemini-2.0-flash",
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
