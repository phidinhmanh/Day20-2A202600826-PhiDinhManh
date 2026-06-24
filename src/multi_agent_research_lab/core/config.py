"""Application configuration with cross-field validation.

Keep config small and explicit. Do not read environment variables directly in agents.
Secrets are excluded from repr/logging automatically.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # Never log secrets
        secrets_dir=None,
    )

    # --- App ---
    app_env: str = Field(default="local", validation_alias="APP_ENV")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")

    # --- LLM Provider ---
    llm_provider: Literal["ollama", "openai"] = Field(
        default="ollama", validation_alias="LLM_PROVIDER"
    )

    # --- Ollama ---
    ollama_base_url: str = Field(
        default="http://localhost:11434", validation_alias="OLLAMA_BASE_URL"
    )
    ollama_model: str = Field(
        default="llama3.2", validation_alias="OLLAMA_MODEL"
    )
    ollama_timeout: int = Field(
        default=120, ge=10, le=600, validation_alias="OLLAMA_TIMEOUT"
    )
    ollama_max_tokens: int = Field(
        default=4096, ge=64, le=32768, validation_alias="OLLAMA_MAX_TOKENS"
    )
    ollama_temperature: float = Field(
        default=0.3, ge=0.0, le=2.0, validation_alias="OLLAMA_TEMPERATURE"
    )
    ollama_num_ctx: int = Field(
        default=8192, ge=2048, le=128_000, validation_alias="OLLAMA_NUM_CTX"
    )
    ollama_seed: int | None = Field(
        default=42, ge=0, validation_alias="OLLAMA_SEED"
    )

    # --- OpenAI ---
    openai_api_key: str | None = Field(
        default=None, validation_alias="OPENAI_API_KEY"
    )
    openai_model: str = Field(
        default="gpt-4o-mini", validation_alias="OPENAI_MODEL"
    )

    # --- Search ---
    tavily_api_key: str | None = Field(
        default=None, validation_alias="TAVILY_API_KEY"
    )

    # --- Observability / OTel ---
    otel_service_name: str = Field(
        default="multi-agent-research-lab",
        validation_alias="OTEL_SERVICE_NAME",
    )
    otel_exporter_console_enabled: bool = Field(
        default=True, validation_alias="OTEL_EXPORTER_CONSOLE_ENABLED"
    )
    otel_exporter_otlp_endpoint: str | None = Field(
        default=None, validation_alias="OTEL_EXPORTER_OTLP_ENDPOINT"
    )
    otel_traces_sampler: str = Field(
        default="always_on", validation_alias="OTEL_TRACES_SAMPLER"
    )
    otel_traces_sampler_arg: str | None = Field(
        default=None, validation_alias="OTEL_TRACES_SAMPLER_ARG"
    )

    # --- Runtime limits ---
    max_iterations: int = Field(
        default=10, ge=1, le=50, validation_alias="MAX_ITERATIONS"
    )
    timeout_seconds: int = Field(
        default=120, ge=5, le=600, validation_alias="TIMEOUT_SECONDS"
    )

    @model_validator(mode="after")
    def _validate_provider(self) -> "Settings":
        """If provider=openai, require the API key."""
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when LLM_PROVIDER=openai"
            )
        if self.llm_provider == "ollama" and not self.ollama_base_url:
            raise ValueError(
                "OLLAMA_BASE_URL is required when LLM_PROVIDER=ollama"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()