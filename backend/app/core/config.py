"""Application settings loaded securely from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = BASE_DIR / ".env"

# Load .env into process environment without overriding existing system variables.
load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)


class Settings(BaseSettings):
    """Centralized application configuration."""

    APP_NAME: str = "Hallucination Guard"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "UQLM-powered LLM Hallucination Detection Platform."
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"

    DOCS_URL: str = "/docs"
    REDOC_URL: str = "/redoc"
    OPENAPI_URL: str = "/openapi.json"

    ALLOWED_ORIGINS: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"]
    )
    API_SECRET_KEY: SecretStr | None = None

    # Google Gemini configuration
    GEMINI_API_KEY: SecretStr | None = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0.0, le=300.0)
    MODEL_REGISTRY_TTL_SECONDS: int = Field(default=300, ge=0, le=86400)

    # UQLM Hallucination Detection configuration
    UQLM_DEFAULT_NUM_RESPONSES: int = Field(default=3, ge=2, le=10)
    UQLM_SAMPLING_TEMPERATURE: float = Field(default=1.0, gt=0.0, le=2.0)
    UQLM_JUDGE_MODELS: list[str] = Field(
        default_factory=lambda: ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    )
    UQLM_EXECUTION_TIMEOUT_SECONDS: float = Field(default=120.0, gt=0.0, le=600.0)
    UQLM_DEVICE: str | None = None

    model_config = SettingsConfigDict(
        env_file=ENV_FILE_PATH,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
