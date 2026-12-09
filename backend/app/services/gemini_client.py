"""Shared Google GenAI SDK client factory and error-mapping helpers."""

import hashlib
import logging

from fastapi import status
from google import genai
from google.genai import errors, types

from app.core.config import Settings
from app.services.exceptions import (
    LLMConfigurationError,
    LLMProviderError,
    LLMServiceError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)


def normalize_model_id(model_name: str) -> str:
    """Strip any leading 'models/' resource prefix for consistent identification."""
    return model_name.strip().removeprefix("models/")


def resolve_gemini_api_key(settings: Settings) -> str:
    """Extract the configured Gemini API key without exposing it in logs."""
    if settings.GEMINI_API_KEY is None:
        raise LLMConfigurationError()
    api_key = settings.GEMINI_API_KEY.get_secret_value().strip()
    if not api_key:
        raise LLMConfigurationError()
    return api_key


def api_key_fingerprint(api_key: str) -> str:
    """Return a non-reversible digest for cache invalidation without storing the raw key."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def create_gemini_client(api_key: str, timeout_seconds: float) -> genai.Client:
    """Create a configured Google GenAI client with request timeout."""
    timeout_ms = int(timeout_seconds * 1000)
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def map_gemini_api_error(
    exc: errors.APIError,
    model_id: str | None = None,
) -> LLMServiceError:
    """Translate Google GenAI API errors into sanitized HTTP-friendly errors."""
    code = getattr(exc, "code", None)
    api_status = getattr(exc, "status", None)

    logger.warning(
        "Gemini API error encountered (code=%s, status=%s, model=%s).",
        code,
        api_status,
        model_id,
    )

    if code in (401, 403):
        return LLMProviderError(
            message="Gemini authentication failed. Verify server API key configuration.",
            status_code=status.HTTP_502_BAD_GATEWAY,
        )
    if code == 404:
        detail = (
            f"Gemini model '{model_id}' was not found or is not available."
            if model_id
            else "Requested Gemini resource was not found."
        )
        return LLMProviderError(
            message=detail,
            status_code=status.HTTP_404_NOT_FOUND,
        )
    if code == 400:
        return LLMProviderError(
            message="Gemini rejected the request parameters.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    if code in (408, 504):
        return LLMTimeoutError("Gemini API request timed out.")
    if code == 429:
        return LLMProviderError(
            message="Gemini API rate limit or quota exceeded. Please try again later.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        )
    if code in (500, 502, 503):
        return LLMProviderError(
            message="Gemini API service is temporarily unavailable.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    return LLMProviderError(
        message="Upstream Gemini API error occurred.",
        status_code=status.HTTP_502_BAD_GATEWAY,
    )
