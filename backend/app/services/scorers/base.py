"""Shared helpers, LangChain Gemini adapter, and exception mapping for UQLM scorers."""

import asyncio
import logging
import math
from typing import Any

import httpx
import httpx2
from fastapi import status
from google.genai import errors as genai_errors
from langchain_core.outputs import ChatResult
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai._common import GoogleGenerativeAIError

from app.core.config import Settings
from app.services.exceptions import (
    LLMProviderError,
    LLMServiceError,
    LLMTimeoutError,
    UQLMExecutionError,
)
from app.services.gemini_client import (
    map_gemini_api_error,
    normalize_model_id,
    resolve_gemini_api_key,
)
from app.services.model_registry import GeminiModelRegistry

logger = logging.getLogger(__name__)


class UQLMGeminiChatModel(ChatGoogleGenerativeAI):
    """ChatGoogleGenerativeAI adapter normalizing response content to plain strings for UQLM."""

    @staticmethod
    def _normalize_result(chat_result: ChatResult) -> ChatResult:
        """Convert structured text content blocks into plain strings expected by UQLM."""
        for generation in chat_result.generations:
            message = generation.message
            if not isinstance(message.content, str):
                message.content = str(message.text or "")
        return chat_result

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        return self._normalize_result(result)

    async def _agenerate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        result = await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        return self._normalize_result(result)


def build_gemini_chat_model(
    settings: Settings,
    *,
    model_id: str,
    temperature: float = 0.7,
) -> UQLMGeminiChatModel:
    """Instantiate a LangChain Gemini chat model reusing centralized settings."""
    resolve_gemini_api_key(settings)
    normalized = normalize_model_id(model_id)
    return UQLMGeminiChatModel(
        model=normalized,
        google_api_key=settings.GEMINI_API_KEY,
        temperature=temperature,
        timeout=settings.GEMINI_TIMEOUT_SECONDS,
        max_retries=1,
    )


async def resolve_judge_models(
    *,
    requested_models: list[str] | None,
    fallback_model: str,
    settings: Settings,
    registry: GeminiModelRegistry,
    minimum_judges: int = 2,
) -> list[str]:
    """Validate requested judge models or select compatible defaults from the registry."""
    if requested_models:
        validated: list[str] = []
        for candidate in requested_models:
            entry = await registry.validate_text_model(candidate, settings)
            validated.append(entry.model_id)
        return validated

    compatible = await registry.get_compatible_models(settings)
    compatible_ids = {entry.model_id for entry in compatible}

    selected: list[str] = []
    for configured in settings.UQLM_JUDGE_MODELS:
        normalized = normalize_model_id(configured)
        if normalized in compatible_ids and normalized not in selected:
            selected.append(normalized)

    normalized_fallback = normalize_model_id(fallback_model)
    if normalized_fallback in compatible_ids and normalized_fallback not in selected:
        selected.insert(0, normalized_fallback)

    for entry in compatible:
        if len(selected) >= minimum_judges:
            break
        if entry.model_id not in selected:
            selected.append(entry.model_id)

    if not selected:
        entry = await registry.validate_text_model(normalized_fallback, settings)
        selected.append(entry.model_id)

    while len(selected) < minimum_judges:
        selected.append(selected[0])

    return selected


def clean_score(value: Any) -> float | None:
    """Convert a scalar numeric score to a finite float in [0.0, 1.0], or None if NaN."""
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    if -1e-9 <= numeric < 0.0:
        numeric = 0.0
    elif 1.0 < numeric <= 1.0 + 1e-9:
        numeric = 1.0
    return round(numeric, 6)


def map_scorer_exception(exc: Exception, model_id: str | None = None) -> LLMServiceError:
    """Translate UQLM, LangChain, and Google GenAI exceptions into safe domain errors."""
    if isinstance(exc, LLMServiceError):
        return exc

    if isinstance(
        exc,
        (
            TimeoutError,
            asyncio.TimeoutError,
            httpx.TimeoutException,
            httpx2.TimeoutException,
        ),
    ):
        return LLMTimeoutError("UQLM scoring timed out while waiting on Gemini.")

    if isinstance(exc, genai_errors.APIError):
        return map_gemini_api_error(exc, model_id=model_id)

    cause = getattr(exc, "__cause__", None)
    if isinstance(cause, genai_errors.APIError):
        return map_gemini_api_error(cause, model_id=model_id)

    if isinstance(exc, GoogleGenerativeAIError):
        logger.warning(
            "LangChain Gemini error during UQLM scoring (type=%s, model=%s).",
            type(exc).__name__,
            model_id,
        )
        return LLMProviderError(
            message="Gemini provider call failed during UQLM evaluation.",
            status_code=status.HTTP_502_BAD_GATEWAY,
        )

    if isinstance(exc, (httpx.HTTPError, httpx2.HTTPError)):
        logger.warning(
            "Network error during UQLM scoring (type=%s, model=%s).",
            type(exc).__name__,
            model_id,
        )
        return LLMProviderError(
            message="Network error communicating with Gemini during UQLM scoring.",
            status_code=status.HTTP_502_BAD_GATEWAY,
        )

    if isinstance(exc, ValueError):
        return UQLMExecutionError(
            message=f"Invalid UQLM scorer configuration: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    logger.exception("Unexpected UQLM execution failure (model=%s).", model_id)
    return UQLMExecutionError()
