"""Google Gemini LLM generation service using the official google-genai SDK."""

import asyncio
import logging
from typing import Annotated

import httpx
import httpx2
from fastapi import Depends, status
from google.genai import errors, types

from app.core.config import Settings, get_settings
from app.schemas.llm import ModelInfo
from app.services.exceptions import (
    LLMEmptyResponseError,
    LLMProviderError,
    LLMTimeoutError,
)
from app.services.gemini_client import (
    create_gemini_client,
    map_gemini_api_error,
    normalize_model_id,
    resolve_gemini_api_key,
)
from app.services.model_registry import GeminiModelRegistry, get_model_registry

logger = logging.getLogger(__name__)


class GeminiService:
    """Async service coordinating Gemini model validation and text generation."""

    def __init__(
        self,
        settings: Settings,
        registry: GeminiModelRegistry,
    ) -> None:
        self._settings = settings
        self._registry = registry

    @staticmethod
    def _extract_response_text(response: types.GenerateContentResponse) -> str:
        """Safely extract non-empty text from a Gemini response."""
        try:
            text = response.text
        except ValueError as exc:
            raise LLMEmptyResponseError(
                "Gemini returned no text content (response may have been blocked or non-text)."
            ) from exc

        if not text or not text.strip():
            raise LLMEmptyResponseError("Gemini returned an empty response.")

        return text.strip()

    async def generate_text(
        self,
        *,
        prompt: str,
        model: str | None = None,
        temperature: float | None = 0.7,
    ) -> tuple[str, str]:
        """Validate the target model against the registry and generate text."""
        api_key = resolve_gemini_api_key(self._settings)
        requested_model = normalize_model_id(model or self._settings.GEMINI_MODEL)

        validated = await self._registry.validate_text_model(
            requested_model,
            self._settings,
        )
        target_model = validated.model_id

        config = (
            types.GenerateContentConfig(temperature=temperature)
            if temperature is not None
            else None
        )

        client = create_gemini_client(api_key, self._settings.GEMINI_TIMEOUT_SECONDS)
        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=target_model,
                    contents=prompt,
                    config=config,
                ),
                timeout=self._settings.GEMINI_TIMEOUT_SECONDS,
            )
        except (
            TimeoutError,
            asyncio.TimeoutError,
            httpx.TimeoutException,
            httpx2.TimeoutException,
        ) as exc:
            logger.warning("Gemini generate_content timed out (model=%s).", target_model)
            raise LLMTimeoutError() from exc
        except errors.APIError as exc:
            raise map_gemini_api_error(exc, model_id=target_model) from exc
        except (httpx.HTTPError, httpx2.HTTPError) as exc:
            logger.warning(
                "Network error communicating with Gemini (model=%s, error=%s).",
                target_model,
                type(exc).__name__,
            )
            raise LLMProviderError(
                message="Failed to communicate with the Gemini API.",
                status_code=status.HTTP_502_BAD_GATEWAY,
            ) from exc
        finally:
            await client.aio.aclose()

        generated_text = self._extract_response_text(response)
        return generated_text, target_model

    async def list_models(self, *, force_refresh: bool = False) -> list[ModelInfo]:
        """Return dynamically discovered Gemini models compatible with text generation."""
        return await self._registry.get_compatible_models(
            self._settings,
            force_refresh=force_refresh,
        )


def get_llm_service(
    settings: Annotated[Settings, Depends(get_settings)],
    registry: Annotated[GeminiModelRegistry, Depends(get_model_registry)],
) -> GeminiService:
    """FastAPI dependency returning a GeminiService instance."""
    return GeminiService(settings=settings, registry=registry)
