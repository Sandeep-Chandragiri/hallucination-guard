"""Dynamic Gemini model discovery and capability registry."""

import asyncio
import logging
import time
from functools import lru_cache
from typing import Annotated

import httpx
import httpx2
from fastapi import Depends, status
from google.genai import errors, types

from app.core.config import Settings, get_settings
from app.schemas.llm import ModelInfo
from app.services.exceptions import (
    LLMProviderError,
    LLMTimeoutError,
    LLMUnsupportedModelError,
)
from app.services.gemini_client import (
    api_key_fingerprint,
    create_gemini_client,
    map_gemini_api_error,
    normalize_model_id,
    resolve_gemini_api_key,
)

logger = logging.getLogger(__name__)

_REQUIRED_GENERATION_ACTION = "generateContent"


def is_image_only_model(
    *,
    model_id: str,
    display_name: str | None,
    description: str | None,
) -> bool:
    """Detect image-generation-only models from API metadata without hardcoding IDs."""
    lowered_id = model_id.lower()
    lowered_display = (display_name or "").strip().lower()
    lowered_desc = (description or "").strip().lower()

    if (
        lowered_id.endswith("-image")
        or "-image-" in lowered_id
        or "nano-banana" in lowered_id
        or lowered_id.startswith("imagen")
    ):
        return True

    if (
        "nano banana" in lowered_display
        or lowered_display.endswith(" image")
        or "image generation" in lowered_display
    ):
        return True

    if (
        "image generation" in lowered_desc
        or "generate images" in lowered_desc
        or "preview image" in lowered_desc
        or lowered_desc.rstrip(".").endswith(" image")
    ):
        return True

    return False


def is_text_generation_compatible(
    *,
    model_id: str,
    display_name: str | None,
    description: str | None,
    supported_actions: list[str],
) -> bool:
    """Return True when a discovered Gemini model supports text generation."""
    if _REQUIRED_GENERATION_ACTION not in supported_actions:
        return False

    return not is_image_only_model(
        model_id=model_id,
        display_name=display_name,
        description=description,
    )


class GeminiModelRegistry:
    """In-memory TTL registry of Gemini models discovered dynamically from the API."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._models: dict[str, ModelInfo] = {}
        self._expires_at: float = 0.0
        self._key_digest: str | None = None

    def _is_cache_valid(self, key_digest: str) -> bool:
        """Check whether the cached snapshot matches the active key and TTL."""
        return (
            bool(self._models)
            and self._key_digest == key_digest
            and time.monotonic() < self._expires_at
        )

    @staticmethod
    def _build_entry(item: types.Model) -> ModelInfo | None:
        """Convert an SDK Model object into a ModelInfo registry entry."""
        raw_name = item.name or ""
        model_id = normalize_model_id(raw_name)
        if not model_id or "gemini" not in model_id.lower():
            return None

        supported_actions = list(item.supported_actions or [])
        compatible = is_text_generation_compatible(
            model_id=model_id,
            display_name=item.display_name,
            description=item.description,
            supported_actions=supported_actions,
        )

        return ModelInfo(
            model_id=model_id,
            display_name=item.display_name,
            description=item.description,
            input_token_limit=item.input_token_limit,
            output_token_limit=item.output_token_limit,
            supported_actions=supported_actions,
            text_generation_compatible=compatible,
        )

    async def _discover_models(self, api_key: str, timeout_seconds: float) -> dict[str, ModelInfo]:
        """Fetch live Gemini model metadata asynchronously from the Google GenAI SDK."""
        client = create_gemini_client(api_key, timeout_seconds)
        discovered: dict[str, ModelInfo] = {}
        try:
            pager = await client.aio.models.list()
            async for item in pager:
                entry = self._build_entry(item)
                if entry is not None:
                    discovered[entry.model_id] = entry
        finally:
            await client.aio.aclose()

        return dict(sorted(discovered.items(), key=lambda pair: pair[0]))

    async def refresh(
        self,
        settings: Settings,
        *,
        force: bool = False,
    ) -> dict[str, ModelInfo]:
        """Return cached models or refresh them from the Gemini API."""
        api_key = resolve_gemini_api_key(settings)
        key_digest = api_key_fingerprint(api_key)

        if not force and self._is_cache_valid(key_digest):
            return self._models

        async with self._lock:
            if not force and self._is_cache_valid(key_digest):
                return self._models

            try:
                discovered = await asyncio.wait_for(
                    self._discover_models(api_key, settings.GEMINI_TIMEOUT_SECONDS),
                    timeout=settings.GEMINI_TIMEOUT_SECONDS,
                )
            except (
                TimeoutError,
                asyncio.TimeoutError,
                httpx.TimeoutException,
                httpx2.TimeoutException,
            ) as exc:
                logger.warning("Gemini model discovery timed out.")
                if not force and self._models and self._key_digest == key_digest:
                    logger.info("Serving last known Gemini model registry snapshot after timeout.")
                    return self._models
                raise LLMTimeoutError("Timed out while retrieving Gemini models.") from exc
            except errors.APIError as exc:
                if (
                    not force
                    and self._models
                    and self._key_digest == key_digest
                    and getattr(exc, "code", None) not in (401, 403)
                ):
                    logger.warning(
                        "Transient Gemini API error during refresh; serving cached registry."
                    )
                    return self._models
                raise map_gemini_api_error(exc) from exc
            except (httpx.HTTPError, httpx2.HTTPError) as exc:
                logger.warning(
                    "Network error during Gemini model discovery (error=%s).",
                    type(exc).__name__,
                )
                if not force and self._models and self._key_digest == key_digest:
                    logger.info("Serving last known Gemini model registry snapshot after network error.")
                    return self._models
                raise LLMProviderError(
                    message="Failed to retrieve models from the Gemini API.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                ) from exc

            self._models = discovered
            self._key_digest = key_digest
            self._expires_at = time.monotonic() + settings.MODEL_REGISTRY_TTL_SECONDS
            return self._models

    async def get_all_models(
        self,
        settings: Settings,
        *,
        force_refresh: bool = False,
    ) -> list[ModelInfo]:
        """Return all discovered Gemini models in the registry."""
        registry = await self.refresh(settings, force=force_refresh)
        return list(registry.values())

    async def get_compatible_models(
        self,
        settings: Settings,
        *,
        force_refresh: bool = False,
    ) -> list[ModelInfo]:
        """Return discovered Gemini models compatible with text generation."""
        registry = await self.refresh(settings, force=force_refresh)
        return [
            entry
            for entry in registry.values()
            if _REQUIRED_GENERATION_ACTION in entry.supported_actions
            and entry.text_generation_compatible
        ]

    async def validate_text_model(
        self,
        model_id: str,
        settings: Settings,
    ) -> ModelInfo:
        """Verify that model_id exists in the registry and supports text generation."""
        normalized = normalize_model_id(model_id)
        if not normalized:
            raise LLMUnsupportedModelError("Model identifier must not be empty.")

        registry = await self.refresh(settings)
        entry = registry.get(normalized)

        if entry is None:
            raise LLMUnsupportedModelError(
                f"Model '{normalized}' is not available in the discovered Gemini model registry."
            )
        if _REQUIRED_GENERATION_ACTION not in entry.supported_actions:
            raise LLMUnsupportedModelError(
                f"Model '{normalized}' does not support '{_REQUIRED_GENERATION_ACTION}'."
            )
        if not entry.text_generation_compatible:
            raise LLMUnsupportedModelError(
                f"Model '{normalized}' is not compatible with text generation."
            )

        return entry


@lru_cache
def _get_shared_registry() -> GeminiModelRegistry:
    """Return the process-wide shared GeminiModelRegistry instance."""
    return GeminiModelRegistry()


def get_model_registry() -> GeminiModelRegistry:
    """FastAPI dependency returning the shared GeminiModelRegistry."""
    return _get_shared_registry()


# Annotated alias for route/service dependency injection.
ModelRegistryDep = Annotated[GeminiModelRegistry, Depends(get_model_registry)]
