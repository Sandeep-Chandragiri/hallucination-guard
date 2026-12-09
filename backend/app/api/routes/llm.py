"""LLM generation and dynamic Gemini model discovery endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.core.config import Settings, get_settings
from app.schemas.llm import GenerateRequest, GenerateResponse, ModelsResponse
from app.services.exceptions import LLMServiceError
from app.services.gemini_client import normalize_model_id
from app.services.llm_service import GeminiService, get_llm_service

router = APIRouter(prefix="/llm", tags=["LLM"])


@router.post(
    "/generate",
    response_model=GenerateResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Text with Gemini",
    description=(
        "Validate the requested Gemini model against the discovered model registry "
        "and generate a text response."
    ),
)
async def generate_response(
    payload: GenerateRequest,
    llm_service: Annotated[GeminiService, Depends(get_llm_service)],
) -> GenerateResponse:
    """Validate input and model compatibility, then generate text via Gemini."""
    try:
        generated_text, used_model = await llm_service.generate_text(
            prompt=payload.prompt,
            model=payload.model,
            temperature=payload.temperature,
        )
    except LLMServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from exc

    return GenerateResponse(
        generated_text=generated_text,
        model=used_model,
        status="success",
    )


@router.get(
    "/models",
    response_model=ModelsResponse,
    status_code=status.HTTP_200_OK,
    summary="List Compatible Gemini Models",
    description=(
        "Dynamically discover available Gemini models from the API and return those "
        "compatible with text generation."
    ),
)
async def list_models(
    settings: Annotated[Settings, Depends(get_settings)],
    llm_service: Annotated[GeminiService, Depends(get_llm_service)],
    refresh: bool = Query(
        default=False,
        description="Bypass the registry cache and force a fresh model discovery call.",
    ),
) -> ModelsResponse:
    """Return dynamically discovered, text-compatible Gemini models."""
    try:
        models = await llm_service.list_models(force_refresh=refresh)
    except LLMServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from exc

    return ModelsResponse(
        default_model=normalize_model_id(settings.GEMINI_MODEL),
        models=models,
        total=len(models),
    )
