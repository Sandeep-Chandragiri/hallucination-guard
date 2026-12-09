"""Pydantic schemas for Gemini LLM generation and model discovery endpoints."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GenerateRequest(BaseModel):
    """Request payload for text generation using Google Gemini."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "prompt": "Explain what artificial intelligence is in three sentences.",
                "model": None,
                "temperature": 0.7,
            }
        }
    )

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=32000,
        description="Prompt text to send to the Gemini model.",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional Gemini model ID. Defaults to GEMINI_MODEL from config.",
    )
    temperature: float | None = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature between 0.0 and 2.0.",
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt_not_blank(cls, value: str) -> str:
        """Ensure prompt contains non-whitespace characters."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Prompt must not be empty or whitespace only.")
        return stripped

    @field_validator("model")
    @classmethod
    def normalize_model(cls, value: str | None) -> str | None:
        """Strip whitespace from model ID and treat blank strings as None."""
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class GenerateResponse(BaseModel):
    """Response payload returned after successful text generation."""

    model_config = ConfigDict(frozen=True)

    generated_text: str = Field(..., description="Generated response text from Gemini.")
    model: str = Field(..., description="Gemini model ID used to generate the response.")
    status: Literal["success"] = Field(
        default="success",
        description="Generation execution status.",
    )


class ModelInfo(BaseModel):
    """Registry entry describing a discovered Gemini model and its capabilities."""

    model_config = ConfigDict(frozen=True)

    model_id: str = Field(..., description="Normalized Gemini model identifier.")
    display_name: str | None = Field(
        default=None,
        description="Human-readable model name.",
    )
    description: str | None = Field(
        default=None,
        description="Summary of model capabilities.",
    )
    input_token_limit: int | None = Field(
        default=None,
        description="Maximum supported input token count.",
    )
    output_token_limit: int | None = Field(
        default=None,
        description="Maximum supported output token count.",
    )
    supported_actions: list[str] = Field(
        default_factory=list,
        description="Supported API actions for this model.",
    )
    text_generation_compatible: bool = Field(
        default=True,
        description="Whether the model is compatible with text generation.",
    )


class ModelsResponse(BaseModel):
    """Response payload listing discovered text-compatible Gemini models."""

    model_config = ConfigDict(frozen=True)

    default_model: str = Field(..., description="Default configured Gemini model ID.")
    models: list[ModelInfo] = Field(
        ...,
        description="Available Gemini models compatible with text generation.",
    )
    total: int = Field(..., ge=0, description="Total number of compatible models returned.")
