"""Pydantic v2 schemas for UQLM hallucination detection endpoints."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AnalysisMode = Literal["prompt", "answer"]
ScoringMethod = Literal["black_box", "llm_panel", "white_box", "ensemble"]
ScorerStatus = Literal["completed", "unsupported", "unavailable", "failed"]
JudgeScoringTemplate = Literal[
    "true_false_uncertain",
    "true_false",
    "continuous",
    "likert",
]

VALID_BLACK_BOX_SCORERS: tuple[str, ...] = (
    "semantic_negentropy",
    "noncontradiction",
    "exact_match",
    "cosine_sim",
    "bert_score",
    "entailment",
    "semantic_sets_confidence",
)

WHITE_BOX_SCORER_NAMES: tuple[str, ...] = (
    "min_probability",
    "sequence_probability",
    "min_token_negentropy",
    "mean_token_negentropy",
    "probability_margin",
    "semantic_negentropy",
    "semantic_density",
    "monte_carlo_probability",
    "consistency_and_confidence",
    "p_true",
)


class DetectionScorerOptions(BaseModel):
    """Configurable UQLM scorer parameters."""

    num_responses: int = Field(
        default=3,
        ge=2,
        le=10,
        description="Number of sampled candidate responses for consistency-based scorers.",
    )
    sampling_temperature: float = Field(
        default=1.0,
        gt=0.0,
        le=2.0,
        description="Sampling temperature (> 0.0) used when generating candidate responses.",
    )
    black_box_scorers: list[str] | None = Field(
        default=None,
        description=(
            "Optional list of UQLM BlackBoxUQ scorers. Defaults to UQLM's standard set "
            "when omitted."
        ),
    )
    judge_models: list[str] | None = Field(
        default=None,
        description="Optional Gemini-compatible model IDs to use as LLM judges.",
    )
    scoring_templates: list[JudgeScoringTemplate] | None = Field(
        default=None,
        description=(
            "Optional UQLM judge scoring templates ('true_false_uncertain', 'true_false', "
            "'continuous', 'likert'). Must match judge count if provided."
        ),
    )
    explanations: bool = Field(
        default=False,
        description="Whether LLM Panel judges should return textual explanations alongside scores.",
    )
    include_sampled_responses: bool = Field(
        default=False,
        description="Whether to include sampled candidate responses in scorer details.",
    )

    @field_validator("black_box_scorers")
    @classmethod
    def validate_black_box_scorers(cls, value: list[str] | None) -> list[str] | None:
        """Ensure provided black-box scorer names are non-empty and valid UQLM scorers."""
        if value is None:
            return None
        cleaned = [item.strip() for item in value if item and item.strip()]
        if not cleaned:
            raise ValueError("black_box_scorers must contain at least one scorer name.")
        invalid = [item for item in cleaned if item not in VALID_BLACK_BOX_SCORERS]
        if invalid:
            raise ValueError(
                f"Unsupported black-box scorer(s): {invalid}. "
                f"Supported options: {list(VALID_BLACK_BOX_SCORERS)}."
            )
        return list(dict.fromkeys(cleaned))

    @field_validator("judge_models")
    @classmethod
    def validate_judge_models(cls, value: list[str] | None) -> list[str] | None:
        """Ensure provided judge model IDs are non-empty strings."""
        if value is None:
            return None
        cleaned = [item.strip() for item in value if item and item.strip()]
        if not cleaned:
            raise ValueError("judge_models must contain at least one Gemini model ID.")
        return cleaned

    @model_validator(mode="after")
    def validate_templates_match_judges(self) -> "DetectionScorerOptions":
        """Ensure scoring_templates length matches judge_models when both are provided."""
        if (
            self.scoring_templates is not None
            and self.judge_models is not None
            and len(self.scoring_templates) != len(self.judge_models)
        ):
            raise ValueError(
                "scoring_templates length must equal judge_models length when both are provided."
            )
        return self


class DetectionScoreRequest(BaseModel):
    """Request payload for running UQLM hallucination detection."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "mode": "prompt",
                    "prompt": "What is the capital of France and why is it historically significant?",
                    "model": "gemini-3.5-flash-lite",
                    "scoring_method": "black_box",
                    "temperature": 0.7,
                    "options": {
                        "num_responses": 3,
                        "sampling_temperature": 1.0,
                        "black_box_scorers": ["cosine_sim", "exact_match"],
                    },
                },
                {
                    "mode": "answer",
                    "prompt": "What is the capital of Australia?",
                    "answer": "The capital of Australia is Canberra.",
                    "model": "gemini-3.5-flash-lite",
                    "scoring_method": "llm_panel",
                    "options": {
                        "judge_models": [
                            "gemini-3.5-flash-lite",
                            "gemini-3.1-flash-lite",
                        ],
                        "explanations": True,
                    },
                },
            ]
        }
    )

    mode: AnalysisMode = Field(
        ...,
        description="Analysis mode: 'prompt' generates an answer first; 'answer' scores a supplied answer.",
    )
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=32000,
        description="Original prompt or question.",
    )
    answer: str | None = Field(
        default=None,
        max_length=32000,
        description="Existing AI-generated answer (required when mode='answer'; must be omitted when mode='prompt').",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Gemini model ID used for answer generation and/or candidate sampling. Defaults to GEMINI_MODEL.",
    )
    scoring_method: ScoringMethod = Field(
        default="black_box",
        description="UQLM detection method to execute.",
    )
    temperature: float | None = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Generation temperature used in 'prompt' mode.",
    )
    options: DetectionScorerOptions = Field(
        default_factory=DetectionScorerOptions,
        description="Optional UQLM scorer configuration.",
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt_not_blank(cls, value: str) -> str:
        """Ensure prompt contains non-whitespace characters."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Prompt must not be empty or whitespace only.")
        return stripped

    @field_validator("answer")
    @classmethod
    def normalize_answer(cls, value: str | None) -> str | None:
        """Strip whitespace from supplied answer."""
        if value is None:
            return None
        stripped = value.strip()
        return stripped

    @field_validator("model")
    @classmethod
    def normalize_model(cls, value: str | None) -> str | None:
        """Strip whitespace from model ID and treat blank strings as None."""
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def validate_mode_requirements(self) -> "DetectionScoreRequest":
        """Validate answer requirements based on the selected analysis mode."""
        if self.mode == "answer":
            if not self.answer:
                raise ValueError("answer is required and must be non-empty when mode is 'answer'.")
        elif self.mode == "prompt" and self.answer:
            raise ValueError("answer must not be provided when mode is 'prompt'.")
        return self


class ScorerResultItem(BaseModel):
    """Structured result for a single UQLM scorer or component."""

    model_config = ConfigDict(frozen=True)

    scorer_name: str = Field(..., description="Identifier of the executed UQLM scorer.")
    category: ScoringMethod = Field(..., description="Scorer family.")
    status: ScorerStatus = Field(..., description="Execution status of this scorer.")
    confidence_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "UQLM confidence score in [0.0, 1.0]. Higher values indicate lower estimated "
            "hallucination likelihood."
        ),
    )
    component_scores: dict[str, float | None] = Field(
        default_factory=dict,
        description="Individual sub-scorer or judge confidence scores returned by UQLM.",
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional structured metadata returned by the scorer.",
    )
    message: str | None = Field(
        default=None,
        description="Status explanation or limitation note when applicable.",
    )


class DetectionScoreResponse(BaseModel):
    """Response payload for UQLM hallucination detection."""

    model_config = ConfigDict(frozen=True)

    analysis_id: str = Field(..., description="Unique identifier for this analysis run.")
    mode: AnalysisMode = Field(..., description="Executed analysis mode ('prompt' or 'answer').")
    prompt: str = Field(..., description="Original prompt or question evaluated.")
    answer: str = Field(..., description="Generated answer ('prompt' mode) or submitted answer ('answer' mode).")
    selected_model: str = Field(..., description="Validated Gemini model ID associated with the request.")
    scoring_method: ScoringMethod = Field(..., description="Selected UQLM scoring method.")
    confidence_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "UQLM confidence score in [0.0, 1.0]. Higher confidence corresponds to lower "
            "estimated hallucination likelihood; null if the method is unsupported."
        ),
    )
    scorer_status: ScorerStatus = Field(
        ...,
        description="Overall scorer availability and execution status.",
    )
    scorer_results: list[ScorerResultItem] = Field(
        default_factory=list,
        description="Detailed per-scorer outputs and metadata.",
    )
    interpretation: str = Field(
        ...,
        description="Factual explanation of the UQLM confidence score semantics and method behavior.",
    )
    execution_time_ms: float = Field(
        ...,
        ge=0.0,
        description="Total detection execution time in milliseconds.",
    )
