"""Hallucination detection orchestration service powered by UQLM and Gemini."""

import time
import uuid
from typing import Annotated

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.schemas.detection import (
    DetectionScoreRequest,
    DetectionScoreResponse,
    ScorerResultItem,
    ScoringMethod,
)
from app.services.gemini_client import normalize_model_id
from app.services.llm_service import GeminiService, get_llm_service
from app.services.model_registry import GeminiModelRegistry, get_model_registry
from app.services.scorers import (
    BlackBoxScorerService,
    EnsembleScorerService,
    LLMPanelScorerService,
    WhiteBoxScorerService,
)


def _build_interpretation(
    *,
    method: ScoringMethod,
    mode: str,
    scorer_result: ScorerResultItem,
) -> str:
    """Create a factual interpretation aligned with UQLM confidence semantics."""
    if scorer_result.status == "unsupported":
        return (
            scorer_result.message
            or "The selected scoring method is unsupported for the current Gemini configuration."
        )

    score = scorer_result.confidence_score
    score_str = f"{score:.4f}" if score is not None else "unavailable"
    mode_note = (
        "Evaluated the freshly generated Gemini response"
        if mode == "prompt"
        else "Evaluated the user-supplied answer without generating a replacement response"
    )

    if method == "black_box":
        num_samples = scorer_result.details.get("num_responses", "multiple")
        return (
            f"{mode_note} using UQLM BlackBoxUQ consistency scoring across {num_samples} "
            f"sampled generations (confidence score: {score_str} on a 0.0–1.0 scale). "
            "Higher UQLM confidence reflects stronger agreement across sampled responses "
            "and lower estimated hallucination likelihood."
        )

    if method == "llm_panel":
        num_judges = scorer_result.details.get("num_judges", "multiple")
        return (
            f"{mode_note} using UQLM LLMPanel across {num_judges} Gemini judge evaluations "
            f"(mean confidence score: {score_str} on a 0.0–1.0 scale). "
            "Higher UQLM confidence indicates greater judge agreement that the answer is "
            "correct and lower estimated hallucination likelihood."
        )

    if method == "ensemble":
        components = scorer_result.details.get("components", [])
        return (
            f"{mode_note} using UQLM UQEnsemble with equal weights across {len(components)} "
            f"compatible components (ensemble confidence score: {score_str} on a 0.0–1.0 scale; "
            "white-box scorers excluded). Higher UQLM confidence indicates lower estimated "
            "hallucination likelihood."
        )

    return (
        f"Completed UQLM evaluation with confidence score {score_str}. "
        "Higher UQLM confidence indicates lower estimated hallucination likelihood."
    )


class DetectionService:
    """Coordinates Prompt Mode / Answer Mode workflows across UQLM scorers."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: GeminiModelRegistry,
        llm_service: GeminiService,
        black_box_scorer: BlackBoxScorerService | None = None,
        llm_panel_scorer: LLMPanelScorerService | None = None,
        white_box_scorer: WhiteBoxScorerService | None = None,
        ensemble_scorer: EnsembleScorerService | None = None,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._llm_service = llm_service
        self._black_box = black_box_scorer or BlackBoxScorerService()
        self._llm_panel = llm_panel_scorer or LLMPanelScorerService()
        self._white_box = white_box_scorer or WhiteBoxScorerService()
        self._ensemble = ensemble_scorer or EnsembleScorerService()

    async def score(self, payload: DetectionScoreRequest) -> DetectionScoreResponse:
        """Execute Prompt Mode or Answer Mode hallucination detection."""
        started = time.perf_counter()
        requested_model = normalize_model_id(payload.model or self._settings.GEMINI_MODEL)

        if payload.mode == "prompt":
            answer_text, selected_model = await self._llm_service.generate_text(
                prompt=payload.prompt,
                model=requested_model,
                temperature=payload.temperature,
            )
        else:
            assert payload.answer is not None
            answer_text = payload.answer
            if payload.scoring_method == "white_box":
                selected_model = requested_model
            else:
                validated = await self._registry.validate_text_model(
                    requested_model,
                    self._settings,
                )
                selected_model = validated.model_id

        scorer_result = await self._run_scorer(
            method=payload.scoring_method,
            prompt=payload.prompt,
            answer=answer_text,
            model_id=selected_model,
            payload=payload,
        )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        interpretation = _build_interpretation(
            method=payload.scoring_method,
            mode=payload.mode,
            scorer_result=scorer_result,
        )

        return DetectionScoreResponse(
            analysis_id=str(uuid.uuid4()),
            mode=payload.mode,
            prompt=payload.prompt,
            answer=answer_text,
            selected_model=selected_model,
            scoring_method=payload.scoring_method,
            confidence_score=scorer_result.confidence_score,
            scorer_status=scorer_result.status,
            scorer_results=[scorer_result],
            interpretation=interpretation,
            execution_time_ms=elapsed_ms,
        )

    async def _run_scorer(
        self,
        *,
        method: ScoringMethod,
        prompt: str,
        answer: str,
        model_id: str,
        payload: DetectionScoreRequest,
    ) -> ScorerResultItem:
        """Dispatch scoring to the requested UQLM scorer implementation."""
        if method == "black_box":
            return await self._black_box.score(
                prompt=prompt,
                answer=answer,
                model_id=model_id,
                options=payload.options,
                settings=self._settings,
            )
        if method == "llm_panel":
            return await self._llm_panel.score(
                prompt=prompt,
                answer=answer,
                model_id=model_id,
                options=payload.options,
                settings=self._settings,
                registry=self._registry,
            )
        if method == "white_box":
            return await self._white_box.score(
                prompt=prompt,
                answer=answer,
                model_id=model_id,
                settings=self._settings,
            )
        return await self._ensemble.score(
            prompt=prompt,
            answer=answer,
            model_id=model_id,
            options=payload.options,
            settings=self._settings,
            registry=self._registry,
        )


def get_detection_service(
    settings: Annotated[Settings, Depends(get_settings)],
    registry: Annotated[GeminiModelRegistry, Depends(get_model_registry)],
    llm_service: Annotated[GeminiService, Depends(get_llm_service)],
) -> DetectionService:
    """FastAPI dependency returning a configured DetectionService instance."""
    return DetectionService(
        settings=settings,
        registry=registry,
        llm_service=llm_service,
    )
