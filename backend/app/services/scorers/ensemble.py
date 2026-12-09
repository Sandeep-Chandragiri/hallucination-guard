"""UQLM Ensemble scorer combining compatible black-box and LLM judge components."""

import asyncio
from typing import Any

from uqlm import UQEnsemble

from app.core.config import Settings
from app.schemas.detection import (
    DetectionScorerOptions,
    ScorerResultItem,
    WHITE_BOX_SCORER_NAMES,
)
from app.services.exceptions import LLMUnsupportedModelError, UQLMExecutionError
from app.services.model_registry import GeminiModelRegistry
from app.services.scorers.base import (
    build_gemini_chat_model,
    clean_score,
    map_scorer_exception,
    resolve_judge_models,
)

_DEFAULT_ENSEMBLE_BLACK_BOX_SCORERS: tuple[str, ...] = (
    "noncontradiction",
    "exact_match",
)


class EnsembleScorerService:
    """Runs UQLM UQEnsemble with compatible scorers and equal default weights."""

    async def score(
        self,
        *,
        prompt: str,
        answer: str,
        model_id: str,
        options: DetectionScorerOptions,
        settings: Settings,
        registry: GeminiModelRegistry,
    ) -> ScorerResultItem:
        """Combine compatible black-box scorers and Gemini LLM judges via UQEnsemble."""
        black_box_components = (
            list(options.black_box_scorers)
            if options.black_box_scorers is not None
            else list(_DEFAULT_ENSEMBLE_BLACK_BOX_SCORERS)
        )

        # Guard against unsupported white-box scorer names ever entering the ensemble.
        # Note: 'semantic_negentropy' exists in both BlackBoxUQ and WhiteBoxUQ; here
        # BlackBoxUQ's NLI-based semantic_negentropy is used only when black_box_scorers
        # validated it, while white-box-only names are always rejected.
        white_box_only = set(WHITE_BOX_SCORER_NAMES) - {"semantic_negentropy"}
        unsupported = [c for c in black_box_components if c in white_box_only]
        if unsupported:
            raise LLMUnsupportedModelError(
                f"White-box scorer(s) {unsupported} cannot be included in the ensemble because "
                "Gemini does not expose token log-probabilities."
            )

        judge_model_ids = await resolve_judge_models(
            requested_models=options.judge_models,
            fallback_model=model_id,
            settings=settings,
            registry=registry,
            minimum_judges=1,
        )

        scoring_templates: list[str] | None = None
        if options.scoring_templates is not None:
            if len(options.scoring_templates) != len(judge_model_ids):
                raise UQLMExecutionError(
                    message=(
                        f"scoring_templates length ({len(options.scoring_templates)}) must match "
                        f"judge count ({len(judge_model_ids)})."
                    ),
                    status_code=400,
                )
            scoring_templates = list(options.scoring_templates)

        num_responses = options.num_responses or settings.UQLM_DEFAULT_NUM_RESPONSES
        sampling_temp = options.sampling_temperature or settings.UQLM_SAMPLING_TEMPERATURE

        primary_chat_model = build_gemini_chat_model(
            settings,
            model_id=model_id,
            temperature=sampling_temp,
        )
        judge_llms = [
            build_gemini_chat_model(settings, model_id=judge_id, temperature=0.0)
            for judge_id in judge_model_ids
        ]

        components: list[Any] = [*black_box_components, *judge_llms]

        try:
            # weights=None instructs UQEnsemble to apply equal weights (1 / len(components))
            # across all provided compatible components without inventing custom weights.
            ensemble = UQEnsemble(
                llm=primary_chat_model,
                scorers=components,
                device=settings.UQLM_DEVICE,
                weights=None,
                use_best=False,
                sampling_temperature=sampling_temp,
                scoring_templates=scoring_templates,
            )

            sampled_responses = await asyncio.wait_for(
                ensemble.generate_candidate_responses(
                    prompts=[prompt],
                    num_responses=num_responses,
                    progress_bar=None,
                ),
                timeout=settings.UQLM_EXECUTION_TIMEOUT_SECONDS,
            )

            uq_result = await asyncio.wait_for(
                ensemble.score(
                    prompts=[prompt],
                    responses=[answer],
                    sampled_responses=sampled_responses,
                    show_progress_bars=False,
                ),
                timeout=settings.UQLM_EXECUTION_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            raise map_scorer_exception(exc, model_id=model_id) from exc

        ensemble_raw = uq_result.data.get("ensemble_scores", [])
        ensemble_score = clean_score(ensemble_raw[0]) if ensemble_raw else None
        if ensemble_score is None:
            raise UQLMExecutionError(
                "UQLM UQEnsemble failed to compute a valid ensemble confidence score."
            )

        component_scores: dict[str, float | None] = {}
        for comp_name in ensemble.component_names:
            raw_list = uq_result.data.get(comp_name, [])
            component_scores[comp_name] = clean_score(raw_list[0]) if raw_list else None

        details: dict[str, Any] = {
            "components": list(ensemble.component_names),
            "weights": [round(float(w), 6) for w in (ensemble.weights or [])],
            "weighting_strategy": "equal_weights",
            "judge_models": judge_model_ids,
            "excluded_methods": [
                {
                    "method": "white_box",
                    "reason": "Token log-probabilities are unavailable from the Gemini API / LangChain adapter.",
                }
            ],
            "num_responses": num_responses,
            "sampling_temperature": sampling_temp,
            "requires_additional_generations": True,
            "requires_judge_calls": True,
        }
        if options.include_sampled_responses:
            details["sampled_responses"] = sampled_responses[0] if sampled_responses else []

        return ScorerResultItem(
            scorer_name="ensemble",
            category="ensemble",
            status="completed",
            confidence_score=ensemble_score,
            component_scores=component_scores,
            details=details,
            message=(
                f"Combined {len(ensemble.component_names)} compatible UQLM components "
                "using equal weights (white-box scorers excluded)."
            ),
        )
