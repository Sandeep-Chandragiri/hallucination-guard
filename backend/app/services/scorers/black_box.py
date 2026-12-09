"""UQLM Black-Box consistency scorer implementation."""

import asyncio
from typing import Any

from uqlm import BlackBoxUQ

from app.core.config import Settings
from app.schemas.detection import DetectionScorerOptions, ScorerResultItem
from app.services.exceptions import UQLMExecutionError
from app.services.scorers.base import (
    build_gemini_chat_model,
    clean_score,
    map_scorer_exception,
)


class BlackBoxScorerService:
    """Evaluates response consistency across multiple sampled Gemini generations."""

    async def score(
        self,
        *,
        prompt: str,
        answer: str,
        model_id: str,
        options: DetectionScorerOptions,
        settings: Settings,
    ) -> ScorerResultItem:
        """Run UQLM BlackBoxUQ against a generated or submitted answer."""
        num_responses = options.num_responses or settings.UQLM_DEFAULT_NUM_RESPONSES
        sampling_temp = options.sampling_temperature or settings.UQLM_SAMPLING_TEMPERATURE
        selected_scorers = options.black_box_scorers

        chat_model = build_gemini_chat_model(
            settings,
            model_id=model_id,
            temperature=sampling_temp,
        )

        try:
            black_box = BlackBoxUQ(
                llm=chat_model,
                scorers=selected_scorers,
                device=settings.UQLM_DEVICE,
                use_best=False,
                sampling_temperature=sampling_temp,
            )

            sampled_responses = await asyncio.wait_for(
                black_box.generate_candidate_responses(
                    prompts=[prompt],
                    num_responses=num_responses,
                    progress_bar=None,
                ),
                timeout=settings.UQLM_EXECUTION_TIMEOUT_SECONDS,
            )

            uq_result = await asyncio.wait_for(
                asyncio.to_thread(
                    black_box.score,
                    responses=[answer],
                    sampled_responses=sampled_responses,
                    show_progress_bars=False,
                ),
                timeout=settings.UQLM_EXECUTION_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            raise map_scorer_exception(exc, model_id=model_id) from exc

        scorer_names = list(black_box.scorers)
        component_scores: dict[str, float | None] = {}
        valid_values: list[float] = []

        for name in scorer_names:
            raw_list = uq_result.data.get(name, [])
            score_val = clean_score(raw_list[0]) if raw_list else None
            component_scores[name] = score_val
            if score_val is not None:
                valid_values.append(score_val)

        if not valid_values:
            raise UQLMExecutionError(
                "UQLM BlackBoxUQ did not produce any valid numeric confidence scores."
            )

        aggregate_confidence = round(sum(valid_values) / len(valid_values), 6)

        details: dict[str, Any] = {
            "num_responses": num_responses,
            "sampling_temperature": sampling_temp,
            "scorers_used": scorer_names,
            "requires_additional_generations": True,
            "aggregation": "arithmetic_mean_of_component_scores",
        }
        if options.include_sampled_responses:
            details["sampled_responses"] = sampled_responses[0] if sampled_responses else []

        return ScorerResultItem(
            scorer_name="black_box",
            category="black_box",
            status="completed",
            confidence_score=aggregate_confidence,
            component_scores=component_scores,
            details=details,
            message=(
                f"Evaluated response consistency against {num_responses} sampled "
                f"generations from '{model_id}'."
            ),
        )
