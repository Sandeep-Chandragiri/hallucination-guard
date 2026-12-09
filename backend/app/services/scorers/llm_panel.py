"""UQLM LLM Panel (LLM-as-a-Judge) scorer implementation."""

import asyncio
from typing import Any

from uqlm import LLMPanel

from app.core.config import Settings
from app.schemas.detection import DetectionScorerOptions, ScorerResultItem
from app.services.exceptions import UQLMExecutionError
from app.services.model_registry import GeminiModelRegistry
from app.services.scorers.base import (
    build_gemini_chat_model,
    clean_score,
    map_scorer_exception,
    resolve_judge_models,
)


class LLMPanelScorerService:
    """Evaluates an answer using a panel of Gemini-compatible LLM judges."""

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
        """Run UQLM LLMPanel over a prompt and response without regenerating the answer."""
        judge_model_ids = await resolve_judge_models(
            requested_models=options.judge_models,
            fallback_model=model_id,
            settings=settings,
            registry=registry,
            minimum_judges=2,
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

        judge_llms = [
            build_gemini_chat_model(settings, model_id=judge_id, temperature=0.0)
            for judge_id in judge_model_ids
        ]

        try:
            panel = LLMPanel(
                judges=judge_llms,
                llm=None,
                scoring_templates=scoring_templates,
                explanations=options.explanations,
            )

            uq_result = await asyncio.wait_for(
                panel.score(
                    prompts=[prompt],
                    responses=[answer],
                    show_progress_bars=False,
                ),
                timeout=settings.UQLM_EXECUTION_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            raise map_scorer_exception(exc, model_id=judge_model_ids[0]) from exc

        component_scores: dict[str, float | None] = {}
        judge_details: list[dict[str, Any]] = []

        for idx, judge_id in enumerate(judge_model_ids, start=1):
            key = f"judge_{idx}"
            raw_scores = uq_result.data.get(key, [])
            score_val = clean_score(raw_scores[0]) if raw_scores else None
            component_scores[key] = score_val

            entry: dict[str, Any] = {
                "judge_key": key,
                "model_id": judge_id,
                "score": score_val,
                "scoring_template": (
                    scoring_templates[idx - 1]
                    if scoring_templates
                    else "true_false_uncertain"
                ),
            }
            if options.explanations:
                expl_list = uq_result.data.get(f"{key}_explanation", [])
                entry["explanation"] = expl_list[0] if expl_list else None
            judge_details.append(entry)

        avg_list = uq_result.data.get("avg", [])
        avg_score = clean_score(avg_list[0]) if avg_list else None
        if avg_score is None:
            raise UQLMExecutionError(
                "LLM Panel judges could not produce parseable confidence scores."
            )

        min_score = clean_score(uq_result.data.get("min", [None])[0])
        max_score = clean_score(uq_result.data.get("max", [None])[0])
        median_score = clean_score(uq_result.data.get("median", [None])[0])

        return ScorerResultItem(
            scorer_name="llm_panel",
            category="llm_panel",
            status="completed",
            confidence_score=avg_score,
            component_scores=component_scores,
            details={
                "num_judges": len(judge_model_ids),
                "judge_models": judge_model_ids,
                "judges": judge_details,
                "aggregates": {
                    "avg": avg_score,
                    "min": min_score,
                    "max": max_score,
                    "median": median_score,
                },
                "requires_additional_generations": False,
                "requires_judge_calls": True,
            },
            message=f"Evaluated response across {len(judge_model_ids)} Gemini judge evaluations.",
        )
