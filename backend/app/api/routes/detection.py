"""UQLM hallucination detection endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas.detection import DetectionScoreRequest, DetectionScoreResponse
from app.services.detection_service import DetectionService, get_detection_service
from app.services.exceptions import LLMServiceError

router = APIRouter(prefix="/detection", tags=["Hallucination Detection"])


@router.post(
    "/score",
    response_model=DetectionScoreResponse,
    status_code=status.HTTP_200_OK,
    summary="Score Answer for Hallucination Risk with UQLM",
    description=(
        "Evaluate an answer in 'prompt' mode (generate with Gemini then score) or "
        "'answer' mode (score a supplied answer directly) using UQLM scorers."
    ),
)
async def score_detection(
    payload: DetectionScoreRequest,
    detection_service: Annotated[DetectionService, Depends(get_detection_service)],
) -> DetectionScoreResponse:
    """Validate input, run UQLM detection workflow, and return structured scores."""
    try:
        return await detection_service.score(payload)
    except LLMServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from exc
