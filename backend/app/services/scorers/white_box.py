"""UQLM White-Box scorer availability checker and future adapter."""

from app.core.config import Settings
from app.schemas.detection import ScorerResultItem
from app.services.scorers.base import UQLMGeminiChatModel


class WhiteBoxScorerService:
    """Checks token log-probability support for UQLM WhiteBoxUQ."""

    def check_capability(
        self,
        *,
        model_id: str,
        settings: Settings,
    ) -> tuple[bool, dict[str, object], str]:
        """Inspect whether the Gemini LangChain adapter exposes token logprobs."""
        has_logprobs_field = "logprobs" in UQLMGeminiChatModel.model_fields or hasattr(
            UQLMGeminiChatModel, "logprobs"
        )

        details: dict[str, object] = {
            "provider": "google_genai",
            "model_id": model_id,
            "required_capability": "token_logprobs",
            "has_langchain_logprobs_attr": has_logprobs_field,
            "gemini_developer_api_logprobs_supported": False,
            "environment": settings.ENVIRONMENT,
        }

        if not has_logprobs_field:
            reason = (
                "White-box uncertainty scoring requires token-level log-probabilities "
                "(a LangChain BaseChatModel exposing `logprobs=True` and upstream `logprobs_result`). "
                "Neither `ChatGoogleGenerativeAI` nor the Gemini Developer API exposes token "
                "log-probabilities for this model, so white-box scoring is unsupported."
            )
            return False, details, reason

        return True, details, "Token log-probabilities supported."

    async def score(
        self,
        *,
        prompt: str,
        answer: str,
        model_id: str,
        settings: Settings,
    ) -> ScorerResultItem:
        """Return an honest unsupported status when token logprobs are unavailable."""
        supported, details, reason = self.check_capability(
            model_id=model_id,
            settings=settings,
        )

        if not supported:
            return ScorerResultItem(
                scorer_name="white_box",
                category="white_box",
                status="unsupported",
                confidence_score=None,
                component_scores={},
                details=details,
                message=reason,
            )

        return ScorerResultItem(
            scorer_name="white_box",
            category="white_box",
            status="unavailable",
            confidence_score=None,
            component_scores={},
            details=details,
            message="White-box execution is not enabled for the current provider configuration.",
        )
