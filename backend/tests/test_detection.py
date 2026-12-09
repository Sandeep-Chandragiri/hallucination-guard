"""Automated tests for Phase 1, Phase 2, and Phase 3 (UQLM detection) using mocks."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import SecretStr
from uqlm.utils.results import UQResult

from app.core.config import Settings, get_settings
from app.main import app
from app.schemas.detection import DetectionScoreResponse
from app.schemas.llm import ModelInfo
from app.services.exceptions import LLMProviderError, LLMTimeoutError
from app.services.llm_service import GeminiService, get_llm_service
from app.services.model_registry import GeminiModelRegistry, get_model_registry
from app.services.scorers.base import UQLMGeminiChatModel

TEST_SECRET_KEY = "test-only-dummy-gemini-key-do-not-leak"


def make_test_settings(*, api_key: str | None = TEST_SECRET_KEY) -> Settings:
    """Create isolated Settings for tests without reading external secrets."""
    return Settings(
        GEMINI_API_KEY=SecretStr(api_key) if api_key is not None else None,
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_TIMEOUT_SECONDS=15.0,
        UQLM_EXECUTION_TIMEOUT_SECONDS=30.0,
        UQLM_JUDGE_MODELS=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
    )


def make_populated_registry(settings: Settings) -> GeminiModelRegistry:
    """Create a GeminiModelRegistry pre-populated with realistic discovered models."""
    registry = GeminiModelRegistry()
    discovered = {
        "gemini-3.5-flash-lite": ModelInfo(
            model_id="gemini-3.5-flash-lite",
            display_name="Gemini 3.5 Flash Lite",
            description="Gemini 3.5 Flash Lite",
            input_token_limit=1048576,
            output_token_limit=65536,
            supported_actions=["generateContent", "countTokens"],
            text_generation_compatible=True,
        ),
        "gemini-3.1-flash-lite": ModelInfo(
            model_id="gemini-3.1-flash-lite",
            display_name="Gemini 3.1 Flash Lite",
            description="Gemini 3.1 Flash Lite",
            input_token_limit=1048576,
            output_token_limit=65536,
            supported_actions=["generateContent", "countTokens"],
            text_generation_compatible=True,
        ),
        "gemini-2.5-flash-image": ModelInfo(
            model_id="gemini-2.5-flash-image",
            display_name="Nano Banana",
            description="Gemini 2.5 Flash Preview Image",
            input_token_limit=32768,
            output_token_limit=32768,
            supported_actions=["generateContent"],
            text_generation_compatible=False,
        ),
        "gemini-embedding-001": ModelInfo(
            model_id="gemini-embedding-001",
            display_name="Gemini Embedding 001",
            description="Text embeddings",
            input_token_limit=2048,
            output_token_limit=1,
            supported_actions=["embedContent"],
            text_generation_compatible=False,
        ),
    }

    async def fake_refresh(_settings: Settings, *, force: bool = False):  # noqa: ARG001
        return discovered

    registry.refresh = fake_refresh  # type: ignore[method-assign]
    return registry


class TestDetectionEngine(unittest.TestCase):
    """Test suite covering Phase 1, Phase 2, and Phase 3 detection endpoints."""

    def setUp(self) -> None:
        self.settings = make_test_settings()
        self.registry = make_populated_registry(self.settings)
        self.llm_service = GeminiService(settings=self.settings, registry=self.registry)

        app.dependency_overrides[get_settings] = lambda: self.settings
        app.dependency_overrides[get_model_registry] = lambda: self.registry
        app.dependency_overrides[get_llm_service] = lambda: self.llm_service
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.client.close()
        app.dependency_overrides.clear()

    def test_existing_phase1_and_phase2_endpoints_preserved(self) -> None:
        """Phase 1 health/root and Phase 2 model listing remain functional."""
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertEqual(r_root.json()["name"], "Hallucination Guard")

        r_health = self.client.get("/api/v1/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "healthy")

        r_models = self.client.get("/api/v1/llm/models")
        self.assertEqual(r_models.status_code, 200)
        model_ids = [m["model_id"] for m in r_models.json()["models"]]
        self.assertCountEqual(
            model_ids,
            ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        )

    def test_langchain_adapter_normalizes_multimodal_content_blocks(self) -> None:
        """UQLMGeminiChatModel converts list content blocks into plain string text."""
        msg = AIMessage(
            content=[
                {
                    "type": "text",
                    "text": "Paris is the capital of France.",
                    "extras": {"signature": "opaque"},
                }
            ]
        )
        chat_result = ChatResult(generations=[ChatGeneration(message=msg)])
        normalized = UQLMGeminiChatModel._normalize_result(chat_result)
        self.assertIsInstance(normalized.generations[0].message.content, str)
        self.assertEqual(
            normalized.generations[0].message.content,
            "Paris is the capital of France.",
        )

    def test_black_box_prompt_mode_generates_then_scores(self) -> None:
        """Prompt Mode generates answer via GeminiService then runs BlackBoxUQ."""
        fake_bb = MagicMock()
        fake_bb.scorers = ["cosine_sim", "exact_match"]
        fake_bb.generate_candidate_responses = AsyncMock(
            return_value=[["Canberra is the capital.", "Canberra."]]
        )
        fake_bb.score.return_value = UQResult(
            {
                "data": {
                    "responses": ["The capital of Australia is Canberra."],
                    "sampled_responses": [["Canberra is the capital.", "Canberra."]],
                    "cosine_sim": [0.91],
                    "exact_match": [0.5],
                },
                "metadata": {"num_responses": 2},
            }
        )

        with (
            patch.object(
                self.llm_service,
                "generate_text",
                new=AsyncMock(
                    return_value=(
                        "The capital of Australia is Canberra.",
                        "gemini-3.5-flash-lite",
                    )
                ),
            ) as mock_gen,
            patch(
                "app.services.scorers.black_box.BlackBoxUQ",
                return_value=fake_bb,
            ) as mock_bb_cls,
        ):
            resp = self.client.post(
                "/api/v1/detection/score",
                json={
                    "mode": "prompt",
                    "prompt": "What is the capital of Australia?",
                    "scoring_method": "black_box",
                    "options": {
                        "num_responses": 2,
                        "black_box_scorers": ["cosine_sim", "exact_match"],
                        "include_sampled_responses": True,
                    },
                },
            )

        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        parsed = DetectionScoreResponse.model_validate(body)

        mock_gen.assert_awaited_once()
        mock_bb_cls.assert_called_once()
        self.assertFalse(mock_bb_cls.call_args.kwargs["use_best"])
        fake_bb.generate_candidate_responses.assert_awaited_once()
        fake_bb.score.assert_called_once()

        self.assertEqual(parsed.mode, "prompt")
        self.assertEqual(parsed.answer, "The capital of Australia is Canberra.")
        self.assertEqual(parsed.selected_model, "gemini-3.5-flash-lite")
        self.assertEqual(parsed.scoring_method, "black_box")
        self.assertEqual(parsed.scorer_status, "completed")
        self.assertAlmostEqual(parsed.confidence_score or 0.0, 0.705, places=4)
        self.assertEqual(
            parsed.scorer_results[0].component_scores,
            {"cosine_sim": 0.91, "exact_match": 0.5},
        )
        self.assertEqual(
            parsed.scorer_results[0].details["sampled_responses"],
            ["Canberra is the capital.", "Canberra."],
        )
        self.assertNotIn("probability", parsed.interpretation.lower())

    def test_llm_panel_answer_mode_does_not_regenerate_answer(self) -> None:
        """Answer Mode evaluates supplied answer with LLMPanel without calling generate_text."""
        fake_panel = MagicMock()
        fake_panel.score = AsyncMock(
            return_value=UQResult(
                {
                    "data": {
                        "prompts": ["What is 2+2?"],
                        "responses": ["2+2 equals 4."],
                        "judge_1": [1.0],
                        "judge_2": [0.5],
                        "judge_1_explanation": ["Mathematically accurate."],
                        "judge_2_explanation": ["Correct value."],
                        "avg": [0.75],
                        "min": [0.5],
                        "max": [1.0],
                        "median": [0.75],
                    },
                    "metadata": {"num_judges": 2},
                }
            )
        )

        with (
            patch.object(
                self.llm_service,
                "generate_text",
                new=AsyncMock(),
            ) as mock_gen,
            patch(
                "app.services.scorers.llm_panel.LLMPanel",
                return_value=fake_panel,
            ) as mock_panel_cls,
        ):
            resp = self.client.post(
                "/api/v1/detection/score",
                json={
                    "mode": "answer",
                    "prompt": "What is 2+2?",
                    "answer": "2+2 equals 4.",
                    "scoring_method": "llm_panel",
                    "options": {"explanations": True},
                },
            )

        self.assertEqual(resp.status_code, 200, resp.text)
        parsed = DetectionScoreResponse.model_validate(resp.json())

        mock_gen.assert_not_called()
        mock_panel_cls.assert_called_once()
        fake_panel.score.assert_awaited_once()

        self.assertEqual(parsed.mode, "answer")
        self.assertEqual(parsed.answer, "2+2 equals 4.")
        self.assertEqual(parsed.scorer_status, "completed")
        self.assertEqual(parsed.confidence_score, 0.75)
        self.assertEqual(
            parsed.scorer_results[0].component_scores,
            {"judge_1": 1.0, "judge_2": 0.5},
        )
        self.assertEqual(
            parsed.scorer_results[0].details["judge_models"],
            ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        )

    def test_white_box_returns_clear_unsupported_status(self) -> None:
        """White-box scoring reports unsupported cleanly when logprobs are unavailable."""
        resp = self.client.post(
            "/api/v1/detection/score",
            json={
                "mode": "answer",
                "prompt": "What is DNA?",
                "answer": "DNA is deoxyribonucleic acid.",
                "scoring_method": "white_box",
            },
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        parsed = DetectionScoreResponse.model_validate(resp.json())

        self.assertEqual(parsed.scoring_method, "white_box")
        self.assertEqual(parsed.scorer_status, "unsupported")
        self.assertIsNone(parsed.confidence_score)
        self.assertEqual(parsed.scorer_results[0].status, "unsupported")
        self.assertIn("log-probabilities", parsed.interpretation.lower())
        self.assertFalse(
            parsed.scorer_results[0].details["has_langchain_logprobs_attr"]
        )

    def test_ensemble_uses_supported_scorers_with_equal_weights(self) -> None:
        """Ensemble runs UQEnsemble with compatible scorers and equal weights."""
        fake_ensemble = MagicMock()
        fake_ensemble.component_names = ["cosine_sim", "exact_match", "judge_1"]
        fake_ensemble.weights = [1 / 3, 1 / 3, 1 / 3]
        fake_ensemble.generate_candidate_responses = AsyncMock(
            return_value=[["Water boils at 100C.", "100 degrees Celsius."]]
        )
        fake_ensemble.score = AsyncMock(
            return_value=UQResult(
                {
                    "data": {
                        "prompts": ["At what temperature does water boil at sea level?"],
                        "responses": ["Water boils at 100 degrees Celsius at sea level."],
                        "ensemble_scores": [0.81],
                        "cosine_sim": [0.93],
                        "exact_match": [0.5],
                        "judge_1": [1.0],
                    },
                    "metadata": {"weights": [1 / 3, 1 / 3, 1 / 3]},
                }
            )
        )

        with patch(
            "app.services.scorers.ensemble.UQEnsemble",
            return_value=fake_ensemble,
        ) as mock_ens_cls:
            resp = self.client.post(
                "/api/v1/detection/score",
                json={
                    "mode": "answer",
                    "prompt": "At what temperature does water boil at sea level?",
                    "answer": "Water boils at 100 degrees Celsius at sea level.",
                    "scoring_method": "ensemble",
                    "options": {
                        "num_responses": 2,
                        "black_box_scorers": ["cosine_sim", "exact_match"],
                        "judge_models": ["gemini-3.5-flash-lite"],
                    },
                },
            )

        self.assertEqual(resp.status_code, 200, resp.text)
        parsed = DetectionScoreResponse.model_validate(resp.json())

        mock_ens_cls.assert_called_once()
        self.assertIsNone(mock_ens_cls.call_args.kwargs["weights"])
        self.assertFalse(mock_ens_cls.call_args.kwargs["use_best"])

        self.assertEqual(parsed.scorer_status, "completed")
        self.assertEqual(parsed.confidence_score, 0.81)
        self.assertEqual(
            parsed.scorer_results[0].component_scores,
            {"cosine_sim": 0.93, "exact_match": 0.5, "judge_1": 1.0},
        )
        self.assertEqual(
            parsed.scorer_results[0].details["weighting_strategy"],
            "equal_weights",
        )
        self.assertEqual(
            parsed.scorer_results[0].details["excluded_methods"][0]["method"],
            "white_box",
        )

    def test_invalid_and_empty_inputs_rejected(self) -> None:
        """Validation rejects empty prompts, missing answers, bad methods, and bad models."""
        # Blank prompt
        r1 = self.client.post(
            "/api/v1/detection/score",
            json={"mode": "prompt", "prompt": "   ", "scoring_method": "black_box"},
        )
        self.assertEqual(r1.status_code, 422)

        # Answer mode without answer
        r2 = self.client.post(
            "/api/v1/detection/score",
            json={"mode": "answer", "prompt": "What is AI?", "answer": "   "},
        )
        self.assertEqual(r2.status_code, 422)

        # Prompt mode with answer provided
        r3 = self.client.post(
            "/api/v1/detection/score",
            json={
                "mode": "prompt",
                "prompt": "What is AI?",
                "answer": "Not allowed here",
            },
        )
        self.assertEqual(r3.status_code, 422)

        # Unsupported scoring_method
        r4 = self.client.post(
            "/api/v1/detection/score",
            json={
                "mode": "answer",
                "prompt": "What is AI?",
                "answer": "AI",
                "scoring_method": "invalid_method",
            },
        )
        self.assertEqual(r4.status_code, 422)

        # Invalid black_box_scorers option
        r5 = self.client.post(
            "/api/v1/detection/score",
            json={
                "mode": "answer",
                "prompt": "What is AI?",
                "answer": "AI",
                "scoring_method": "black_box",
                "options": {"black_box_scorers": ["fabricated_scorer"]},
            },
        )
        self.assertEqual(r5.status_code, 422)

        # Unsupported image-only model rejected with HTTP 400
        r6 = self.client.post(
            "/api/v1/detection/score",
            json={
                "mode": "answer",
                "prompt": "What is AI?",
                "answer": "AI",
                "model": "gemini-2.5-flash-image",
                "scoring_method": "black_box",
            },
        )
        self.assertEqual(r6.status_code, 400)

    def test_gemini_api_failure_handling_and_secret_safety(self) -> None:
        """Gemini provider errors and timeouts return clean HTTP errors with no key leakage."""
        with patch.object(
            self.llm_service,
            "generate_text",
            new=AsyncMock(side_effect=LLMTimeoutError("Gemini API request timed out.")),
        ):
            r_timeout = self.client.post(
                "/api/v1/detection/score",
                json={
                    "mode": "prompt",
                    "prompt": "Explain quantum computing.",
                    "scoring_method": "black_box",
                },
            )
        self.assertEqual(r_timeout.status_code, 504)
        self.assertNotIn(TEST_SECRET_KEY, r_timeout.text)

        with patch.object(
            self.llm_service,
            "generate_text",
            new=AsyncMock(
                side_effect=LLMProviderError(
                    message="Gemini API service is temporarily unavailable.",
                    status_code=503,
                )
            ),
        ):
            r_provider = self.client.post(
                "/api/v1/detection/score",
                json={
                    "mode": "prompt",
                    "prompt": "Explain quantum computing.",
                    "scoring_method": "black_box",
                },
            )
        self.assertEqual(r_provider.status_code, 503)
        self.assertNotIn(TEST_SECRET_KEY, r_provider.text)

    def test_missing_api_key_returns_503(self) -> None:
        """Missing GEMINI_API_KEY fails cleanly with HTTP 503."""
        no_key_settings = make_test_settings(api_key=None)
        no_key_registry = make_populated_registry(no_key_settings)
        no_key_llm = GeminiService(settings=no_key_settings, registry=no_key_registry)

        app.dependency_overrides[get_settings] = lambda: no_key_settings
        app.dependency_overrides[get_model_registry] = lambda: no_key_registry
        app.dependency_overrides[get_llm_service] = lambda: no_key_llm

        resp = self.client.post(
            "/api/v1/detection/score",
            json={
                "mode": "answer",
                "prompt": "What is AI?",
                "answer": "Artificial intelligence.",
                "scoring_method": "black_box",
            },
        )
        self.assertEqual(resp.status_code, 503)

    def test_uqlm_execution_failure_handling(self) -> None:
        """Unexpected UQLM runtime errors map to clean 502 without leaking stack traces."""
        fake_bb = MagicMock()
        fake_bb.generate_candidate_responses = AsyncMock(
            side_effect=RuntimeError("Unexpected UQLM internal failure")
        )

        with patch(
            "app.services.scorers.black_box.BlackBoxUQ",
            return_value=fake_bb,
        ):
            resp = self.client.post(
                "/api/v1/detection/score",
                json={
                    "mode": "answer",
                    "prompt": "What is AI?",
                    "answer": "Artificial intelligence.",
                    "scoring_method": "black_box",
                },
            )

        self.assertEqual(resp.status_code, 502)
        detail = resp.json()["detail"]
        self.assertEqual(detail, "UQLM hallucination scoring failed during execution.")
        self.assertNotIn("Traceback", resp.text)
        self.assertNotIn(TEST_SECRET_KEY, resp.text)

        # Also test upstream Google APIError inside UQLM candidate generation
        fake_bb_api_err = MagicMock()
        fake_bb_api_err.generate_candidate_responses = AsyncMock(
            side_effect=genai_errors.APIError(
                429,
                {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
            )
        )
        with patch(
            "app.services.scorers.black_box.BlackBoxUQ",
            return_value=fake_bb_api_err,
        ):
            r_quota = self.client.post(
                "/api/v1/detection/score",
                json={
                    "mode": "answer",
                    "prompt": "What is AI?",
                    "answer": "Artificial intelligence.",
                    "scoring_method": "black_box",
                },
            )
        self.assertEqual(r_quota.status_code, 429)
        self.assertNotIn(TEST_SECRET_KEY, r_quota.text)


if __name__ == "__main__":
    unittest.main()
