"""Domain exceptions for the LLM service and Gemini model registry."""

from fastapi import status


class LLMServiceError(Exception):
    """Base exception raised by the LLM service layer."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_502_BAD_GATEWAY,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class LLMConfigurationError(LLMServiceError):
    """Raised when required Gemini configuration is missing or invalid."""

    def __init__(self, message: str = "Gemini API key is not configured.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class LLMTimeoutError(LLMServiceError):
    """Raised when a Gemini API request exceeds the configured timeout."""

    def __init__(self, message: str = "Gemini API request timed out.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        )


class LLMEmptyResponseError(LLMServiceError):
    """Raised when Gemini returns an empty or unreadable text response."""

    def __init__(
        self,
        message: str = "Gemini returned an empty response.",
    ) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_502_BAD_GATEWAY,
        )


class LLMUnsupportedModelError(LLMServiceError):
    """Raised when a requested model is missing or incompatible with text generation."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class LLMProviderError(LLMServiceError):
    """Raised when the upstream Gemini API returns an error or network failure."""


class UQLMExecutionError(LLMServiceError):
    """Raised when UQLM scoring fails during execution."""

    def __init__(
        self,
        message: str = "UQLM hallucination scoring failed during execution.",
        status_code: int = status.HTTP_502_BAD_GATEWAY,
    ) -> None:
        super().__init__(message=message, status_code=status_code)
