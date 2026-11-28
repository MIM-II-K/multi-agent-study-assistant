"""Normalised LLM errors. `retryable` tells the orchestrator's retry policy what to do."""

from __future__ import annotations

from app.core.errors import AppError


class LLMError(AppError):
    code = "llm_error"
    retryable = False
    default_user_message = "The AI service could not complete this request."


class LLMTimeout(LLMError):
    code = "llm_timeout"
    retryable = True
    default_user_message = "The AI service took too long to respond."


class LLMRateLimited(LLMError):
    code = "llm_rate_limited"
    retryable = True
    default_user_message = "The AI service is busy. Please try again in a moment."

    def __init__(self, message: str = "", *, retry_after_s: float | None = None, **kwargs: object) -> None:
        super().__init__(message, **kwargs)  # type: ignore[arg-type]
        self.retry_after_s = retry_after_s


class LLMQuotaExhausted(LLMError):
    """A usage limit that won't clear within a retry window (for example the free tier's requests per day).

    Not retryable: retrying only adds delay, and each attempt counts against the limit again.
    """

    code = "llm_quota_exhausted"
    default_user_message = ("The AI service's request limit has been reached. "
                            "Try again later, or raise the limit in Google AI Studio.")

    def __init__(self, message: str = "", *, retry_after_s: float | None = None, **kwargs: object) -> None:
        super().__init__(message, **kwargs)  # type: ignore[arg-type]
        self.retry_after_s = retry_after_s


class LLMUnavailable(LLMError):
    code = "llm_unavailable"
    retryable = True
    default_user_message = "The AI service is temporarily unavailable."


class LLMAuthError(LLMError):
    code = "llm_auth"
    default_user_message = "The AI service rejected the configured credentials."


class LLMBadRequest(LLMError):
    code = "llm_bad_request"


class LLMBlocked(LLMError):
    """The provider refused to answer (safety filters, recitation, prohibited content)."""

    code = "llm_blocked"
    default_user_message = "The AI service declined to answer this request."


class LLMInvalidOutput(LLMError):
    """The response could not be parsed into the requested schema, even after a repair attempt."""

    code = "llm_invalid_output"
    default_user_message = "The AI service returned an unusable answer."