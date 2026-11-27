"""Builds the configured LLM client and estimates call cost."""

from __future__ import annotations

from app.config.settings import Settings
from app.llm.base import LLMClient, TokenUsage
from app.llm.errors import LLMAuthError


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "fake":
        from app.llm.fake import FakeLLM

        return FakeLLM(default="FakeLLM is configured; set LLM_PROVIDER=gemini for real answers.")
    if settings.llm_provider == "gemini":
        if settings.llm_api_key is None:
            raise LLMAuthError("LLM_API_KEY is not set", user_message="No AI service key is configured. "
                               "Set LLM_API_KEY in your environment.")
        from app.llm.gemini import GeminiClient

        return GeminiClient(api_key=settings.llm_api_key.get_secret_value(), model=settings.llm_model,
                            base_url=settings.llm_base_url, timeout_s=settings.llm_timeout_s)
    raise ValueError(f"unsupported LLM provider: {settings.llm_provider}")


def estimate_cost_usd(usage: TokenUsage | None, settings: Settings) -> float | None:
    """Cost from configured per-million-token prices. None when prices or token counts are unknown."""
    if usage is None or usage.prompt_tokens is None or usage.completion_tokens is None:
        return None
    if settings.llm_input_price_per_mtok == 0 and settings.llm_output_price_per_mtok == 0:
        return None
    return round(usage.prompt_tokens * settings.llm_input_price_per_mtok / 1e6
                 + usage.completion_tokens * settings.llm_output_price_per_mtok / 1e6, 6)