"""Structured-output parsing, repair round-trip, FakeLLM behaviour and cost estimation."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

from app.config.settings import Settings
from app.llm.base import ChatMessage, LLMClient, LLMRequest, TokenUsage
from app.llm.errors import LLMInvalidOutput, LLMTimeout
from app.llm.factory import build_llm_client, estimate_cost_usd
from app.llm.fake import FakeLLM
from app.llm.structured import complete_structured, extract_json


class Answer(BaseModel):
    answer: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)


def _req() -> LLMRequest:
    return LLMRequest(messages=[ChatMessage(role="user", content="q")], purpose="test")


def test_valid_first_time() -> None:
    llm = FakeLLM(['{"answer": "BFS", "confidence": 0.9}'])
    parsed, responses = complete_structured(llm, _req(), Answer)
    assert parsed == Answer(answer="BFS", confidence=0.9)
    assert len(responses) == 1 and responses[0].parsed == parsed
    assert llm.requests[0].response_schema is Answer


def test_repair_round_trip_includes_errors() -> None:
    llm = FakeLLM(['{"answer": "", "confidence": 3}', '```json\n{"answer": "BFS", "confidence": 0.5}\n```'])
    parsed, responses = complete_structured(llm, _req(), Answer)
    assert parsed.answer == "BFS" and len(responses) == 2
    repair_msgs = llm.requests[1].messages
    assert [m.role for m in repair_msgs] == ["user", "assistant", "user"]
    assert "answer" in repair_msgs[-1].content and "confidence" in repair_msgs[-1].content


def test_gives_up_after_repairs() -> None:
    llm = FakeLLM(["not json", "still not json"])
    with pytest.raises(LLMInvalidOutput):
        complete_structured(llm, _req(), Answer)
    assert llm.remaining == 0


def test_provider_errors_propagate_without_repair() -> None:
    llm = FakeLLM([LLMTimeout("slow")])
    with pytest.raises(LLMTimeout):
        complete_structured(llm, _req(), Answer)


def test_extract_json_strips_fences() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json('  {"a": 1} ') == '{"a": 1}'


def test_fake_llm_records_and_supports_callables() -> None:
    llm = FakeLLM([lambda r: f"echo {r.messages[-1].content}", Answer(answer="x", confidence=1)])
    assert isinstance(llm, LLMClient)
    assert llm.complete(_req()).text == "echo q"
    assert '"answer":"x"' in llm.complete(_req()).text
    with pytest.raises(AssertionError, match="no scripted reply"):
        llm.complete(_req())


def test_factory_and_cost(settings: Settings) -> None:
    assert isinstance(build_llm_client(settings), FakeLLM)
    usage = TokenUsage(prompt_tokens=1_000_000, completion_tokens=500_000)
    assert estimate_cost_usd(usage, settings) is None  # prices not configured -> unknown, not zero
    priced = settings.model_copy(update={"llm_input_price_per_mtok": 0.3, "llm_output_price_per_mtok": 2.5})
    assert estimate_cost_usd(usage, priced) == pytest.approx(1.55)
    assert estimate_cost_usd(TokenUsage(prompt_tokens=None, completion_tokens=1), priced) is None