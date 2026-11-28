"""Gemini 429s: short rate limits are retried; used-up quotas are not, and the student is told how long to wait."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from app.container import AppContainer
from app.llm.base import ChatMessage, LLMRequest
from app.llm.errors import LLMQuotaExhausted, LLMRateLimited
from app.llm.fake import FakeLLM
from app.llm.gemini import GeminiClient, wait_phrase
from app.models.course import Course
from app.schemas.workflow import WorkflowRequest

API_KEY = "AIza" + "k" * 35


def quota_body(*, quota_id: str, delay: str | None,
               message: str = "You exceeded your current quota.") -> dict[str, Any]:
    details: list[dict[str, Any]] = [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                         "quotaId": quota_id}]},
        {"@type": "type.googleapis.com/google.rpc.Help", "links": [{"url": "https://ai.google.dev"}]},
    ]
    if delay is not None:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay})
    return {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": message, "details": details}}


def error_for(response: httpx.Response) -> Exception:
    client = GeminiClient(api_key=API_KEY, model="gemini-test",
                          http_client=httpx.Client(transport=httpx.MockTransport(lambda r: response)))
    with pytest.raises(Exception) as info:
        client.complete(LLMRequest(messages=[ChatMessage(role="user", content="hi")]))
    return info.value


def test_daily_quota_is_not_retryable_and_says_when_it_resets() -> None:
    exc = error_for(httpx.Response(429, json=quota_body(quota_id="GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                                                        delay="22305.649886595s")))
    assert isinstance(exc, LLMQuotaExhausted) and not exc.retryable
    assert exc.retry_after_s == pytest.approx(22305.65)
    assert "It resets in about 6 hours." in exc.user_message and "billing" in exc.user_message
    assert "AIza" not in exc.user_message


def test_daily_quota_recognised_from_the_message_alone() -> None:
    exc = error_for(httpx.Response(429, json={"error": {
        "message": "Generate content requests per day limit exceeded on Free Tier."}}))
    assert isinstance(exc, LLMQuotaExhausted)
    assert "midnight Pacific time" in exc.user_message  # no wait given, so the documented reset time


def test_long_wait_is_treated_as_quota_even_without_a_daily_id() -> None:
    exc = error_for(httpx.Response(429, json=quota_body(quota_id="SomeOtherQuota", delay="1800s")))
    assert isinstance(exc, LLMQuotaExhausted) and "about 30 minutes" in exc.user_message


def test_per_minute_limit_stays_retryable_with_googles_delay() -> None:
    exc = error_for(httpx.Response(429, json=quota_body(quota_id="GenerateRequestsPerMinutePerProjectPerModel",
                                                        delay="32s")))
    assert isinstance(exc, LLMRateLimited) and exc.retryable and exc.retry_after_s == 32.0


def test_retry_after_header_takes_precedence() -> None:
    exc = error_for(httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "quota"}}))
    assert isinstance(exc, LLMRateLimited) and exc.retry_after_s == 7.0


@pytest.mark.parametrize("body", [[1, 2], {"error": "text"}, {"error": {"details": "x"}}])
def test_unexpected_error_bodies_do_not_crash(body: Any) -> None:
    assert isinstance(error_for(httpx.Response(429, json=body)), LLMRateLimited)


@pytest.mark.parametrize("seconds, phrase", [(20, "about a minute"), (600, "about 10 minutes"),
                                             (3300, "about an hour"), (22305, "about 6 hours")])
def test_wait_phrase(seconds: float, phrase: str) -> None:
    assert wait_phrase(seconds) == phrase


def test_orchestrator_does_not_retry_a_used_up_quota(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                     indexed_course: Course) -> None:
    fake_llm.queue(LLMQuotaExhausted("429", user_message="The AI service's request limit has been reached."))
    response = container.orchestrator.run(WorkflowRequest(
        request_type="ask_question", user_id=uid, course_id=str(indexed_course.id),
        payload={"question": "Which traversal uses a queue?"}))
    assert response.status == "partial" and response.error.code == "llm_quota_exhausted"
    assert not response.error.retryable and len(fake_llm.requests) == 1
    assert response.result.answer.startswith("The AI service's request limit has been reached.")
    assert response.result.passages  # the student still sees the relevant passages