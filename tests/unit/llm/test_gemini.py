"""Gemini adapter against a mocked HTTP transport: request shape, parsing and error mapping."""

from __future__ import annotations

import json
from typing import Any, Literal

import httpx
import pytest
from pydantic import BaseModel, Field

from app.llm.base import ChatMessage, LLMRequest
from app.llm.errors import (
    LLMAuthError,
    LLMBadRequest,
    LLMBlocked,
    LLMInvalidOutput,
    LLMRateLimited,
    LLMTimeout,
    LLMUnavailable,
)
from app.llm.gemini import GeminiClient, to_gemini_schema

API_KEY = "AIza" + "k" * 35


class Inner(BaseModel):
    name: str = Field(min_length=2, description="a name")
    kind: Literal["x", "y"]


class Outer(BaseModel):
    items: list[Inner]
    note: str | None = None


def ok_body(text: str, finish: str = "STOP", **extra: Any) -> dict[str, Any]:
    return {"candidates": [{"content": {"parts": [{"text": text}], "role": "model"}, "finishReason": finish}],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 5, "thoughtsTokenCount": 3},
            "modelVersion": "gemini-3.8-flash", **extra}


def make_client(handler: Any) -> tuple[GeminiClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = GeminiClient(api_key=API_KEY, model="gemini-3.8-flash",
                          http_client=httpx.Client(transport=httpx.MockTransport(wrapped)))
    return client, seen


def req(schema: type[BaseModel] | None = None) -> LLMRequest:
    return LLMRequest(system="Be brief.", response_schema=schema, max_tokens=100, temperature=0.1,
                      messages=[ChatMessage(role="user", content="hi"),
                                ChatMessage(role="assistant", content="hello"),
                                ChatMessage(role="user", content="list items")])


def test_request_shape_plain_text() -> None:
    client, seen = make_client(lambda r: httpx.Response(200, json=ok_body("hello")))
    out = client.complete(req())
    sent = seen[0]
    body = json.loads(sent.content)
    assert sent.url.path == "/v1beta/models/gemini-3.8-flash:generateContent"
    assert sent.headers["x-goog-api-key"] == API_KEY and "key=" not in str(sent.url)
    assert body["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["generationConfig"] == {"temperature": 0.1, "maxOutputTokens": 100}
    assert out.text == "hello" and out.provider == "gemini" and out.finish_reason == "STOP"
    assert out.usage.prompt_tokens == 12 and out.usage.completion_tokens == 8  # thoughts are billed output


def test_structured_request_uses_response_format() -> None:
    client, seen = make_client(lambda r: httpx.Response(200, json=ok_body('{"items": []}')))
    client.complete(req(Outer))
    fmt = json.loads(seen[0].content)["generationConfig"]["responseFormat"]["text"]
    assert fmt["mimeType"] == "APPLICATION_JSON"
    assert fmt["schema"]["properties"]["items"]["items"]["properties"]["kind"]["enum"] == ["x", "y"]


def test_schema_conversion_inlines_refs_and_drops_unsupported_keys() -> None:
    schema = to_gemini_schema(Outer)
    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text and "minLength" not in text and "default" not in text
    assert schema["required"] == ["items"]
    assert schema["properties"]["items"]["items"]["properties"]["name"]["description"] == "a name"


def test_falls_back_to_legacy_json_fields_once() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        gen = json.loads(request.content)["generationConfig"]
        if "responseFormat" in gen:
            return httpx.Response(400, json={"error": {"message": 'Invalid JSON payload received. Unknown name '
                                                       '"responseFormat" at \'generation_config\''}})
        assert gen["responseMimeType"] == "application/json" and "responseJsonSchema" in gen
        return httpx.Response(200, json=ok_body('{"items": []}'))

    client, _ = make_client(handler)
    client.complete(req(Outer))
    client.complete(req(Outer))
    assert calls["n"] == 3  # one rejected call, then legacy fields are remembered


def test_thought_parts_are_excluded() -> None:
    body = ok_body("")
    body["candidates"][0]["content"]["parts"] = [{"text": "thinking...", "thought": True}, {"text": "answer"}]
    client, _ = make_client(lambda r: httpx.Response(200, json=body))
    assert client.complete(req()).text == "answer"


@pytest.mark.parametrize("response, error", [
    (httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "quota"}}), LLMRateLimited),
    (httpx.Response(401, json={"error": {"message": "bad key"}}), LLMAuthError),
    (httpx.Response(403, json={"error": {"message": "denied"}}), LLMAuthError),
    (httpx.Response(400, json={"error": {"message": "bad"}}), LLMBadRequest),
    (httpx.Response(503, text="unavailable"), LLMUnavailable),
    (httpx.Response(504, json={"error": {"message": "deadline"}}), LLMTimeout),
    (httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}), LLMBlocked),
    (httpx.Response(200, json=ok_body("x", finish="SAFETY")), LLMBlocked),
    (httpx.Response(200, json={"candidates": []}), LLMUnavailable),
    (httpx.Response(200, json=ok_body("   ")), LLMInvalidOutput),
    (httpx.Response(200, text="not json"), LLMUnavailable),
])
def test_error_mapping(response: httpx.Response, error: type[Exception]) -> None:
    client, _ = make_client(lambda r: response)
    with pytest.raises(error) as info:
        client.complete(req())
    if isinstance(info.value, LLMRateLimited):
        assert info.value.retry_after_s == 7.0 and info.value.retryable


def test_truncated_structured_output_is_invalid() -> None:
    client, _ = make_client(lambda r: httpx.Response(200, json=ok_body('{"items": [', finish="MAX_TOKENS")))
    with pytest.raises(LLMInvalidOutput, match="truncated"):
        client.complete(req(Outer))


def test_transport_errors() -> None:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMTimeout):
        make_client(timeout)[0].complete(req())
    with pytest.raises(LLMUnavailable):
        make_client(refused)[0].complete(req())


def test_missing_key_rejected() -> None:
    with pytest.raises(LLMAuthError):
        GeminiClient(api_key="", model="m")


def test_retryability_flags() -> None:
    assert LLMTimeout.retryable and LLMUnavailable.retryable and LLMRateLimited.retryable
    assert not (LLMAuthError.retryable or LLMBadRequest.retryable or LLMInvalidOutput.retryable)