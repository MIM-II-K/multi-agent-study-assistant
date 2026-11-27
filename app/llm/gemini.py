"""Google Gemini adapter over the REST `generateContent` endpoint.

Uses httpx directly instead of the SDK: one small dependency, full control over timeouts and error
mapping, and it can be tested offline with httpx.MockTransport.

Structured output: the request sets `generationConfig.responseFormat.text` to JSON with a JSON Schema
(the current documented form). If the API rejects that field as unknown, the adapter retries once
with the older `responseMimeType` + `responseJsonSchema` fields and remembers the choice.
"""

from __future__ import annotations

import copy
import logging
import time
from typing import Any

import httpx
from pydantic import BaseModel

from app.llm.base import LLMRequest, LLMResponse, TokenUsage
from app.llm.errors import (
    LLMAuthError,
    LLMBadRequest,
    LLMBlocked,
    LLMError,
    LLMInvalidOutput,
    LLMRateLimited,
    LLMTimeout,
    LLMUnavailable,
)

logger = logging.getLogger(__name__)

# JSON Schema keywords Gemini documents as supported. Everything else is dropped; Pydantic still
# enforces the full schema (lengths, patterns) when the response is parsed.
_ALLOWED_KEYS = {
    "type", "properties", "required", "items", "prefixItems", "enum", "description", "title",
    "minimum", "maximum", "minItems", "maxItems", "format", "anyOf", "additionalProperties",
}
_BLOCK_FINISH_REASONS = {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII",
                         "IMAGE_SAFETY", "LANGUAGE"}


def to_gemini_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON Schema -> self-contained schema Gemini accepts ($refs inlined, unsupported keys dropped)."""
    raw = model.model_json_schema()
    defs = raw.get("$defs", {})

    def resolve(node: Any, depth: int = 0) -> Any:
        if depth > 32:
            raise ValueError(f"schema for {model.__name__} is too deeply nested")
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                merged = {**copy.deepcopy(defs[name]), **{k: v for k, v in node.items() if k != "$ref"}}
                return resolve(merged, depth + 1)
            out: dict[str, Any] = {}
            for key, value in node.items():
                if key == "properties":
                    out[key] = {p: resolve(s, depth + 1) for p, s in value.items()}
                elif key in _ALLOWED_KEYS:
                    out[key] = resolve(value, depth + 1)
                elif key == "const":
                    out["enum"] = [value]
            return out
        if isinstance(node, list):
            return [resolve(v, depth + 1) for v in node]
        return node

    schema = resolve({k: v for k, v in raw.items() if k != "$defs"})
    return schema


def _seconds(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:  # Retry-After may also be an HTTP date; treat it as unknown
        return None


class GeminiClient:
    provider = "gemini"

    def __init__(self, *, api_key: str, model: str, base_url: str = "https://generativelanguage.googleapis.com",
                 timeout_s: float = 60.0, http_client: httpx.Client | None = None) -> None:
        if not api_key:
            raise LLMAuthError("missing Gemini API key", user_message="No AI service key is configured.")
        self.model = model
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/v1beta/models/{model}:generateContent"
        self._timeout_s = timeout_s
        self._http = http_client or httpx.Client()
        self._legacy_json_fields = False

    # -- request building ------------------------------------------------------------------------
    def build_body(self, request: LLMRequest) -> dict[str, Any]:
        contents = [{"role": "user" if m.role == "user" else "model", "parts": [{"text": m.content}]}
                    for m in request.messages]
        generation: dict[str, Any] = {"temperature": request.temperature, "maxOutputTokens": request.max_tokens}
        if request.response_schema is not None:
            schema = to_gemini_schema(request.response_schema)
            if self._legacy_json_fields:
                generation["responseMimeType"] = "application/json"
                generation["responseJsonSchema"] = schema
            else:
                generation["responseFormat"] = {"text": {"mimeType": "APPLICATION_JSON", "schema": schema}}
        body: dict[str, Any] = {"contents": contents, "generationConfig": generation}
        if request.system:
            body["systemInstruction"] = {"parts": [{"text": request.system}]}
        return body

    # -- call ------------------------------------------------------------------------------------
    def complete(self, request: LLMRequest) -> LLMResponse:
        try:
            return self._complete_once(request)
        except LLMBadRequest as exc:
            mentions_field = any(name in str(exc) for name in ("responseFormat", "response_format"))
            if request.response_schema is not None and not self._legacy_json_fields and mentions_field:
                logger.warning("gemini rejected responseFormat; switching to responseJsonSchema")
                self._legacy_json_fields = True
                return self._complete_once(request)
            raise

    def _complete_once(self, request: LLMRequest) -> LLMResponse:
        body = self.build_body(request)
        timeout = request.timeout_s or self._timeout_s
        started = time.perf_counter()
        try:
            resp = self._http.post(self._url, json=body, timeout=timeout,
                                   headers={"x-goog-api-key": self._api_key, "Content-Type": "application/json"})
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"gemini timed out after {timeout}s") from exc
        except httpx.TransportError as exc:
            raise LLMUnavailable(f"gemini transport error: {type(exc).__name__}") from exc
        latency_ms = int((time.perf_counter() - started) * 1000)
        if resp.status_code != 200:
            raise self._map_http_error(resp)
        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMUnavailable("gemini returned a non-JSON response") from exc
        return self._parse(data, latency_ms, structured=request.response_schema is not None)

    def _parse(self, data: dict[str, Any], latency_ms: int, *, structured: bool) -> LLMResponse:
        feedback = data.get("promptFeedback") or {}
        if feedback.get("blockReason"):
            raise LLMBlocked(f"prompt blocked: {feedback['blockReason']}")
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMUnavailable("gemini returned no candidates")
        candidate = candidates[0]
        finish = candidate.get("finishReason")
        if finish in _BLOCK_FINISH_REASONS:
            raise LLMBlocked(f"response blocked: {finish}")
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if finish == "MAX_TOKENS" and structured:
            raise LLMInvalidOutput("response truncated at max tokens")
        if not text.strip():
            raise LLMInvalidOutput(f"empty response (finishReason={finish})")
        usage_raw = data.get("usageMetadata") or {}
        completion = usage_raw.get("candidatesTokenCount")
        thoughts = usage_raw.get("thoughtsTokenCount")
        if completion is not None or thoughts is not None:
            completion = (completion or 0) + (thoughts or 0)
        usage = TokenUsage(prompt_tokens=usage_raw.get("promptTokenCount"), completion_tokens=completion)
        return LLMResponse(text=text, usage=usage, provider=self.provider,
                           model=data.get("modelVersion") or self.model, latency_ms=latency_ms,
                           finish_reason=finish)

    @staticmethod
    def _map_http_error(resp: httpx.Response) -> LLMError:
        try:
            message = resp.json().get("error", {}).get("message", "")
        except ValueError:
            message = resp.text[:300]
        status = resp.status_code
        detail = f"gemini HTTP {status}: {message}"[:600]
        if status == 429:
            return LLMRateLimited(detail, retry_after_s=_seconds(resp.headers.get("retry-after")))
        if status in (401, 403):
            return LLMAuthError(detail)
        if status == 408 or status == 504:
            return LLMTimeout(detail)
        if status >= 500:
            return LLMUnavailable(detail)
        return LLMBadRequest(detail)