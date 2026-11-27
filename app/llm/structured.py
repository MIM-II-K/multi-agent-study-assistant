"""Structured output: parse into a Pydantic model, with one repair round-trip on failure."""

from __future__ import annotations

import json
import logging
import re

from pydantic import BaseModel, ValidationError

from app.llm.base import ChatMessage, LLMClient, LLMRequest, LLMResponse
from app.llm.errors import LLMInvalidOutput

logger = logging.getLogger(__name__)

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def extract_json(text: str) -> str:
    """Strip markdown fences some models add despite JSON mode."""
    match = _FENCE.match(text)
    return match.group(1) if match else text.strip()


def parse_into[T: BaseModel](text: str, schema: type[T]) -> T:
    return schema.model_validate_json(extract_json(text))


def _describe(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = [f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in exc.errors()[:10]]
        return "; ".join(parts)
    return str(exc)[:500]


def complete_structured[T: BaseModel](client: LLMClient, request: LLMRequest, schema: type[T], *,
                                      max_repairs: int = 1) -> tuple[T, list[LLMResponse]]:
    """Ask for `schema`, validate, and on failure send the errors back once for a corrected answer.

    Returns the parsed object and every raw response (for token and latency accounting).
    Raises LLMInvalidOutput when no valid object is produced.
    """
    req = request.model_copy(update={"response_schema": schema})
    responses: list[LLMResponse] = []
    last_error: Exception | None = None
    for attempt in range(max_repairs + 1):
        response = client.complete(req)
        responses.append(response)
        try:
            parsed = parse_into(response.text, schema)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            logger.warning("llm structured output invalid",
                           extra={"purpose": request.purpose, "attempt": attempt + 1, "error": _describe(exc)})
            repair = (f"Your previous reply was not valid for the required JSON schema. Problems: "
                      f"{_describe(exc)}. Reply again with ONLY a JSON object that satisfies the schema.")
            req = req.model_copy(update={"messages": [
                *req.messages,
                ChatMessage(role="assistant", content=response.text[:8000]),
                ChatMessage(role="user", content=repair),
            ]})
            continue
        response.parsed = parsed
        return parsed, responses
    raise LLMInvalidOutput(f"invalid structured output for {schema.__name__}: {_describe(last_error)}")  # type: ignore[arg-type]