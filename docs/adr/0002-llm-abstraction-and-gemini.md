# ADR 0002: LLM abstraction and the Gemini adapter

- **Status:** Accepted (2026-11-25)

## Context

Agents must not depend on one provider. Gemini is the provider for this project. Tests must run offline and deterministically.

## Decisions

- **One small interface.** `LLMClient` has a single method, `complete(LLMRequest) -> LLMResponse`. Agents receive the client by injection.
- **Gemini through REST.** The adapter calls the Gemini REST API with `httpx` instead of the Google SDK. That means one small dependency, explicit timeouts and error mapping, and offline tests with `httpx.MockTransport`.
- **Structured output.** Requests use `generationConfig.responseFormat.text`, the form documented in November 2026, with a JSON Schema generated from the Pydantic model. `$ref`s are inlined and unsupported keywords are dropped. Pydantic then validates the full schema, including lengths and patterns. If the API rejects `responseFormat` as an unknown field, the adapter retries once with the older `responseMimeType` and `responseJsonSchema` fields and remembers that choice.
- **Normalised errors.** Provider errors become `LLMTimeout`, `LLMRateLimited` and `LLMUnavailable` (retryable), or `LLMAuthError`, `LLMBadRequest`, `LLMBlocked` and `LLMInvalidOutput` (not retryable).
- **No retries in the adapter.** The orchestrator's retry policy decides, because it knows the context. Inside `complete_structured`, invalid structured output gets one repair round-trip.
- **Token accounting.** Reasoning ("thought") tokens are counted as completion tokens, because they are billed as output. Cost is estimated only when prices are configured; otherwise it is reported as unknown rather than zero.
- **Tests.** `FakeLLM` serves scripted replies and records every request.

## Consequences

Adding a provider means writing one adapter and adding one branch in `build_llm_client`. The live behaviour of Gemini is covered by the opt-in `pytest -m llm` suite.