# ADR 0006: Orchestrator skeleton and Research Agent

- **Status:** Accepted (2026-11-27)

## Orchestrator

- **One compiled LangGraph `StateGraph` serves every request type.** Phase 3 registers `ask_question`, which runs `validate_request → retrieve_context → answer_question → finalize`. Each later request type adds one entry to `PAYLOAD_MODELS` (schemas/workflow.py) and to the routing tables (orchestrator/routing.py), plus its nodes. A test asserts that every registered type has a route.
- **Retries use LangGraph's `RetryPolicy`.** It applies to nodes that call the LLM and retries only errors marked `retryable` (timeout, rate limit, outage), with exponential backoff from `LLM_RETRY_INITIAL_S` for `LLM_MAX_ATTEMPTS` attempts.
- **Fallbacks use LangGraph 1.2's node-level `error_handler`.** It receives a `NodeError` after retries run out and returns a `Command` that goes to `finalize`.
  - `answer_question` falls back to a `partial` response that still shows the retrieved passages.
  - Every other node gets an `error` response with a message that is safe to show the student.
  - `Orchestrator.run` also catches a crash in a handler itself, so callers always get a `WorkflowResponse`.
- **Tracing.** Every attempt of every node is recorded, failed attempts that were retried included, and written to `agent_execution_logs` at the end of the run. Agents receive a `RecordingLLM` wrapper, so each call's tokens, latency and estimated cost land in the trace of the node that made it, without the agents knowing tracing exists.
  - The active tracer is held in a context variable, not in LangGraph's `config`. LangGraph only injects `config` into parameters annotated as `RunnableConfig`, and this project uses postponed annotations. Error handlers don't receive `config` at all. LangGraph runs nodes and handlers in a copy of the caller's context, which a test confirms.
  - A failure to write trace logs never fails the student's request.
- **No checkpointer.** Runs are request-scoped and finish in seconds, and nothing pauses for a person.
- **Conversations are saved by `ResearchService`, not by `finalize`.** The orchestrator stays generic: it returns a response, and the application service decides what to store. (This differs slightly from the original design, where `finalize` saved the conversation turn.)
- **Ownership is checked in `validate_request`.** Any agent work on another student's course stops there with `not_found`.

## Research Agent

- **Retrieval.** Up to `RETRIEVAL_CANDIDATES` vector hits are filtered by `RETRIEVAL_MIN_SCORE`. MMR (`RETRIEVAL_MMR_LAMBDA` = 0.7) then picks `RETRIEVAL_TOP_K` passages, so questions that span documents get evidence from each. Passages are then added until `CONTEXT_MAX_TOKENS` is reached; the best passage is always kept.
- **Follow-up questions.** Questions of eight words or fewer are searched together with the previous user question, so "and for DFS?" retrieves the right material without an extra LLM call.
- **The prompt keeps sources separate from instructions.** Sources appear only in the user turn, as `<source id=… document=… pages=…>` elements, with any `<source`/`</source` text inside them neutralised. Passages the injection scanner flagged carry `flagged="possible-instructions"`. The system prompt says sources are data, that every claim needs `[S#]` citations, and that the answer must be "not found" rather than guessed.
- **Structured output.** Answers come back as `ResearchDraft` (`status`, `answer`, `cited_source_ids`, `unsupported_points`), with one repair round-trip.
- **Citation checks.** Citations to sources the model was not given are removed, with a warning. A "grounded" or "partially grounded" answer that cites nothing becomes `not_found`, and the passages are still shown.
- **No evidence, no LLM call.** When nothing passes the relevance threshold, the answer is `not_found`. A general-knowledge answer is produced only when the student turns it on; it is labelled and has no citations.

## Evaluation

`scripts/eval_rag.py` scores a labelled JSON Lines question set for a real course: hit rate@k, MRR and not-found rate, plus grounded and abstention rates with `--with-answers`. The Phase 3 target is a hit rate@6 of at least 0.8 with unanswerable questions returning not_found. `RETRIEVAL_MIN_SCORE` should be tuned with this script on real lecture notes and the real embedding model.