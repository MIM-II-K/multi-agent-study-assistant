"""Orchestrator: routing, retries, fallbacks, error handling, tracing and isolation."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from bson import ObjectId

from app.container import AppContainer
from app.llm.errors import LLMAuthError, LLMRateLimited, LLMTimeout
from app.llm.fake import FakeLLM
from app.models.course import Course
from app.orchestrator import routing
from app.schemas.research import ResearchDraft
from app.schemas.workflow import PAYLOAD_MODELS, WorkflowRequest
from app.schemas import workflow

GOOD = ResearchDraft(status="grounded", answer="BFS uses a queue [S1].", cited_source_ids=["S1"])


def ask(c: AppContainer, uid: str, course: Course, question: str = "Which traversal uses a queue?", **payload):  # noqa: ANN003, ANN201
    return c.orchestrator.run(WorkflowRequest(request_type="ask_question", user_id=uid, course_id=str(course.id),
                                              payload={"question": question, **payload}))


def nodes(c: AppContainer, uid: str, run_id: str) -> list[tuple[str, int, str]]:
    return [(log.node, log.attempt, log.status) for log in c.repos.execution_logs.list_for_run(uid, run_id)]


def test_every_registered_request_type_has_a_route(container: AppContainer) -> None:
    """Invariants only: each phase's own workflow tests check the exact path its request types take."""
    graph_nodes = set(container.orchestrator.graph.get_graph().nodes)
    assert set(PAYLOAD_MODELS) == set(routing.ENTRY_NODE)
    for request_type in PAYLOAD_MODELS:
        entry = routing.route_after_validation({"request_type": request_type})
        assert entry in graph_nodes
        if entry == "retrieve_context":
            assert routing.route_after_retrieval({"request_type": request_type}) in graph_nodes
    assert routing.route_after_validation({"request_type": "ask_question", "status": "error"}) == "finalize"


def test_happy_path_is_traced_with_tokens(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                          indexed_course: Course) -> None:
    fake_llm.queue(GOOD)
    response = ask(container, uid, indexed_course)
    assert response.status == "ok" and response.result.status == "grounded"
    assert nodes(container, uid, response.run_id) == [("validate_request", 1, "success"),
                                                       ("retrieve_context", 1, "success"),
                                                       ("answer_question", 1, "success"), ("finalize", 1, "success")]
    answer_log = container.repos.execution_logs.list_for_run(uid, response.run_id)[2]
    assert answer_log.agent == "research" and answer_log.llm.provider == "fake"
    assert answer_log.llm.prompt_tokens > 0 and answer_log.llm.completion_tokens > 0
    assert answer_log.llm.est_cost_usd is None  # no prices configured: unknown, not zero


@pytest.mark.parametrize("transient", [LLMTimeout("slow"), LLMRateLimited("busy", retry_after_s=1)])
def test_transient_llm_errors_are_retried(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                          indexed_course: Course, transient: Exception) -> None:
    fake_llm.queue(transient, GOOD)
    response = ask(container, uid, indexed_course)
    assert response.status == "ok"
    assert ("answer_question", 1, "retry") in nodes(container, uid, response.run_id)
    assert ("answer_question", 2, "success") in nodes(container, uid, response.run_id)


def test_exhausted_retries_fall_back_to_passages(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                 indexed_course: Course) -> None:
    fake_llm.queue(*[LLMTimeout("slow")] * container.settings.llm_max_attempts)
    response = ask(container, uid, indexed_course)
    assert response.status == "partial" and response.error.code == "llm_timeout"
    assert response.result.passages and response.result.passages[0].page_start == 1
    assert "most relevant passages" in response.result.answer
    trace = nodes(container, uid, response.run_id)
    assert [t for t in trace if t[0] == "answer_question"] == [("answer_question", 1, "retry"),
                                                               ("answer_question", 2, "retry"),
                                                               ("answer_question", 3, "fallback")]
    assert trace[-1] == ("finalize", 1, "success")


def test_non_retryable_errors_are_not_retried(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                              indexed_course: Course) -> None:
    fake_llm.queue(LLMAuthError("bad key"), GOOD)
    response = ask(container, uid, indexed_course)
    assert response.status == "partial" and response.error.code == "llm_auth"
    assert fake_llm.remaining == 1  # the second reply was never requested


def test_invalid_structured_output_falls_back(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                              indexed_course: Course) -> None:
    fake_llm.queue("not json", "still not json")
    response = ask(container, uid, indexed_course)
    assert response.status == "partial" and response.error.code == "llm_invalid_output"


def test_not_found_without_llm(container: AppContainer, fake_llm: FakeLLM, uid: str, indexed_course: Course) -> None:
    response = ask(container, uid, indexed_course, "Causes of the French Revolution")
    assert response.status == "ok" and response.result.status == "not_found" and fake_llm.requests == []


@pytest.mark.parametrize("payload, code", [
    ({}, "invalid_input"),
    ({"question": "x"}, "invalid_input"),
    ({"question": "Which traversal?", "history": "not a list"}, "invalid_input"),
])
def test_invalid_payloads_are_rejected_before_any_agent(container: AppContainer, uid: str, indexed_course: Course,
                                                         payload: dict, code: str) -> None:
    response = container.orchestrator.run(WorkflowRequest(request_type="ask_question", user_id=uid,
                                                          course_id=str(indexed_course.id), payload=payload))
    assert response.status == "error" and response.error.code == code and response.result is None
    assert [n[0] for n in nodes(container, uid, response.run_id)] == ["validate_request", "finalize"]


def test_unsupported_request_type(container: AppContainer, uid: str, indexed_course: Course,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(workflow.PAYLOAD_MODELS, "chat", raising=False)  # a type with no graph path
    response = container.orchestrator.run(WorkflowRequest(request_type="chat", user_id=uid,
                                                          course_id=str(indexed_course.id)))
    assert response.status == "error" and response.error.message == "That action is not available yet."

def test_another_students_course_is_not_found(container: AppContainer, fake_llm: FakeLLM,
                                              indexed_course: Course) -> None:
    other = str(ObjectId())
    response = ask(container, other, indexed_course)
    assert response.status == "error" and response.error.code == "not_found"
    assert fake_llm.requests == []


def test_trace_persistence_failure_does_not_break_the_request(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                              indexed_course: Course,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(container.repos.execution_logs, "insert_many",
                        lambda logs: (_ for _ in ()).throw(RuntimeError("db down")))
    fake_llm.queue(GOOD)
    assert ask(container, uid, indexed_course).status == "ok"


def test_agents_do_not_import_each_other() -> None:
    agents_dir = Path(__file__).resolve().parents[2] / "app" / "agents"
    for path in agents_dir.glob("*_agent.py"):
        imported = {node.module for node in ast.walk(ast.parse(path.read_text()))
                    if isinstance(node, ast.ImportFrom) and node.module}
        others = {m for m in imported if m.startswith("app.agents.") and m.endswith("_agent")}
        assert not others, f"{path.name} imports {others}"