"""Routing: a pure function of the request type, so it is testable without running agents or an LLM."""

from __future__ import annotations

from app.orchestrator.state import WorkflowState

# First node after validation, per request type. Request types added in later phases go here.
ENTRY_NODE: dict[str, str] = {
    "ask_question": "retrieve_context",
    "generate_quiz": "retrieve_context",
    "submit_quiz": "grade_quiz",
    "analyse_performance": "analyse_performance",
    "generate_plan": "analyse_performance",     # fresh statistics first, then the planner
    "update_plan": "analyse_performance",
}

PLAN_REQUESTS = ("generate_plan", "update_plan")

# After retrieval, which node consumes the passages.
AFTER_RETRIEVAL: dict[str, str] = {
    "ask_question": "answer_question",
    "generate_quiz": "generate_quiz",
}


def route_after_validation(state: WorkflowState) -> str:
    if state.get("status") == "error":
        return "finalize"
    return ENTRY_NODE[state["request_type"]]


def route_after_retrieval(state: WorkflowState) -> str:
    return AFTER_RETRIEVAL[state["request_type"]]


def route_after_grading(state: WorkflowState) -> str:
    """A refused or failed submission has nothing new to analyse."""
    return "finalize" if state.get("status") == "error" else "analyse_performance"


def route_after_analysis(state: WorkflowState) -> str:
    """Plan requests always continue to the planner; a quiz submission does when there is an active plan."""
    if state.get("status") == "error":
        return "finalize"
    if state["request_type"] in PLAN_REQUESTS or (state["request_type"] == "submit_quiz" and state.get("plan_update")):
        return "plan_study"
    return "finalize"