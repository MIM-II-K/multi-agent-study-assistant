"""LangGraph state for one workflow run.

Lists that several nodes may append to use `operator.add` reducers. No checkpointer is configured:
runs are request-scoped and short, and nothing pauses for a person (ADR 0006).
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from app.schemas.documents import RetrievedPassage
from app.schemas.performance import PerformanceReport
from app.schemas.plan import PlanView
from app.schemas.quiz import GradingResult, QuizView
from app.schemas.research import ResearchAnswer
from app.schemas.workflow import ErrorInfo, WorkflowResponse


class WorkflowState(TypedDict, total=False):
    run_id: str
    request_type: str
    user_id: str
    course_id: str
    payload: dict[str, Any]
    request: Any                                   # the validated payload model for request_type
    passages: list[RetrievedPassage]               # Research -> answer / Quiz hand-off
    covered_topic_ids: list[str]                   # quiz topics that retrieval found material for
    research_answer: ResearchAnswer
    quiz: QuizView
    grading: GradingResult
    performance: PerformanceReport                 # Performance -> Planner hand-off
    plan_update: bool                              # submit_quiz: an active plan exists and should follow
    plan: PlanView
    status: Literal["ok", "partial", "error"]
    error: ErrorInfo
    warnings: Annotated[list[str], operator.add]
    response: WorkflowResponse