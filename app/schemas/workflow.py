"""The Orchestrator boundary: one request type in, one structured response out."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.performance import AnalysePerformancePayload, PerformanceReport
from app.schemas.plan import GeneratePlanPayload, PlanView, UpdatePlanPayload
from app.schemas.quiz import GenerateQuizPayload, GradingResult, QuizView, SubmitQuizPayload
from app.schemas.research import ChatTurn, ResearchAnswer

RequestType = Literal["ask_question", "generate_quiz", "submit_quiz", "analyse_performance", "generate_plan",
                      "update_plan", "chat"]


class AskQuestionPayload(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    document_ids: list[str] | None = None
    history: list[ChatTurn] = Field(default_factory=list)
    allow_general_knowledge: bool = False


# Request types the graph can execute, with the payload model each one is validated against.
# Later phases register their request types here and in orchestrator/routing.py.
PAYLOAD_MODELS: dict[str, type[BaseModel]] = {
    "ask_question": AskQuestionPayload,
    "generate_quiz": GenerateQuizPayload,
    "submit_quiz": SubmitQuizPayload,
    "analyse_performance": AnalysePerformancePayload,
    "generate_plan": GeneratePlanPayload,
    "update_plan": UpdatePlanPayload,
}


class WorkflowRequest(BaseModel):
    request_type: RequestType
    user_id: str             # set by the calling service from the authenticated session
    course_id: str
    payload: dict[str, Any] = Field(default_factory=dict)


class ErrorInfo(BaseModel):
    code: str
    message: str             # safe to show to the student
    node: str | None = None
    retryable: bool = False


class WorkflowResponse(BaseModel):
    run_id: str
    request_type: str
    status: Literal["ok", "partial", "error"]
    result: ResearchAnswer | QuizView | GradingResult | PerformanceReport | PlanView | None = None
    performance: PerformanceReport | None = None   # the updated progress report after a quiz submission
    plan: PlanView | None = None                   # the updated study plan after a quiz submission
    warnings: list[str] = Field(default_factory=list)
    error: ErrorInfo | None = None