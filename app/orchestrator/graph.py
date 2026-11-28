"""The LangGraph orchestrator. It coordinates agents; it is not an agent itself.

    ask_question         validate_request → retrieve_context → answer_question     → finalize
    generate_quiz        validate_request → retrieve_context → generate_quiz       → finalize
    submit_quiz          validate_request → grade_quiz → analyse_performance [→ plan_study] → finalize
    analyse_performance  validate_request → analyse_performance                    → finalize
    generate_plan        validate_request → analyse_performance → plan_study       → finalize
    update_plan          validate_request → analyse_performance → plan_study       → finalize
    (any validation error goes straight from validate_request to finalize; plan_study runs after a quiz
    submission only when the course has an active plan that hasn't ended)

- validate_request: parses the payload for the request type, checks course ownership and, for quizzes,
  that the topics belong to the course.
- Nodes that call the LLM get a RetryPolicy for retryable LLM errors (timeouts, rate limits, outages).
- When a node still fails, its error handler decides what the student gets: answer_question falls back to
  a `partial` response that still shows the retrieved passages; every other node gets an `error` response
  with a safe message. Either way the run reaches `finalize`, and every attempt is traced.
- grade_quiz is pure code, so it has no retry policy: retrying a deterministic failure can't help.
- analyse_performance calls the LLM only when insights were asked for (never after a quiz submission).
  If the LLM still fails after retries, the report is rebuilt without it, using rule-based insights.
- plan_study calls the LLM only when AI wording was asked for. If that fails, the plan is built with the
  standard wording. After a quiz submission a planner failure only adds a warning: the grade is kept.
"""

from __future__ import annotations

import logging
import math
from typing import Any
from uuid import uuid4

from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy
from pydantic import ValidationError

from app.agents.performance_agent import PerformanceAgent
from app.agents.planner_agent import PlannerAgent
from app.agents.quiz_agent import QuizAgent
from app.agents.research_agent import ResearchAgent
from app.config.settings import Settings
from app.core.clock import Clock
from app.core.errors import InvalidInputError
from app.models.course import Topic
from app.orchestrator import routing
from app.orchestrator.state import WorkflowState
from app.orchestrator.tracing import Tracer, current_tracer, traced, use_tracer, user_message_for
from app.repositories.analytics import AgentExecutionLogRepository
from app.repositories.courses import CourseRepository
from app.schemas.documents import RetrievedPassage
from app.schemas.performance import AnalysePerformancePayload, PerformanceRequest
from app.schemas.quiz import GenerateQuizPayload, QuizRequest
from app.schemas.research import ResearchAnswer, ResearchQuery
from app.schemas.workflow import PAYLOAD_MODELS, ErrorInfo, WorkflowRequest, WorkflowResponse

logger = logging.getLogger(__name__)

QUIZ_PASSAGES = 8           # passages a quiz is written from (more when many topics are selected)
QUIZ_MAX_PASSAGES = 12


def _retry_on(exc: Exception) -> bool:
    return bool(getattr(exc, "retryable", False))


class Orchestrator:
    def __init__(self, *, research: ResearchAgent, quiz: QuizAgent, performance: PerformanceAgent,
                 planner: PlannerAgent, courses: CourseRepository, logs: AgentExecutionLogRepository,
                 settings: Settings, clock: Clock) -> None:
        self._research = research
        self._quiz = quiz
        self._performance = performance
        self._planner = planner
        self._courses = courses
        self._logs = logs
        self._settings = settings
        self._clock = clock
        self._graph = self._build()

    # -- public ----------------------------------------------------------------------------------
    def run(self, request: WorkflowRequest) -> WorkflowResponse:
        run_id = uuid4().hex
        tracer = Tracer(run_id, request.request_type, request.user_id, self._clock)
        initial: WorkflowState = {"run_id": run_id, "request_type": request.request_type,
                                  "user_id": request.user_id, "course_id": request.course_id,
                                  "payload": request.payload, "warnings": []}
        try:
            with use_tracer(tracer):
                final = self._graph.invoke(initial)
            response = final["response"]
        except Exception as exc:  # an error handler itself failed: still answer with a clean error
            logger.exception("workflow crashed", extra={"run_id": run_id})
            response = WorkflowResponse(run_id=run_id, request_type=request.request_type, status="error",
                                        error=ErrorInfo(code="internal", message=user_message_for(exc)))
        self._persist(tracer)
        return response

    @property
    def graph(self) -> Any:
        return self._graph

    # -- graph -----------------------------------------------------------------------------------
    def _build(self) -> Any:
        llm_retry = RetryPolicy(max_attempts=self._settings.llm_max_attempts,
                                initial_interval=self._settings.llm_retry_initial_s, backoff_factor=2.0,
                                max_interval=30.0, jitter=self._settings.llm_retry_initial_s > 0, retry_on=_retry_on)
        g = StateGraph(WorkflowState)
        g.add_node("validate_request", self._validate_request, error_handler=self._fail)
        g.add_node("retrieve_context", self._retrieve_context, error_handler=self._fail)
        g.add_node("answer_question", self._answer_question, retry_policy=llm_retry,
                   error_handler=self._answer_fallback)
        g.add_node("generate_quiz", self._generate_quiz, retry_policy=llm_retry, error_handler=self._fail)
        g.add_node("grade_quiz", self._grade_quiz, error_handler=self._fail)
        g.add_node("analyse_performance", self._analyse_performance, retry_policy=llm_retry,
                   error_handler=self._analysis_fallback)
        g.add_node("plan_study", self._plan_study, retry_policy=llm_retry, error_handler=self._plan_fallback)
        g.add_node("finalize", self._finalize)
        g.add_edge(START, "validate_request")
        g.add_conditional_edges("validate_request", routing.route_after_validation,
                                {**{n: n for n in routing.ENTRY_NODE.values()}, "finalize": "finalize"})
        g.add_conditional_edges("retrieve_context", routing.route_after_retrieval,
                                {n: n for n in routing.AFTER_RETRIEVAL.values()})
        g.add_conditional_edges("grade_quiz", routing.route_after_grading,
                                {"analyse_performance": "analyse_performance", "finalize": "finalize"})
        g.add_conditional_edges("analyse_performance", routing.route_after_analysis,
                                {"plan_study": "plan_study", "finalize": "finalize"})
        for node in ("answer_question", "generate_quiz", "plan_study"):
            g.add_edge(node, "finalize")
        g.add_edge("finalize", END)
        return g.compile()

    # -- nodes -----------------------------------------------------------------------------------
    @traced("validate_request")
    def _validate_request(self, state: WorkflowState) -> dict[str, Any]:
        model = PAYLOAD_MODELS.get(state["request_type"])
        if model is None:
            raise InvalidInputError(f"unsupported request type {state['request_type']}",
                                    user_message="That action is not available yet.")
        try:
            request = model.model_validate(state.get("payload") or {})
        except ValidationError as exc:
            raise InvalidInputError(str(exc), user_message="The request was incomplete or invalid.") from exc
        course = self._courses.get(state["user_id"], state["course_id"])  # NotFound for other students
        if isinstance(request, GenerateQuizPayload):
            request = self._quiz_request(state, course.topics, request)
        elif isinstance(request, AnalysePerformancePayload):
            request = PerformanceRequest(user_id=state["user_id"], course_id=state["course_id"],
                                         generate_insights=request.generate_insights)
        update: dict[str, Any] = {"request": request}
        if state["request_type"] == "submit_quiz":
            update["plan_update"] = self._planner.updatable(state["user_id"], state["course_id"])
        return update

    @traced("retrieve_context", agent="research")
    def _retrieve_context(self, state: WorkflowState) -> dict[str, Any]:
        if state["request_type"] == "generate_quiz":
            return self._retrieve_for_quiz(state)
        return {"passages": self._research.retrieve(self._research_query(state))}

    @traced("answer_question", agent="research")
    def _answer_question(self, state: WorkflowState) -> dict[str, Any]:
        answer = self._research.answer(self._research_query(state), state.get("passages", []))
        return {"research_answer": answer, "warnings": answer.warnings}

    @traced("generate_quiz", agent="quiz")
    def _generate_quiz(self, state: WorkflowState) -> dict[str, Any]:
        view = self._quiz.generate(state["request"], state.get("passages", []))
        return {"quiz": view, "warnings": view.warnings}

    @traced("grade_quiz", agent="quiz")
    def _grade_quiz(self, state: WorkflowState) -> dict[str, Any]:
        return {"grading": self._quiz.grade(state["user_id"], state["request"])}

    @traced("analyse_performance", agent="performance")
    def _analyse_performance(self, state: WorkflowState) -> dict[str, Any]:
        report, warnings = self._performance.analyse(self._performance_request(state))
        return {"performance": report, "warnings": warnings}

    @traced("plan_study", agent="planner")
    def _plan_study(self, state: WorkflowState) -> dict[str, Any]:
        return self._build_plan(state)

    def _build_plan(self, state: WorkflowState, *, ai_wording: bool | None = None) -> dict[str, Any]:
        user_id, course_id, report = state["user_id"], state["course_id"], state["performance"]
        request = state["request"]
        if state["request_type"] == "generate_plan":
            payload = request if ai_wording is None else request.model_copy(update={"ai_wording": ai_wording})
            plan, warnings = self._planner.create(user_id, course_id, payload, report)
        elif state["request_type"] == "update_plan":
            wording = request.ai_wording if ai_wording is None else ai_wording
            plan, warnings = self._planner.update(user_id, course_id, report, reason="You asked for an update.",
                                                  ai_wording=wording)
        else:
            plan, warnings = self._planner.update(user_id, course_id, report, reason="A quiz was submitted.")
        return {"plan": plan, "warnings": warnings}

    @traced("finalize")
    def _finalize(self, state: WorkflowState) -> dict[str, Any]:
        status = state.get("status") or "ok"
        warnings = list(dict.fromkeys(state.get("warnings", [])))
        result: Any = state.get("research_answer") or state.get("grading")
        if state.get("quiz") is not None:
            result = state["quiz"].model_copy(update={"warnings": warnings})
        performance, plan = state.get("performance"), state.get("plan")
        if result is None and status != "error":
            result = plan if state["request_type"] in routing.PLAN_REQUESTS else performance
        response = WorkflowResponse(run_id=state["run_id"], request_type=state["request_type"], status=status,
                                    result=result, warnings=warnings, error=state.get("error"),
                                    performance=performance, plan=plan)
        return {"response": response}

    # -- error handlers --------------------------------------------------------------------------
    def _fail(self, state: WorkflowState, error: NodeError) -> Command:
        current_tracer().mark_last(error.node, "error")
        exc = error.error
        logger.warning("workflow node failed", extra={"run_id": state.get("run_id"), "node": error.node,
                                                      "error_type": type(exc).__name__})
        info = ErrorInfo(code=getattr(exc, "code", "internal"), message=user_message_for(exc), node=error.node,
                         retryable=bool(getattr(exc, "retryable", False)))
        return Command(update={"status": "error", "error": info}, goto="finalize")

    def _answer_fallback(self, state: WorkflowState, error: NodeError) -> Command:
        """The LLM failed after retries: still show the student the passages that were found."""
        current_tracer().mark_last(error.node, "fallback")
        exc = error.error
        message = f"{user_message_for(exc)} The most relevant passages from your notes are shown instead."
        logger.warning("answer fallback", extra={"run_id": state.get("run_id"), "error_type": type(exc).__name__})
        passages = state.get("passages", [])
        answer = ResearchAnswer(status="not_found", answer=message, passages=passages, warnings=[message])
        info = ErrorInfo(code=getattr(exc, "code", "internal"), message=user_message_for(exc), node=error.node,
                         retryable=bool(getattr(exc, "retryable", False)))
        return Command(update={"status": "partial", "research_answer": answer, "error": info,
                               "warnings": [message]}, goto="finalize")

    def _analysis_fallback(self, state: WorkflowState, error: NodeError) -> Command:
        """Insights failed after retries (or the analysis itself failed): rebuild without the LLM.

        After a quiz submission the grade is already saved, so the student keeps their result either way;
        only the progress summary is missing if even the LLM-free analysis fails.
        """
        current_tracer().mark_last(error.node, "fallback")
        exc = error.error
        logger.warning("analysis fallback", extra={"run_id": state.get("run_id"), "error_type": type(exc).__name__})
        update: dict[str, Any] = {}
        try:
            request = self._performance_request(state).model_copy(update={"generate_insights": False})
            report, _ = self._performance.analyse(request)
        except Exception:
            logger.exception("analysis without insights also failed", extra={"run_id": state.get("run_id")})
            message = "Your progress summary couldn't be updated this time. It will be recalculated next time."
            if state["request_type"] != "submit_quiz":
                info = ErrorInfo(code="analysis_failed", message=message, node=error.node)
                return Command(update={"status": "error", "error": info}, goto="finalize")
            return Command(update={"warnings": [message]}, goto="finalize")
        update["performance"] = report
        if getattr(exc, "code", "").startswith("llm"):
            update["warnings"] = [f"{user_message_for(exc)} Standard insights are shown instead of AI-written ones."]
            update["status"] = "partial"
            update["error"] = ErrorInfo(code=getattr(exc, "code", "internal"), message=user_message_for(exc),
                                        node=error.node, retryable=bool(getattr(exc, "retryable", False)))
        return Command(update=update, goto="finalize")

    def _plan_fallback(self, state: WorkflowState, error: NodeError) -> Command:
        """AI wording failed: rebuild the plan with the standard wording. Any other planner failure is an
        error for a plan request, and only a warning after a quiz submission (the grade is already saved)."""
        exc = error.error
        if getattr(exc, "code", "").startswith("llm"):
            current_tracer().mark_last(error.node, "fallback")
            try:
                update = self._build_plan(state, ai_wording=False)
            except Exception as retry_exc:  # noqa: BLE001 - reported below like any planner failure
                exc = retry_exc
            else:
                message = f"{user_message_for(error.error)} The plan uses the standard wording instead."
                update["warnings"] = [*update["warnings"], message]
                return Command(update=update, goto="finalize")
        else:
            current_tracer().mark_last(error.node, "error")
        logger.warning("planner failed", extra={"run_id": state.get("run_id"), "error_type": type(exc).__name__})
        if state["request_type"] == "submit_quiz":
            message = "Your study plan couldn't be updated after this quiz. Use “Update plan” on the Study plan page."
            return Command(update={"warnings": [message]}, goto="finalize")
        info = ErrorInfo(code=getattr(exc, "code", "internal"), message=user_message_for(exc), node=error.node,
                         retryable=bool(getattr(exc, "retryable", False)))
        return Command(update={"status": "error", "error": info}, goto="finalize")

    # -- helpers ---------------------------------------------------------------------------------
    @staticmethod
    def _performance_request(state: WorkflowState) -> PerformanceRequest:
        """After a quiz submission: statistics and rule-based insights only, so grading never costs a request."""
        if state["request_type"] == "analyse_performance":
            return state["request"]
        return PerformanceRequest(user_id=state["user_id"], course_id=state["course_id"], generate_insights=False)

    @staticmethod
    def _quiz_request(state: WorkflowState, course_topics: list[Topic], payload: GenerateQuizPayload) -> QuizRequest:
        if not course_topics:
            raise InvalidInputError("course has no topics", user_message="Add topics to this course on the Courses "
                                    "page first: every quiz question is tagged with one of them.")
        by_id = {t.topic_id: t for t in course_topics}
        unknown = [t for t in payload.topic_ids if t not in by_id]
        if unknown:
            raise InvalidInputError(f"unknown topics {unknown}",
                                    user_message="One of the selected topics is not in this course.")
        return QuizRequest(user_id=state["user_id"], course_id=state["course_id"],
                           topics=[by_id[t] for t in payload.topic_ids], difficulty=payload.difficulty,
                           question_count=payload.question_count)

    def _retrieve_for_quiz(self, state: WorkflowState) -> dict[str, Any]:
        """Retrieve per topic, then interleave the results so every topic is represented.

        Passages tagged with the topic come first within each topic's list. Topics with no material are
        dropped from the request with a warning; if none has material the run stops with an error.
        """
        request: QuizRequest = state["request"]
        per_topic = max(2, math.ceil(QUIZ_PASSAGES / len(request.topics)))
        found: dict[str, list[RetrievedPassage]] = {}
        for topic in request.topics:
            query = f"{topic.name}: {topic.description}" if topic.description else topic.name
            hits = self._research.retrieve_for_topic(request.user_id, request.course_id, query, per_topic)
            found[topic.topic_id] = sorted(hits, key=lambda p, t=topic.topic_id: t not in p.topic_ids)
        covered = [t for t in request.topics if found[t.topic_id]]
        if not covered:
            raise InvalidInputError("no material for quiz topics", user_message=(
                "No indexed material was found for the selected topics. Upload notes that cover them on the "
                "Documents page, or choose other topics."))
        warnings = [f"No material was found for “{t.name}”, so the quiz covers the other topics."
                    for t in request.topics if not found[t.topic_id]]

        merged: list[RetrievedPassage] = []
        seen: set[str] = set()
        limit = max(QUIZ_MAX_PASSAGES, len(covered))
        for rank in range(per_topic):
            for topic in covered:
                hits = found[topic.topic_id]
                if rank < len(hits) and hits[rank].chunk_id not in seen and len(merged) < limit:
                    seen.add(hits[rank].chunk_id)
                    merged.append(hits[rank])
        passages = [p.model_copy(update={"source_id": f"S{i}"}) for i, p in enumerate(merged, start=1)]
        return {"passages": passages, "covered_topic_ids": [t.topic_id for t in covered],
                "request": request.model_copy(update={"topics": covered}), "warnings": warnings}

    @staticmethod
    def _research_query(state: WorkflowState) -> ResearchQuery:
        req = state["request"]
        return ResearchQuery(user_id=state["user_id"], course_id=state["course_id"], question=req.question,
                             document_ids=req.document_ids, history=req.history,
                             allow_general_knowledge=req.allow_general_knowledge)

    def _persist(self, tracer: Tracer) -> None:
        try:
            self._logs.insert_many(tracer.to_logs(self._settings))
        except Exception:  # tracing must never break the student's request
            logger.exception("failed to persist execution logs", extra={"run_id": tracer.run_id})