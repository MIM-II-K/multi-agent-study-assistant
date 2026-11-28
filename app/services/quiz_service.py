"""Quiz Centre application service.

Generating and submitting run through the Orchestrator (they are agent work and are traced). Reading a
quiz, the history and the feedback for a past attempt are plain reads.
"""

from __future__ import annotations

from datetime import datetime

from app.agents.quiz_agent import QuizAgent
from app.core.clock import Clock
from app.models.quiz import OptionKey, QuizDifficulty
from app.orchestrator.graph import Orchestrator
from app.repositories.courses import CourseRepository
from app.repositories.quizzes import QuizAttemptRepository, QuizRepository
from app.schemas.quiz import AttemptSummary, GradingResult, QuizHistoryItem, QuizView
from app.schemas.workflow import WorkflowRequest, WorkflowResponse


class QuizService:
    def __init__(self, *, orchestrator: Orchestrator, agent: QuizAgent, quizzes: QuizRepository,
                 attempts: QuizAttemptRepository, courses: CourseRepository, clock: Clock) -> None:
        self._orchestrator = orchestrator
        self._agent = agent
        self._quizzes = quizzes
        self._attempts = attempts
        self._courses = courses
        self._clock = clock

    def generate(self, user_id: str, course_id: str, *, topic_ids: list[str], difficulty: QuizDifficulty = "medium",
                 question_count: int = 5) -> WorkflowResponse:
        return self._orchestrator.run(WorkflowRequest(
            request_type="generate_quiz", user_id=user_id, course_id=course_id,
            payload={"topic_ids": topic_ids, "difficulty": difficulty, "question_count": question_count}))

    def submit(self, user_id: str, quiz_id: str, answers: dict[str, OptionKey | None], *, started_at: datetime,
               attempt_no: int) -> WorkflowResponse:
        quiz = self._quizzes.get_view(user_id, quiz_id)  # ownership check before anything runs
        return self._orchestrator.run(WorkflowRequest(
            request_type="submit_quiz", user_id=user_id, course_id=quiz.course_id,
            payload={"quiz_id": quiz_id, "answers": answers, "started_at": started_at, "attempt_no": attempt_no}))

    def get_quiz(self, user_id: str, quiz_id: str) -> QuizView:
        return self._quizzes.get_view(user_id, quiz_id)

    def next_attempt_no(self, user_id: str, quiz_id: str) -> int:
        return self._attempts.next_attempt_no(user_id, quiz_id)

    def result(self, user_id: str, attempt_id: str) -> GradingResult:
        return self._agent.result_for_attempt(user_id, attempt_id)

    def history(self, user_id: str, course_id: str, *, limit: int = 30) -> list[QuizHistoryItem]:
        self._courses.get(user_id, course_id)  # ownership check
        attempts: dict[str, list[AttemptSummary]] = {}
        for a in self._attempts.list_for_course(user_id, course_id):  # oldest first
            attempts.setdefault(str(a.quiz_id), []).append(AttemptSummary(
                attempt_id=str(a.id), attempt_no=a.attempt_no, correct=a.score.correct, total=a.score.total,
                percent=a.score.percent, submitted_at=a.submitted_at))
        return [QuizHistoryItem(quiz=q, attempts=attempts.get(q.quiz_id, []))
                for q in self._quizzes.list_for_course(user_id, course_id, limit=limit)]