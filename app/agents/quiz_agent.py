"""Quiz Agent: generate validated multiple-choice quizzes from retrieved passages, and grade attempts in code.

Generation
- One LLM call writes the questions (structured output, one repair round-trip).
- Each question is checked: a topic id from the request, a real stem, exactly four distinct options with
  no "all/none of the above", one correct letter, an explanation, and at least one source id that was
  actually provided. Its fingerprint (normalised stem + correct answer) must be new for this student.
- Failing questions are dropped. If too few remain, ONE more call asks for the shortfall. A remaining
  shortfall is reported as a warning; questions are never padded.
- Options are shuffled with a seed taken from the fingerprint, so correct answers are spread over A-D
  instead of clustering where the model tends to put them, and the order is reproducible.

Grading is pure code: no LLM call, so it is instant, free and cannot be talked into a wrong score.
"""

from __future__ import annotations

import hashlib
import logging
import random
import re

from app.agents.prompts import quiz as prompts
from app.config.settings import Settings
from app.core.clock import Clock
from app.core.errors import ConflictError, InvalidInputError
from app.llm.base import ChatMessage, LLMClient, LLMRequest
from app.llm.errors import LLMError, LLMInvalidOutput
from app.llm.structured import complete_structured
from app.models.attempt import QuestionResponse, QuizAttempt, Score, TopicScore
from app.models.quiz import OPTION_KEYS, GenerationInfo, Option, Question, Quiz
from app.repositories.documents import ChunkRepository, DocumentRepository
from app.repositories.quizzes import QuizAttemptRepository, QuizRepository
from app.schemas.documents import RetrievedPassage
from app.schemas.quiz import (
    GradingResult,
    QuestionDraft,
    QuestionFeedback,
    QuizDraft,
    QuizRequest,
    QuizSource,
    QuizView,
    SubmitQuizPayload,
)

logger = logging.getLogger(__name__)

AVOID_RECENT_QUIZZES = 10
AVOID_MAX_STEMS = 40
_COMBINED_OPTION = re.compile(r"\b(all|none|both|neither) of (the )?(above|these|them|those)\b", re.I)
_LETTER_COMBINATION = re.compile(r"^\s*(both\s+)?[A-D]\s*(,\s*[A-D]\s*)*(and|&)\s*[A-D]\s*\.?$")
_LETTER_PREFIX = re.compile(r"^\s*(?:\(?[A-Da-d][).:]|[A-Da-d]\s*-)\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _normalise(text: str) -> str:
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def fingerprint(stem: str, correct_text: str) -> str:
    return hashlib.sha256(f"{_normalise(stem)}|{_normalise(correct_text)}".encode()).hexdigest()[:32]


def max_tokens_for(count: int) -> int:
    """Output budget: room for thinking plus ~450 tokens per question, capped."""
    return min(8000, 1000 + 450 * count)


class QuizAgent:
    name = "quiz"

    def __init__(self, *, quizzes: QuizRepository, attempts: QuizAttemptRepository, chunks: ChunkRepository,
                 documents: DocumentRepository, llm: LLMClient, settings: Settings, clock: Clock) -> None:
        self._quizzes = quizzes
        self._attempts = attempts
        self._chunks = chunks
        self._documents = documents
        self._llm = llm
        self._settings = settings
        self._clock = clock

    # == generation ==============================================================================
    def generate(self, request: QuizRequest, passages: list[RetrievedPassage]) -> QuizView:
        warnings: list[str] = []
        if not passages:
            raise InvalidInputError("no passages", user_message="No indexed material was found for the selected "
                                                                "topics.")
        seen = self._quizzes.recent_fingerprints(request.user_id, request.course_id)
        avoid = [q.stem for view in self._quizzes.list_for_course(request.user_id, request.course_id,
                                                                  limit=AVOID_RECENT_QUIZZES)
                 for q in view.questions][:AVOID_MAX_STEMS]

        accepted: list[Question] = []
        dropped: dict[str, int] = {}
        drafts = self._ask(request, passages, request.question_count, avoid)  # errors here go to the graph
        self._accept(drafts, request, passages, seen, accepted, dropped)

        shortfall = request.question_count - len(accepted)
        if shortfall > 0:
            try:
                more = self._ask(request, passages, shortfall, avoid + [q.stem for q in accepted])
            except LLMError as exc:  # the first batch is still usable
                logger.warning("quiz regeneration failed", extra={"error_type": type(exc).__name__})
            else:
                self._accept(more, request, passages, seen, accepted, dropped)

        if dropped:
            logger.info("quiz questions dropped", extra={"reasons": dropped})
        if not accepted:
            raise LLMInvalidOutput(f"no valid questions (dropped: {dropped})", user_message=(
                "I couldn't write quiz questions that pass the quality checks from your notes on these topics. "
                "Try again, or choose different topics."))
        if len(accepted) < request.question_count:
            warnings.append(f"Only {len(accepted)} of {request.question_count} questions passed the quality "
                            "checks, so the quiz is shorter than requested.")

        quiz = Quiz(user_id=request.user_id, course_id=request.course_id,
                    topic_ids=sorted({q.topic_id for q in accepted}), difficulty=request.difficulty,
                    questions=accepted,
                    generation=GenerationInfo(provider=self._llm.provider, model=self._llm.model,
                                              prompt_version=prompts.PROMPT_VERSION),
                    created_at=self._clock.now())
        self._quizzes.create(quiz)
        view = self._quizzes.get_view(request.user_id, quiz.id)  # built from the key-free projection
        return view.model_copy(update={"warnings": warnings})

    def _ask(self, request: QuizRequest, passages: list[RetrievedPassage], count: int,
             avoid: list[str]) -> list[QuestionDraft]:
        llm_request = LLMRequest(
            system=prompts.SYSTEM,
            messages=[ChatMessage(role="user", content=prompts.build_user_message(
                topics=request.topics, difficulty=request.difficulty, count=count, passages=passages, avoid=avoid))],
            temperature=0.4, max_tokens=max_tokens_for(count), purpose="quiz.generate")
        draft, _ = complete_structured(self._llm, llm_request, QuizDraft)
        return draft.questions

    def _accept(self, drafts: list[QuestionDraft], request: QuizRequest, passages: list[RetrievedPassage],
                seen: set[str], accepted: list[Question], dropped: dict[str, int]) -> None:
        by_source = {p.source_id: p for p in passages}
        topic_ids = {t.topic_id for t in request.topics}
        for draft in drafts:
            if len(accepted) >= request.question_count:
                return
            question, reason = self._check(draft, request, by_source, topic_ids, len(accepted) + 1)
            if question is not None and question.fingerprint in seen:
                question, reason = None, "repeated"
            if question is None:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            seen.add(question.fingerprint)
            accepted.append(question)

    @staticmethod
    def _check(draft: QuestionDraft, request: QuizRequest, by_source: dict[str, RetrievedPassage],
               topic_ids: set[str], number: int) -> tuple[Question | None, str]:
        topic_id = draft.topic_id.strip().lower()
        if topic_id not in topic_ids:
            return None, "unknown_topic"
        stem = " ".join(draft.stem.split())
        if not 5 <= len(stem) <= 1500:
            return None, "bad_stem"
        options = [_LETTER_PREFIX.sub("", " ".join(o.split())) for o in draft.options]
        if len(options) != 4 or any(not o or len(o) > 500 for o in options):
            return None, "bad_options"
        if len({_normalise(o) for o in options}) != 4:
            return None, "duplicate_options"
        if any(_COMBINED_OPTION.search(o) or _LETTER_COMBINATION.match(o) for o in options):
            return None, "combined_option"
        letter = draft.correct_option.strip().upper()[:1]
        if letter not in OPTION_KEYS:
            return None, "bad_key"
        explanation = draft.explanation.strip()
        if not explanation:
            return None, "no_explanation"
        sources = [s.strip().upper() for s in draft.source_ids]
        source_chunks = list(dict.fromkeys(by_source[s].chunk_id for s in sources if s in by_source))
        if not source_chunks:
            return None, "no_valid_source"

        if request.difficulty == "mixed":
            difficulty = draft.difficulty.strip().lower()
            difficulty = difficulty if difficulty in ("easy", "medium", "hard") else "medium"
        else:
            difficulty = request.difficulty

        correct_index = OPTION_KEYS.index(letter)  # type: ignore[arg-type]
        fp = fingerprint(stem, options[correct_index])
        rationales = [r.strip()[:600] for r in draft.option_rationales] if len(draft.option_rationales) == 4 else []
        order = list(range(4))
        # Seeded shuffle for answer-position balance, not security. New position i shows original option order[i].
        random.Random(int(fp[:12], 16)).shuffle(order)  # noqa: S311
        keys = OPTION_KEYS
        question = Question(
            question_id=f"q{number}", topic_id=topic_id, difficulty=difficulty, stem=stem,
            options=[Option(key=keys[i], text=options[src]) for i, src in enumerate(order)],
            correct_key=keys[order.index(correct_index)], explanation=explanation[:2000],
            option_rationales={keys[i]: rationales[src] for i, src in enumerate(order)
                               if rationales and rationales[src]},
            source_chunk_ids=source_chunks, fingerprint=fp)
        return question, "ok"

    # == grading =================================================================================
    def grade(self, user_id: str, submission: SubmitQuizPayload) -> GradingResult:
        quiz = self._quizzes.get_with_answers(user_id, submission.quiz_id)  # NotFound for other students
        question_ids = {q.question_id for q in quiz.questions}
        unknown = set(submission.answers) - question_ids
        if unknown:
            raise InvalidInputError(f"unknown question ids {sorted(unknown)}",
                                    user_message="The answers don't match this quiz. Please reload it and try again.")
        expected = self._attempts.next_attempt_no(user_id, quiz.id)
        if submission.attempt_no != expected:
            raise ConflictError(f"attempt {submission.attempt_no} submitted, next is {expected}",
                                user_message="This attempt has already been submitted.")

        now = self._clock.now()
        # Client clocks can be off: keep started_at within [quiz creation, now].
        started_at = min(max(submission.started_at, quiz.created_at), now)
        responses = []
        for q in quiz.questions:
            selected = submission.answers.get(q.question_id)
            responses.append(QuestionResponse(question_id=q.question_id, topic_id=q.topic_id, difficulty=q.difficulty,
                                              selected_key=selected, correct_key=q.correct_key,
                                              is_correct=selected == q.correct_key))
        correct = sum(r.is_correct for r in responses)
        attempt = QuizAttempt(user_id=quiz.user_id, course_id=quiz.course_id, quiz_id=quiz.id, attempt_no=expected,
                              started_at=started_at, submitted_at=now, responses=responses,
                              score=Score(correct=correct, total=len(responses),
                                          percent=round(100 * correct / len(responses), 1)),
                              by_topic=_by_topic(responses))
        self._attempts.insert(attempt)  # the unique (quiz_id, attempt_no) index rejects a concurrent duplicate
        if quiz.status == "ready":
            self._quizzes.set_status(user_id, quiz.id, "submitted")
        logger.info("quiz graded", extra={"user_id": user_id, "quiz_id": str(quiz.id), "attempt_no": expected,
                                          "percent": attempt.score.percent})
        return self._result(user_id, quiz, attempt)

    def result_for_attempt(self, user_id: str, attempt_id: str) -> GradingResult:
        """Rebuild the feedback for a past attempt (read-only; used by the quiz history)."""
        attempt = self._attempts.get(user_id, attempt_id)
        quiz = self._quizzes.get_with_answers(user_id, attempt.quiz_id)
        return self._result(user_id, quiz, attempt)

    def _result(self, user_id: str, quiz: Quiz, attempt: QuizAttempt) -> GradingResult:
        chunk_ids = list(dict.fromkeys(str(c) for q in quiz.questions for c in q.source_chunk_ids))
        chunks = self._chunks.get_many(user_id, chunk_ids)
        documents = self._documents.get_many(user_id, list({str(c.document_id) for c in chunks.values()}))
        by_id = {q.question_id: q for q in quiz.questions}
        feedback = []
        for r in attempt.responses:
            q = by_id[r.question_id]
            sources = []
            for cid in q.source_chunk_ids:
                chunk = chunks.get(str(cid))
                document = documents.get(str(chunk.document_id)) if chunk else None
                if chunk is None or document is None:  # the document was deleted since the quiz was made
                    continue
                sources.append(QuizSource(document_id=str(document.id), document_name=document.original_filename,
                                          page_start=chunk.page_start, page_end=chunk.page_end,
                                          excerpt=chunk.text[:600]))
            feedback.append(QuestionFeedback(
                question_id=q.question_id, topic_id=q.topic_id, difficulty=q.difficulty, stem=q.stem,
                options=q.options, selected_key=r.selected_key, correct_key=q.correct_key, is_correct=r.is_correct,
                explanation=q.explanation,
                selected_rationale=q.option_rationales.get(r.selected_key) if r.selected_key else None,
                sources=sources))
        return GradingResult(attempt_id=str(attempt.id), quiz_id=str(quiz.id), attempt_no=attempt.attempt_no,
                             correct=attempt.score.correct, total=attempt.score.total, percent=attempt.score.percent,
                             skipped=sum(r.selected_key is None for r in attempt.responses), by_topic=attempt.by_topic,
                             feedback=feedback, submitted_at=attempt.submitted_at)


def _by_topic(responses: list[QuestionResponse]) -> list[TopicScore]:
    totals: dict[str, list[int]] = {}
    for r in responses:  # dicts keep insertion order: topics appear in question order
        entry = totals.setdefault(r.topic_id, [0, 0])
        entry[0] += r.is_correct
        entry[1] += 1
    return [TopicScore(topic_id=t, correct=c, total=n) for t, (c, n) in totals.items()]