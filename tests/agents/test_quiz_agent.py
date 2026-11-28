"""Quiz Agent: generation checks, dedupe, regeneration, shuffling, the key-free view, and code-only grading."""

from __future__ import annotations

from datetime import timedelta

import pytest
from bson import ObjectId

from app.agents.quiz_agent import fingerprint, max_tokens_for
from app.container import AppContainer
from app.llm.fake import FakeLLM
from app.models.course import Course
from app.models.quiz import OPTION_KEYS
from app.schemas.quiz import GradingResult, QuestionDraft, QuizDraft, QuizView

QUEUE_OPTIONS = ("A queue", "A stack", "A binary heap", "A hash table")


def draft(stem: str = "Which data structure does breadth-first search use to order its visits?",
          options: tuple[str, ...] = QUEUE_OPTIONS, correct: str = "A", topic: str = "bfs",
          sources: tuple[str, ...] = ("S1",), explanation: str = "BFS enqueues neighbours [S1].",
          **extra: object) -> QuestionDraft:
    return QuestionDraft(topic_id=topic, stem=stem, options=list(options), correct_option=correct,
                         explanation=explanation, source_ids=list(sources), **extra)  # type: ignore[arg-type]


def good(n: int, topic: str = "bfs") -> QuestionDraft:
    return draft(stem=f"Question number {n}: what does the lecture say about traversal step {n}?",
                 options=(f"Answer {n}", f"Wrong {n}a", f"Wrong {n}b", f"Wrong {n}c"), topic=topic)


def generate(c: AppContainer, uid: str, course: Course, count: int, **kw: object):  # noqa: ANN201
    return c.quiz.generate(uid, str(course.id), topic_ids=kw.pop("topic_ids", ["bfs", "dynamic-programming"]),  # type: ignore[arg-type]
                           question_count=count, **kw)  # type: ignore[arg-type]


def stored(c: AppContainer, uid: str, quiz_id: str):  # noqa: ANN201
    return c.repos.quizzes.get_with_answers(uid, quiz_id)


class TestGeneration:
    def test_valid_quiz_and_the_view_has_no_answer_key(self, container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                       indexed_course: Course) -> None:
        fake_llm.queue(QuizDraft(questions=[draft(), good(2, "dynamic-programming")]))
        response = generate(container, uid, indexed_course, 2)
        assert response.status == "ok" and isinstance(response.result, QuizView)
        view = response.result
        assert len(view.questions) == 2 and view.warnings == [] and view.created_at is not None
        dumped = view.model_dump_json()
        for secret in ("correct_key", "explanation", "fingerprint", "rationale", "source_chunk_ids"):
            assert secret not in dumped
        quiz = stored(container, uid, view.quiz_id)
        q1 = quiz.questions[0]
        assert next(o.text for o in q1.options if o.key == q1.correct_key) == "A queue"
        assert q1.source_chunk_ids and q1.fingerprint == fingerprint(q1.stem, "A queue")
        assert quiz.topic_ids == ["bfs", "dynamic-programming"] and quiz.generation.provider == "fake"
        assert len(fake_llm.requests) == 1  # one request for the whole quiz
        assert fake_llm.requests[0].max_tokens == max_tokens_for(2)

    def test_invalid_questions_are_dropped_then_regenerated_once(self, container: AppContainer, fake_llm: FakeLLM,
                                                                 uid: str, indexed_course: Course) -> None:
        bad = [
            draft(topic="graphs"),                                               # not a requested topic
            draft(options=("A queue", "A stack", "A heap")),                     # three options
            draft(options=("A queue", "A stack", "a queue", "A heap")),          # duplicate options
            draft(options=("A queue", "A stack", "A heap", "All of the above")),  # combined option
            draft(options=("A queue", "A stack", "A heap", "A and B")),          # combined by letter
            draft(correct="E"),                                                  # no such option
            draft(sources=("S9",)),                                              # source not provided
            draft(explanation="  "),                                             # no explanation
            draft(stem="Why?"),                                                  # too short
        ]
        fake_llm.queue(QuizDraft(questions=[*bad, good(1)]), QuizDraft(questions=[good(2)]))
        view = generate(container, uid, indexed_course, 2).result
        assert [q.stem[:17] for q in view.questions] == ["Question number 1", "Question number 2"]
        assert view.warnings == [] and len(fake_llm.requests) == 2
        assert "Write 1 multiple-choice question." in fake_llm.requests[1].messages[0].content

    def test_shortfall_is_reported_not_padded(self, container: AppContainer, fake_llm: FakeLLM, uid: str,
                                              indexed_course: Course) -> None:
        fake_llm.queue(QuizDraft(questions=[good(1)]), QuizDraft(questions=[draft(topic="nope")]))
        response = generate(container, uid, indexed_course, 3)
        assert response.status == "ok" and len(response.result.questions) == 1
        assert "Only 1 of 3 questions passed the quality checks" in response.result.warnings[0]
        assert response.warnings == response.result.warnings

    def test_nothing_valid_is_an_error_and_nothing_is_saved(self, container: AppContainer, fake_llm: FakeLLM,
                                                            uid: str, indexed_course: Course) -> None:
        fake_llm.queue(QuizDraft(questions=[draft(correct="Z")]), QuizDraft(questions=[]))
        response = generate(container, uid, indexed_course, 2)
        assert response.status == "error" and response.error.code == "llm_invalid_output"
        assert "quality checks" in response.error.message
        assert container.quiz.history(uid, str(indexed_course.id)) == []

    def test_no_repeated_fingerprints_across_three_runs(self, container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                        indexed_course: Course) -> None:
        # The model keeps offering question 1 again; it is rejected every time after the first quiz.
        fake_llm.queue(QuizDraft(questions=[good(1), good(2)]),
                       QuizDraft(questions=[good(1), good(3)]), QuizDraft(questions=[good(4)]),
                       QuizDraft(questions=[good(2), good(5), good(6)]))
        quiz_ids = [generate(container, uid, indexed_course, 2).result.quiz_id for _ in range(3)]
        fingerprints = [q.fingerprint for qid in quiz_ids for q in stored(container, uid, qid).questions]
        assert len(fingerprints) == 6 and len(set(fingerprints)) == 6
        assert "Avoid these questions" in fake_llm.requests[1].messages[0].content
        assert "Question number 1" in fake_llm.requests[1].messages[0].content

    def test_options_are_shuffled_so_keys_spread(self, container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                 indexed_course: Course) -> None:
        fake_llm.queue(QuizDraft(questions=[good(n) for n in range(1, 9)]))  # the model always puts it at A
        quiz = stored(container, uid, generate(container, uid, indexed_course, 8).result.quiz_id)
        keys = [q.correct_key for q in quiz.questions]
        assert len(set(keys)) >= 3
        for n, q in enumerate(quiz.questions, start=1):
            assert next(o.text for o in q.options if o.key == q.correct_key) == f"Answer {n}"
            assert [o.key for o in q.options] == list(OPTION_KEYS)

    def test_rationales_follow_the_shuffle_and_prefixes_are_stripped(self, container: AppContainer,
                                                                     fake_llm: FakeLLM, uid: str,
                                                                     indexed_course: Course) -> None:
        fake_llm.queue(QuizDraft(questions=[draft(options=("A) A queue", "B. A stack", "(C) A heap", "D: A trie"),
                                                  option_rationales=["right", "stack is DFS", "heap", "trie"])]))
        q = stored(container, uid, generate(container, uid, indexed_course, 1).result.quiz_id).questions[0]
        texts = {o.key: o.text for o in q.options}
        assert sorted(texts.values()) == ["A heap", "A queue", "A stack", "A trie"]
        assert q.option_rationales[q.correct_key] == "right"
        stack_key = next(k for k, t in texts.items() if t == "A stack")
        assert q.option_rationales[stack_key] == "stack is DFS"

    @pytest.mark.parametrize("difficulty, expected", [("hard", "hard"), ("mixed", "easy")])
    def test_difficulty(self, container: AppContainer, fake_llm: FakeLLM, uid: str, indexed_course: Course,
                        difficulty: str, expected: str) -> None:
        fake_llm.queue(QuizDraft(questions=[draft(difficulty="easy")]))
        view = generate(container, uid, indexed_course, 1, difficulty=difficulty).result
        assert view.questions[0].difficulty == expected and view.difficulty == difficulty


class TestGrading:
    def _quiz(self, c: AppContainer, fake_llm: FakeLLM, uid: str, course: Course) -> QuizView:
        fake_llm.queue(QuizDraft(questions=[good(1), good(2, "dynamic-programming"), good(3), good(4)]))
        return generate(c, uid, course, 4).result

    def test_hand_checked_attempt(self, container: AppContainer, fake_llm: FakeLLM, uid: str,
                                  indexed_course: Course) -> None:
        view = self._quiz(container, fake_llm, uid, indexed_course)
        quiz = stored(container, uid, view.quiz_id)
        key = {q.question_id: q.correct_key for q in quiz.questions}
        wrong = {qid: next(k for k in OPTION_KEYS if k != v) for qid, v in key.items()}
        answers = {"q1": key["q1"], "q2": wrong["q2"], "q3": None, "q4": key["q4"]}
        requests_before = len(fake_llm.requests)
        response = container.quiz.submit(uid, view.quiz_id, answers, started_at=container.clock.now(), attempt_no=1)
        result = response.result
        assert response.status == "ok" and isinstance(result, GradingResult)
        # Hand check: q1 right, q2 wrong, q3 skipped, q4 right -> 2/4 = 50%.
        # By topic: bfs = q1, q3, q4 -> 2/3; dynamic-programming = q2 -> 0/1.
        assert (result.correct, result.total, result.percent, result.skipped) == (2, 4, 50.0, 1)
        assert [(t.topic_id, t.correct, t.total) for t in result.by_topic] == [("bfs", 2, 3),
                                                                               ("dynamic-programming", 0, 1)]
        assert [f.is_correct for f in result.feedback] == [True, False, False, True]
        assert result.feedback[2].selected_key is None and result.feedback[2].selected_rationale is None
        assert len(fake_llm.requests) == requests_before  # grading never calls the LLM
        src = result.feedback[0].sources[0]
        assert src.document_name == "lecture4.pdf" and src.pages_label.startswith("p.") and src.excerpt
        assert container.quiz.result(uid, result.attempt_id) == result  # the history view rebuilds the same feedback

    def test_attempt_numbers_guard_double_submits_and_allow_retakes(self, container: AppContainer, fake_llm: FakeLLM,
                                                                    uid: str, indexed_course: Course) -> None:
        view = self._quiz(container, fake_llm, uid, indexed_course)
        now = container.clock.now()
        assert container.quiz.submit(uid, view.quiz_id, {}, started_at=now, attempt_no=1).status == "ok"
        again = container.quiz.submit(uid, view.quiz_id, {}, started_at=now, attempt_no=1)
        assert again.status == "error" and again.error.code == "conflict"
        assert again.error.message == "This attempt has already been submitted."
        assert container.quiz.next_attempt_no(uid, view.quiz_id) == 2
        retake = container.quiz.submit(uid, view.quiz_id, {"q1": "A"}, started_at=now, attempt_no=2)
        assert retake.status == "ok" and retake.result.attempt_no == 2
        assert container.quiz.get_quiz(uid, view.quiz_id).status == "submitted"
        history = container.quiz.history(uid, str(indexed_course.id))
        assert [a.attempt_no for a in history[0].attempts] == [1, 2] and history[0].latest.attempt_no == 2

    def test_unknown_question_ids_are_rejected(self, container: AppContainer, fake_llm: FakeLLM, uid: str,
                                               indexed_course: Course) -> None:
        view = self._quiz(container, fake_llm, uid, indexed_course)
        response = container.quiz.submit(uid, view.quiz_id, {"q99": "A"}, started_at=container.clock.now(),
                                         attempt_no=1)
        assert response.status == "error" and response.error.code == "invalid_input"

    def test_start_time_is_clamped(self, container: AppContainer, fake_llm: FakeLLM, uid: str,
                                   indexed_course: Course) -> None:
        view = self._quiz(container, fake_llm, uid, indexed_course)
        future = container.clock.now() + timedelta(hours=2)
        result = container.quiz.submit(uid, view.quiz_id, {}, started_at=future, attempt_no=1).result
        attempt = container.repos.attempts.get(uid, result.attempt_id)
        assert attempt.started_at == attempt.submitted_at == container.clock.now()

    def test_sources_of_deleted_documents_are_omitted(self, container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                      indexed_course: Course) -> None:
        view = self._quiz(container, fake_llm, uid, indexed_course)
        for document in container.documents.list(uid, str(indexed_course.id)):
            container.documents.delete(uid, str(document.id))
        result = container.quiz.submit(uid, view.quiz_id, {}, started_at=container.clock.now(), attempt_no=1).result
        assert result.total == 4 and all(f.sources == [] for f in result.feedback)


def test_another_student_cannot_see_take_or_review_a_quiz(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                          indexed_course: Course) -> None:
    from app.core.errors import NotFoundError

    fake_llm.queue(QuizDraft(questions=[good(1)]))
    view = generate(container, uid, indexed_course, 1).result
    result = container.quiz.submit(uid, view.quiz_id, {}, started_at=container.clock.now(), attempt_no=1).result
    other = str(ObjectId())
    with pytest.raises(NotFoundError):
        container.quiz.get_quiz(other, view.quiz_id)
    with pytest.raises(NotFoundError):
        container.quiz.submit(other, view.quiz_id, {}, started_at=container.clock.now(), attempt_no=2)
    with pytest.raises(NotFoundError):
        container.quiz.result(other, result.attempt_id)
    with pytest.raises(NotFoundError):
        container.quiz.history(other, str(indexed_course.id))
    source_ids = [str(c) for c in stored(container, uid, view.quiz_id).questions[0].source_chunk_ids]
    assert container.repos.chunks.get_many(other, source_ids) == {}