"""Conversations: persistence, history passed to the agent, course checks; plus the RAG evaluation helper."""

from __future__ import annotations

from pathlib import Path

import pytest
from bson import ObjectId

from app.container import AppContainer
from app.core.errors import InvalidInputError, NotFoundError
from app.llm.errors import LLMTimeout
from app.llm.fake import FakeLLM
from app.models.course import Course
from app.schemas.course import CourseInput
from app.schemas.research import ResearchDraft
from app.services.evaluation import EvalItem, evaluate, load_items

GOOD = ResearchDraft(status="grounded", answer="BFS uses a queue [S1].", cited_source_ids=["S1"])
EXAMPLE = Path(__file__).resolve().parents[2] / "scripts" / "eval_example.jsonl"


def test_conversation_is_created_and_persisted(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                               indexed_course: Course) -> None:
    fake_llm.queue(GOOD)
    result = container.research.ask(uid, str(indexed_course.id), "  Which traversal uses a queue?  ")
    conv = container.research.get_conversation(uid, result.conversation_id)
    assert conv.title == "Which traversal uses a queue?"
    user, assistant = conv.messages
    assert (user.role, user.content) == ("user", "Which traversal uses a queue?")
    assert assistant.answer_status == "grounded" and assistant.run_id == result.response.run_id
    cite = assistant.citations[0]
    assert (cite.source_id, cite.document_name, cite.page_start) == ("S1", "lecture4.pdf", 1)
    assert "queue" in cite.excerpt
    assert [c.title for c in container.research.list_conversations(uid, str(indexed_course.id))] == [conv.title]


def test_follow_up_sends_history(container: AppContainer, fake_llm: FakeLLM, uid: str, indexed_course: Course) -> None:
    fake_llm.queue(GOOD, ResearchDraft(status="grounded", answer="DFS uses a stack [S1].", cited_source_ids=["S1"]))
    first = container.research.ask(uid, str(indexed_course.id), "Which traversal uses a queue?")
    container.research.ask(uid, str(indexed_course.id),
                           "Which traversal uses a stack, explicitly or through recursion?",
                           conversation_id=first.conversation_id)
    prompt = fake_llm.requests[1].messages[0].content
    assert "Student: Which traversal uses a queue?" in prompt and "Assistant: BFS uses a queue [S1]." in prompt
    assert len(container.research.get_conversation(uid, first.conversation_id).messages) == 4


def test_failures_are_recorded_in_the_conversation(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                   indexed_course: Course) -> None:
    fake_llm.queue(*[LLMTimeout("slow")] * container.settings.llm_max_attempts)
    result = container.research.ask(uid, str(indexed_course.id), "Which traversal uses a queue?")
    assistant = container.research.get_conversation(uid, result.conversation_id).messages[-1]
    assert assistant.answer_status == "not_found" and "most relevant passages" in assistant.content


def test_conversation_checks(container: AppContainer, fake_llm: FakeLLM, uid: str, indexed_course: Course) -> None:
    fake_llm.queue(GOOD)
    first = container.research.ask(uid, str(indexed_course.id), "Which traversal uses a queue?")
    other_course = container.courses.create(uid, CourseInput(name="Databases"))
    with pytest.raises(InvalidInputError, match="another course"):
        container.research.ask(uid, str(other_course.id), "What is a join?", conversation_id=first.conversation_id)
    with pytest.raises(NotFoundError):
        container.research.ask(str(ObjectId()), str(indexed_course.id), "Which traversal uses a queue?")
    with pytest.raises(NotFoundError):
        container.research.get_conversation(str(ObjectId()), first.conversation_id)
    with pytest.raises(InvalidInputError):
        container.research.ask(uid, str(indexed_course.id), "hi")


class TestEvaluation:
    def test_example_dataset_on_fixture_lecture(self, container: AppContainer, uid: str,
                                                indexed_course: Course) -> None:
        items = load_items(EXAMPLE)
        report = evaluate(container.retrieval, uid, str(indexed_course.id), items, k=6)
        assert (report.answerable, report.unanswerable) == (6, 2)
        assert report.hit_rate >= 0.8 and report.not_found_rate == 1.0
        assert "hit rate@6" in report.summary()

    def test_with_answers(self, container: AppContainer, fake_llm: FakeLLM, uid: str, indexed_course: Course) -> None:
        items = [EvalItem(question="Which graph traversal uses a queue?",
                          expected=[{"document": "lecture4.pdf", "page": 1}]),
                 EvalItem(question="Who won the 2018 football World Cup?", unanswerable=True)]
        fake_llm.queue(GOOD)
        report = evaluate(container.retrieval, uid, str(indexed_course.id), items, k=6,
                          research=container.research_agent)
        assert report.grounded_rate == 1.0 and report.abstention_rate == 1.0

    def test_dataset_validation(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"question": "q", "expected": [], "unanswerable": false}\n')
        with pytest.raises(ValueError, match="bad.jsonl:1"):
            load_items(bad)