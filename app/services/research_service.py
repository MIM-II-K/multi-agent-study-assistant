"""Research Assistant application service: conversations plus questions answered through the Orchestrator."""

from __future__ import annotations

from pydantic import BaseModel

from app.config.settings import Settings
from app.core.clock import Clock
from app.core.errors import InvalidInputError
from app.models.conversation import CitationRef, Conversation, Message
from app.orchestrator.graph import Orchestrator
from app.repositories.conversations import ConversationRepository
from app.repositories.courses import CourseRepository
from app.schemas.research import ChatTurn, ResearchAnswer
from app.schemas.workflow import WorkflowRequest, WorkflowResponse

MAX_QUESTION_CHARS = 2000


class AskResult(BaseModel):
    conversation_id: str
    response: WorkflowResponse

    @property
    def answer(self) -> ResearchAnswer | None:
        return self.response.result


class ResearchService:
    def __init__(self, *, orchestrator: Orchestrator, conversations: ConversationRepository,
                 courses: CourseRepository, settings: Settings, clock: Clock) -> None:
        self._orchestrator = orchestrator
        self._conversations = conversations
        self._courses = courses
        self._settings = settings
        self._clock = clock

    def list_conversations(self, user_id: str, course_id: str) -> list[Conversation]:
        return self._conversations.list_for_course(user_id, course_id)

    def get_conversation(self, user_id: str, conversation_id: str) -> Conversation:
        return self._conversations.get(user_id, conversation_id)

    def ask(self, user_id: str, course_id: str, question: str, *, conversation_id: str | None = None,
            document_ids: list[str] | None = None, allow_general_knowledge: bool = False) -> AskResult:
        question = question.strip()
        if len(question) < 3:
            raise InvalidInputError("question too short", user_message="Please write a longer question.")
        if len(question) > MAX_QUESTION_CHARS:
            raise InvalidInputError("question too long",
                                    user_message=f"Please keep questions under {MAX_QUESTION_CHARS} characters.")
        course = self._courses.get(user_id, course_id)
        if conversation_id:
            conversation = self._conversations.get(user_id, conversation_id)
            if str(conversation.course_id) != str(course.id):
                raise InvalidInputError("conversation belongs to another course",
                                        user_message="That conversation belongs to a different course.")
        else:
            now = self._clock.now()
            title = question if len(question) <= 80 else question[:77].rstrip() + "…"
            conversation = self._conversations.create(Conversation(user_id=course.user_id, course_id=course.id,
                                                                   title=title, created_at=now, updated_at=now))

        turns = self._settings.research_history_turns
        history = [ChatTurn(role=m.role, content=m.content) for m in conversation.messages[-turns:]] if turns else []
        response = self._orchestrator.run(WorkflowRequest(
            request_type="ask_question", user_id=user_id, course_id=course_id,
            payload={"question": question, "document_ids": document_ids, "history": [h.model_dump() for h in history],
                     "allow_general_knowledge": allow_general_knowledge}))

        cid = str(conversation.id)
        self._conversations.append(user_id, cid, Message(role="user", content=question, at=self._clock.now()))
        self._conversations.append(user_id, cid, self._assistant_message(response))
        return AskResult(conversation_id=cid, response=response)

    def _assistant_message(self, response: WorkflowResponse) -> Message:
        answer = response.result
        if answer is None:
            message = response.error.message if response.error else "Something went wrong. Please try again."
            return Message(role="assistant", content=message, run_id=response.run_id, answer_status="error",
                           at=self._clock.now())
        by_source = {p.source_id: p for p in answer.passages}
        citations = [CitationRef(chunk_id=c.chunk_id, document_id=c.document_id, page_start=c.page_start,
                                 page_end=c.page_end, source_id=c.source_id, document_name=c.document_name,
                                 excerpt=by_source[c.source_id].text[:600] if c.source_id in by_source else None)
                     for c in answer.citations]
        return Message(role="assistant", content=answer.answer[:20000], citations=citations, run_id=response.run_id,
                       answer_status=answer.status, at=self._clock.now())