"""Research Agent: retrieve passages, then write a grounded answer with validated citations.

The agent never trusts the model's citations: markers that point at sources it was not given are
removed, and an answer that claims to be grounded but cites nothing is downgraded to `not_found`.
When retrieval finds nothing relevant, the LLM is not called at all (unless the student explicitly asked
for a clearly labelled general-knowledge answer).
"""

from __future__ import annotations

import logging
import re

from app.agents.prompts import research as prompts
from app.config.settings import Settings
from app.llm.base import ChatMessage, LLMClient, LLMRequest
from app.llm.structured import complete_structured
from app.schemas.documents import RetrievedPassage
from app.schemas.research import Citation, GeneralKnowledgeDraft, ResearchAnswer, ResearchDraft, ResearchQuery
from app.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = ("I couldn't find this in your materials for this course. Try rephrasing the question, "
                     "check that the right documents are uploaded, or turn on general knowledge for an answer "
                     "that is not based on your notes.")
NO_CITATION_MESSAGE = ("I found related passages, but I couldn't produce an answer that is clearly supported by "
                       "them. Have a look at the sources below.")
_MARKER = re.compile(r"\[(S\d+)\]")
_FOLLOW_UP_MAX_WORDS = 8


class ResearchAgent:
    name = "research"

    def __init__(self, retrieval: RetrievalService, llm: LLMClient, settings: Settings) -> None:
        self._retrieval = retrieval
        self._llm = llm
        self._settings = settings

    # -- retrieval -------------------------------------------------------------------------------
    def retrieval_query(self, query: ResearchQuery) -> str:
        """Short follow-ups ("and for DFS?") are searched together with the previous question."""
        previous = next((t.content for t in reversed(query.history) if t.role == "user"), None)
        if previous and len(query.question.split()) <= _FOLLOW_UP_MAX_WORDS:
            return f"{previous}\n{query.question}"
        return query.question

    def retrieve(self, query: ResearchQuery) -> list[RetrievedPassage]:
        result = self._retrieval.search(query.user_id, query.course_id, self.retrieval_query(query),
                                        document_ids=query.document_ids)
        return result.passages

    def retrieve_for_topic(self, user_id: str, course_id: str, topic_query: str, k: int) -> list[RetrievedPassage]:
        """Retrieval-only entry point used by the quiz workflow."""
        return self._retrieval.search(user_id, course_id, topic_query, top_k=k).passages

    # -- answering -------------------------------------------------------------------------------
    def answer(self, query: ResearchQuery, passages: list[RetrievedPassage]) -> ResearchAnswer:
        if not passages:
            if query.allow_general_knowledge:
                return self._general_knowledge(query)
            return ResearchAnswer(status="not_found", answer=NOT_FOUND_MESSAGE)

        history = query.history[-self._settings.research_history_turns:] if self._settings.research_history_turns \
            else []
        request = LLMRequest(
            system=prompts.SYSTEM,
            messages=[ChatMessage(role="user", content=prompts.build_user_message(query.question, passages, history))],
            temperature=0.1, max_tokens=self._settings.research_answer_max_tokens, purpose="research.answer")
        draft, _ = complete_structured(self._llm, request, ResearchDraft)
        return self._validate(draft, passages)

    def _general_knowledge(self, query: ResearchQuery) -> ResearchAnswer:
        request = LLMRequest(system=prompts.GENERAL_SYSTEM,
                             messages=[ChatMessage(role="user", content=query.question)],
                             temperature=0.2, max_tokens=self._settings.research_answer_max_tokens,
                             purpose="research.general")
        draft, _ = complete_structured(self._llm, request, GeneralKnowledgeDraft)
        answer = _MARKER.sub("", draft.answer).strip()  # no citations are possible here
        return ResearchAnswer(status="general_knowledge", answer=answer,
                              warnings=["Not based on your course materials."])

    @staticmethod
    def _validate(draft: ResearchDraft, passages: list[RetrievedPassage]) -> ResearchAnswer:
        by_id = {p.source_id: p for p in passages}
        warnings: list[str] = []
        invalid = sorted({m for m in _MARKER.findall(draft.answer) if m not in by_id} |
                         {s for s in draft.cited_source_ids if s not in by_id})
        if invalid:
            warnings.append(f"Removed citations to unknown sources: {', '.join(invalid)}")
            logger.warning("llm cited unknown sources", extra={"invalid": invalid})
        text = _MARKER.sub(lambda m: m.group(0) if m.group(1) in by_id else "", draft.answer)
        text = re.sub(r"[ \t]+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()

        ordered: list[str] = []
        for sid in [*_MARKER.findall(text), *draft.cited_source_ids]:
            if sid in by_id and sid not in ordered:
                ordered.append(sid)
        citations = [Citation(source_id=sid, chunk_id=by_id[sid].chunk_id, document_id=by_id[sid].document_id,
                              document_name=by_id[sid].document_name, page_start=by_id[sid].page_start,
                              page_end=by_id[sid].page_end) for sid in ordered]

        status = draft.status
        if status in ("grounded", "partially_grounded") and not citations:
            warnings.append("The answer cited no sources, so it was not shown as grounded.")
            return ResearchAnswer(status="not_found", answer=NO_CITATION_MESSAGE, passages=passages,
                                  unsupported_points=draft.unsupported_points, warnings=warnings)
        if status == "not_found" and not text:
            text = NOT_FOUND_MESSAGE
        return ResearchAnswer(status=status, answer=text, citations=citations,
                              unsupported_points=draft.unsupported_points, passages=passages, warnings=warnings)