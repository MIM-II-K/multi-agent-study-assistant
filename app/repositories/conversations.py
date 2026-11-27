from __future__ import annotations

from typing import Any

from pymongo import DESCENDING, ReturnDocument

from app.core.errors import NotFoundError
from app.models.conversation import Conversation, Message
from app.repositories.base import Repository

MAX_MESSAGES = 500


class ConversationRepository(Repository[Conversation]):
    model = Conversation

    def create(self, conversation: Conversation) -> Conversation:
        return self._insert(conversation)

    def get(self, user_id: Any, conversation_id: Any) -> Conversation:
        conv = self._load(self._col.find_one(self._scoped(user_id, {"_id": self._oid(conversation_id,
                                                                                       "conversation")})))
        if conv is None:
            raise NotFoundError("conversation not found")
        return conv

    def list_for_course(self, user_id: Any, course_id: Any, *, limit: int = 50) -> list[Conversation]:
        # Explicit inclusion + $slice: list views only need the last message as a preview.
        projection = {"user_id": 1, "course_id": 1, "title": 1, "created_at": 1, "updated_at": 1,
                      "messages": {"$slice": -1}}
        cursor = (self._col.find(self._scoped(user_id, {"course_id": self._oid(course_id, "course")}),
                                 projection)
                  .sort("updated_at", DESCENDING).limit(limit))
        return self._load_many(cursor)

    def append(self, user_id: Any, conversation_id: Any, message: Message) -> Conversation:
        doc = self._col.find_one_and_update(
            self._scoped(user_id, {"_id": self._oid(conversation_id, "conversation")}),
            {"$push": {"messages": {"$each": [message.model_dump(mode="python")], "$slice": -MAX_MESSAGES}},
             "$set": {"updated_at": message.at}},
            return_document=ReturnDocument.AFTER)
        if doc is None:
            raise NotFoundError("conversation not found")
        return Conversation.from_document(doc)