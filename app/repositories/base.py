"""Shared repository plumbing.

Isolation rule: every repository method that touches student data takes `user_id` and every query it
issues includes it. `_scoped()` is the single place that builds those filters, and a test asserts that
records of student A are invisible to student B for every repository.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from bson import ObjectId
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

from app.core.clock import Clock, SystemClock
from app.core.errors import ConflictError
from app.core.ids import parse_object_id
from app.models.base import MongoModel


class Repository[M: MongoModel]:
    model: type[M]

    def __init__(self, collection: Collection[Any], clock: Clock | None = None) -> None:
        self._col = collection
        self._clock = clock or SystemClock()

    # -- helpers ---------------------------------------------------------------------------------
    @staticmethod
    def _oid(value: Any, what: str = "item") -> ObjectId:
        return parse_object_id(value, what=what)

    def _scoped(self, user_id: Any, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        query: dict[str, Any] = {"user_id": self._oid(user_id, "user")}
        if extra:
            if "user_id" in extra:
                raise ValueError("user_id must come from the scoped argument, not the filter")
            query.update(extra)
        return query

    def _load(self, document: dict[str, Any] | None) -> M | None:
        return None if document is None else self.model.from_document(document)

    def _load_many(self, cursor: Any) -> list[M]:
        return [self.model.from_document(d) for d in cursor]

    def _insert(self, item: M, *, on_duplicate: Callable[[], ConflictError] | None = None) -> M:
        try:
            self._col.insert_one(item.to_document())
        except DuplicateKeyError as exc:
            raise (on_duplicate() if on_duplicate else ConflictError(str(exc))) from exc
        return item

    def _iter(self, query: dict[str, Any], sort: list[tuple[str, int]] | None = None) -> Iterator[M]:
        cursor = self._col.find(query)
        if sort:
            cursor = cursor.sort(sort)
        for document in cursor:
            yield self.model.from_document(document)