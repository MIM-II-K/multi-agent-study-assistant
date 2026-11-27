"""ObjectId helpers shared by models and repositories."""

from __future__ import annotations

from typing import Annotated, Any

from bson import ObjectId
from pydantic import PlainSerializer, PlainValidator, WithJsonSchema

from app.core.errors import NotFoundError


def _to_object_id(value: Any) -> ObjectId | None:
    if isinstance(value, ObjectId):
        return value
    if isinstance(value, str) and ObjectId.is_valid(value):
        return ObjectId(value)
    return None


def parse_object_id(value: Any, *, what: str = "item") -> ObjectId:
    """Convert a string or ObjectId to ObjectId.

    An unparseable id is reported as NotFound: from the caller's point of view a malformed id and a
    missing record are the same thing, and it avoids leaking validation details.
    """
    oid = _to_object_id(value)
    if oid is None:
        raise NotFoundError(f"invalid {what} id: {value!r}")
    return oid


def _validate(value: Any) -> ObjectId:
    oid = _to_object_id(value)
    if oid is None:
        raise ValueError("not a valid ObjectId")
    return oid


PyObjectId = Annotated[
    ObjectId,
    PlainValidator(_validate),
    PlainSerializer(lambda v: str(v), return_type=str, when_used="json"),
    WithJsonSchema({"type": "string", "pattern": "^[0-9a-f]{24}$"}),
]