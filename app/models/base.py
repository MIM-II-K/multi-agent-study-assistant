"""Base class and shared types for documents stored in MongoDB.

`models/` describes what is stored. `schemas/` describes what crosses service and agent boundaries.
They are kept apart so internal fields (password hashes, answer keys) cannot leak into responses.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Self

from bson import ObjectId
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer

from app.core.ids import PyObjectId


def _parse_date(value: Any) -> Any:
    if isinstance(value, str):
        return date.fromisoformat(value)
    return value


# BSON has no date-only type. Calendar dates are stored as ISO strings ("2026-11-25"), which sort
# correctly as strings and avoid timezone ambiguity for things like "study on Tuesday".
CalendarDate = Annotated[
    date,
    BeforeValidator(_parse_date),
    PlainSerializer(lambda d: d.isoformat(), return_type=str, when_used="always"),
]

TOPIC_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,62}$"
TopicId = Annotated[str, Field(pattern=TOPIC_ID_PATTERN)]


class MongoModel(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
        extra="ignore",          # tolerate fields added by later schema versions
        validate_assignment=True,
    )

    id: PyObjectId = Field(default_factory=ObjectId, alias="_id")

    def to_document(self) -> dict[str, Any]:
        return self.model_dump(by_alias=True, mode="python")

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> Self:
        return cls.model_validate(document)


class OwnedModel(MongoModel):
    """A document that belongs to one student."""

    user_id: PyObjectId