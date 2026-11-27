"""Create collections, apply validators and build indexes. Safe to run repeatedly."""

from __future__ import annotations

import logging
from typing import Any

from pymongo import IndexModel
from pymongo.database import Database

from app.database.client import is_mock
from app.database.schema import ALL_COLLECTIONS, INDEXES, VALIDATORS

logger = logging.getLogger(__name__)


def ensure_schema(db: Database[Any], *, apply_validators: bool = True) -> dict[str, list[str]]:
    """Idempotently prepare every collection. Returns the index names per collection.

    Validators use validationLevel=strict and validationAction=error. mongomock does not implement
    validators, so they are skipped there automatically (and tested against real MongoDB).
    """
    apply_validators = apply_validators and not is_mock(db)
    existing = set(db.list_collection_names())
    result: dict[str, list[str]] = {}
    for name in ALL_COLLECTIONS:
        validator = {"$jsonSchema": VALIDATORS[name]}
        if name not in existing:
            if apply_validators:
                db.create_collection(name, validator=validator, validationLevel="strict",
                                     validationAction="error")
            else:
                db.create_collection(name)
            logger.info("created collection", extra={"collection": name})
        elif apply_validators:
            db.command({"collMod": name, "validator": validator, "validationLevel": "strict",
                        "validationAction": "error"})
        result[name] = [_create_index(db, name, index) for index in INDEXES[name]]
    return result


def _create_index(db: Database[Any], collection: str, index: IndexModel) -> str:
    # One create_index call per index rather than create_indexes(): identical on MongoDB, and
    # mongomock's create_indexes() silently drops partialFilterExpression, which would make the
    # soft-delete uniqueness tests meaningless.
    spec = dict(index.document)
    keys = list(spec.pop("key").items())
    return db[collection].create_index(keys, **spec)