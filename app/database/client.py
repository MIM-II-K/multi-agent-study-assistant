"""MongoDB client factory.

`mongomock://` URIs return an in-memory mongomock client. Settings only allow that scheme when
APP_ENV=test, so production can never silently run on an in-memory database.
"""

from __future__ import annotations

import logging
from datetime import UTC
from typing import Any

from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from app.config.settings import Settings
from app.core.errors import DatabaseUnavailableError

logger = logging.getLogger(__name__)

MOCK_SCHEME = "mongomock://"


def create_client(settings: Settings) -> MongoClient[Any]:
    uri = settings.mongodb_uri.get_secret_value()
    if uri.startswith(MOCK_SCHEME):
        import mongomock  # test-only dependency

        return mongomock.MongoClient(tz_aware=True)  # type: ignore[return-value]
    return MongoClient(
        uri,
        tz_aware=True,
        tzinfo=UTC,
        serverSelectionTimeoutMS=settings.mongodb_timeout_ms,
        appname="multi-agent-study-assistant",
        uuidRepresentation="standard",
    )


def get_database(client: MongoClient[Any], settings: Settings) -> Database[Any]:
    return client[settings.mongodb_db]


def is_mock(db: Database[Any]) -> bool:
    return type(db).__module__.startswith("mongomock")


def ping(db: Database[Any]) -> None:
    """Fail fast with a user-friendly error when the database is unreachable."""
    if is_mock(db):
        return
    try:
        db.client.admin.command("ping")
    except PyMongoError as exc:
        logger.error("mongodb ping failed", extra={"error_type": type(exc).__name__})
        raise DatabaseUnavailableError(str(exc)) from exc