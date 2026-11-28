"""Opt-in suites against real services. Skipped unless the environment provides credentials.

    MONGODB_URI_TEST=... pytest -m mongo     # uses a throwaway database that is dropped afterwards
    RUN_LLM_TESTS=1      pytest -m llm       # needs LLM_API_KEY; a few small requests to the configured model
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from bson import ObjectId
from pydantic import BaseModel
from pymongo import MongoClient
from pymongo.errors import WriteError

from app.config.settings import Settings
from app.core.errors import ConflictError
from app.database.setup import ensure_schema
from app.llm.base import ChatMessage, LLMRequest
from app.llm.errors import LLMAuthError, LLMError, LLMQuotaExhausted, LLMUnavailable
from app.llm.factory import build_llm_client
from app.llm.structured import complete_structured
from app.repositories.courses import CourseRepository
from tests.factories import make_course


@pytest.fixture
def real_db():  # noqa: ANN201
    client: MongoClient = MongoClient(os.environ["MONGODB_URI_TEST"], tz_aware=True, serverSelectionTimeoutMS=8000)
    name = f"sa_test_{uuid4().hex[:10]}"
    db = client[name]
    try:
        yield db
    finally:
        client.drop_database(name)
        client.close()


@pytest.mark.mongo
def test_schema_is_idempotent_and_validators_enforced(real_db) -> None:  # noqa: ANN001
    first = ensure_schema(real_db)
    second = ensure_schema(real_db)
    assert first == second
    now = datetime.now(UTC)
    with pytest.raises(WriteError):  # missing required fields, wrong types
        real_db.courses.insert_one({"user_id": "not-an-objectid", "name": "", "created_at": now})
    with pytest.raises(WriteError):  # uppercase email violates the validator
        real_db.users.insert_one({"email": "Ann@Example.com", "password_hash": "$2b$" + "x" * 56,
                                  "display_name": "A", "preferences": {"weekly_minutes": 0, "max_daily_minutes": 30,
                                  "study_days": [0], "timezone": "UTC"}, "failed_logins": 0,
                                  "created_at": now, "updated_at": now})


@pytest.mark.mongo
def test_partial_unique_index_on_real_mongo(real_db) -> None:  # noqa: ANN001
    ensure_schema(real_db)
    repo = CourseRepository(real_db.courses)
    uid = ObjectId()
    course = repo.create(make_course(uid))
    with pytest.raises(ConflictError):
        repo.create(make_course(uid))
    repo.soft_delete(uid, course.id, datetime.now(UTC))
    repo.create(make_course(uid))
    assert len(repo.list(uid)) == 1


class Capital(BaseModel):
    country: str
    capital: str


def _retrying[T](call: Callable[[], T], attempts: int = 4, first_delay_s: float = 2.0) -> T:
    """Retry temporary provider errors (overload 503, rate limit 429, timeouts) with backoff.

    If Gemini is still unavailable after the last attempt, or the key's quota is used up, the test is skipped,
    not failed: that is the provider's state, not a defect here. Other errors (bad key, bad request) still fail.
    """
    delay = first_delay_s
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except LLMQuotaExhausted as exc:
            pytest.skip(f"Gemini quota used up: {exc.user_message}")
        except LLMError as exc:
            if not exc.retryable:
                raise
            if attempt == attempts:
                pytest.skip(f"Gemini temporarily unavailable after {attempts} attempts: {exc}")
            time.sleep(min(30.0, max(delay, getattr(exc, "retry_after_s", None) or 0)))
            delay *= 2
    raise AssertionError("unreachable")


@pytest.mark.llm
def test_gemini_plain_and_structured() -> None:
    settings = Settings(_env_file=None, llm_provider="gemini", llm_api_key=os.environ["LLM_API_KEY"],  # type: ignore[call-arg]
                        llm_model=os.environ.get("LLM_MODEL", "gemini-3.8-flash"))
    llm = build_llm_client(settings)
    plain = _retrying(lambda: llm.complete(LLMRequest(
        messages=[ChatMessage(role="user", content="Reply with the word OK.")], max_tokens=256)))
    assert "ok" in plain.text.lower() and plain.latency_ms > 0
    parsed, _ = _retrying(lambda: complete_structured(llm, LLMRequest(
        messages=[ChatMessage(role="user", content="Give the capital of Nepal.")], max_tokens=512), Capital))
    assert parsed.capital.lower() == "kathmandu"


class TestRetryHelper:
    """Runs in the default suite: the helper itself needs no credentials."""

    def test_recovers_from_temporary_errors(self) -> None:
        outcomes: list[Exception | str] = [LLMUnavailable("503 high demand"), "ok"]

        def call() -> str:
            item = outcomes.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        assert _retrying(call, first_delay_s=0) == "ok"

    def test_skips_when_the_provider_stays_unavailable(self) -> None:
        def call() -> str:
            raise LLMUnavailable("503 high demand")

        with pytest.raises(pytest.skip.Exception, match="temporarily unavailable"):
            _retrying(call, attempts=2, first_delay_s=0)

    def test_used_up_quota_skips_without_retrying(self) -> None:
        calls = {"n": 0}

        def call() -> str:
            calls["n"] += 1
            raise LLMQuotaExhausted("429 per day", user_message="limit reached")

        with pytest.raises(pytest.skip.Exception, match="quota used up"):
            _retrying(call, first_delay_s=0)
        assert calls["n"] == 1

    def test_permanent_errors_still_fail(self) -> None:
        def call() -> str:
            raise LLMAuthError("bad key")

        with pytest.raises(LLMAuthError):
            _retrying(call, first_delay_s=0)