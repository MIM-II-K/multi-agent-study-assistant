"""Shared fixtures: mongomock database, fixed clock, FakeLLM and a fully wired container.

Real-service suites are opt-in by environment variable and skipped otherwise:
  -m mongo        needs MONGODB_URI_TEST (a throwaway database; it is dropped)
  -m llm          needs RUN_LLM_TESTS=1 and LLM_API_KEY. A key alone is not enough, so a key exported
                  in your shell doesn't spend your Gemini quota on every `pytest` run.
  -m embeddings   needs RUN_EMBEDDING_TESTS=1 (downloads the embedding model)
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

import mongomock
import pytest
from bson import ObjectId

from app.config.settings import Settings
from app.container import AppContainer, build_container
from app.core.clock import FixedClock
from app.llm.fake import FakeLLM

T0 = datetime(2026, 11, 25, 9, 0, 0, tzinfo=UTC)

OPT_IN: dict[str, tuple[str, ...]] = {"mongo": ("MONGODB_URI_TEST",), "llm": ("RUN_LLM_TESTS", "LLM_API_KEY"),
                                     "embeddings": ("RUN_EMBEDDING_TESTS",)}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        for marker, required in OPT_IN.items():
            # get_closest_marker, not item.keywords: keywords also contain directory names (tests/unit/llm).
            missing = [env for env in required if not os.environ.get(env)]
            if item.get_closest_marker(marker) is not None and missing:
                item.add_marker(pytest.mark.skip(reason=f"set {' and '.join(required)} to run -m {marker} tests"))


@pytest.fixture(autouse=True)
def _isolate_from_shell_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide app settings exported in the developer's shell (LLM_API_KEY, MONGODB_URI, ...).

    Settings reads environment variables even when `_env_file=None`, so without this a key set in the
    terminal changes what the offline tests see. Opt-in real-service tests keep the environment: they
    need those credentials. Tests that set variables themselves still can (their fixtures run after this).
    """
    if any(request.node.get_closest_marker(marker) for marker in OPT_IN):
        return
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


@pytest.fixture
def settings(tmp_path: Any) -> Settings:
    # Test-friendly values: fast bcrypt, the offline hashing embedder, small chunks (one per page of the
    # fixture lecture), a lower relevance threshold (hashing scores run lower than a real model's) and no
    # waiting between LLM retries.
    return Settings(_env_file=None, app_env="test", mongodb_uri="mongomock://localhost",  # type: ignore[call-arg]
                    mongodb_db="test_db", llm_provider="fake", data_dir=tmp_path,
                    auth_bcrypt_rounds=4, embedding_provider="hashing", chunk_size_tokens=64,
                    chunk_overlap_tokens=16, retrieval_min_score=0.1, topic_tag_min_score=0.3,
                    llm_retry_initial_s=0)


@pytest.fixture
def db() -> Any:
    return mongomock.MongoClient(tz_aware=True)["test_db"]


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(T0)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def container(settings: Settings, db: Any, clock: FixedClock, fake_llm: FakeLLM) -> AppContainer:
    return build_container(settings, db=db, clock=clock, llm=fake_llm)


@pytest.fixture
def uid() -> str:
    return str(ObjectId())


@pytest.fixture
def indexed_course(container: AppContainer, uid: str) -> Any:
    """A course with the 3-page fixture lecture indexed (one passage per page). Used from Phase 2 on.

    Imports are local so this file works unchanged in every phase.
    """
    from app.schemas.course import CourseInput, TopicInput
    from tests.pdfs import text_pdf

    course = container.courses.create(uid, CourseInput(name="Algorithms", topics=[
        TopicInput(name="BFS", description="breadth-first search with a queue"),
        TopicInput(name="Dynamic programming", description="memoisation of overlapping subproblems")]))
    container.documents.upload(uid, str(course.id), "lecture4.pdf", text_pdf())
    return course