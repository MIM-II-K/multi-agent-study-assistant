"""Dependency wiring. Builds clients, repositories and services once per process.

The UI asks for a container; tests build one with mongomock, a FixedClock and a FakeLLM. Nothing
else constructs repositories or clients, so swapping an implementation happens in one place.

Phase 2 version: adds courses, document ingestion, the vector index and retrieval. Later phases
replace this file to add their services.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from pymongo.database import Database

from app.config.settings import Settings
from app.core.clock import Clock, SystemClock
from app.database import schema as s
from app.database.client import create_client, get_database, ping
from app.database.setup import ensure_schema
from app.llm.base import LLMClient
from app.processing.embeddings import Embedder, build_embedder
from app.processing.file_store import FileStore
from app.processing.vector_store import FaissVectorStore
from app.repositories.analytics import AgentExecutionLogRepository, PerformanceSummaryRepository
from app.repositories.conversations import ConversationRepository
from app.repositories.courses import CourseRepository
from app.repositories.documents import ChunkRepository, DocumentRepository
from app.repositories.quizzes import QuizAttemptRepository, QuizRepository
from app.repositories.study_plans import StudyPlanRepository
from app.repositories.users import UserRepository
from app.services.course_service import CourseService
from app.services.document_service import DocumentService
from app.services.index_service import IndexService
from app.services.retrieval_service import RetrievalService
from app.services.user_service import UserService


@dataclass
class Repositories:
    users: UserRepository
    courses: CourseRepository
    documents: DocumentRepository
    chunks: ChunkRepository
    quizzes: QuizRepository
    attempts: QuizAttemptRepository
    performance: PerformanceSummaryRepository
    study_plans: StudyPlanRepository
    execution_logs: AgentExecutionLogRepository
    conversations: ConversationRepository

    @classmethod
    def build(cls, db: Database[Any], clock: Clock) -> Repositories:
        return cls(
            users=UserRepository(db[s.USERS], clock),
            courses=CourseRepository(db[s.COURSES], clock),
            documents=DocumentRepository(db[s.DOCUMENTS], clock),
            chunks=ChunkRepository(db[s.DOCUMENT_CHUNKS], clock),
            quizzes=QuizRepository(db[s.QUIZZES], clock),
            attempts=QuizAttemptRepository(db[s.QUIZ_ATTEMPTS], clock),
            performance=PerformanceSummaryRepository(db[s.PERFORMANCE_SUMMARIES], clock),
            study_plans=StudyPlanRepository(db[s.STUDY_PLANS], clock),
            execution_logs=AgentExecutionLogRepository(db[s.AGENT_EXECUTION_LOGS], clock),
            conversations=ConversationRepository(db[s.CONVERSATIONS], clock),
        )


@dataclass
class AppContainer:
    settings: Settings
    db: Database[Any]
    clock: Clock
    repos: Repositories
    users: UserService
    _llm: LLMClient | None = field(default=None, repr=False)
    _embedder: Embedder | None = field(default=None, repr=False)

    @property
    def llm(self) -> LLMClient:
        """Built lazily so the app can start (and sign-in works) before an API key is configured."""
        if self._llm is None:
            from app.llm.factory import build_llm_client

            self._llm = build_llm_client(self.settings)
        return self._llm

    # Everything below is built on first use: loading the embedding model takes seconds and memory,
    # and the sign-in page doesn't need it.
    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = build_embedder(self.settings)
        return self._embedder

    @cached_property
    def files(self) -> FileStore:
        return FileStore(self.settings.uploads_dir)

    @cached_property
    def vector_store(self) -> FaissVectorStore:
        return FaissVectorStore(self.settings.indexes_dir, dimension=self.embedder.dimension,
                                model_name=self.embedder.model_name)

    @cached_property
    def index(self) -> IndexService:
        return IndexService(self.repos.chunks, self.repos.courses, self.embedder, self.vector_store, self.clock)

    @cached_property
    def documents(self) -> DocumentService:
        r = self.repos
        return DocumentService(documents=r.documents, chunks=r.chunks, courses=r.courses, files=self.files,
                               embedder=self.embedder, store=self.vector_store, index=self.index,
                               settings=self.settings, clock=self.clock)

    @cached_property
    def courses(self) -> CourseService:
        r = self.repos
        return CourseService(courses=r.courses, documents=r.documents, chunks=r.chunks,
                             document_service=self.documents, index=self.index, store=self.vector_store,
                             embedder=self.embedder, settings=self.settings, clock=self.clock)

    @cached_property
    def retrieval(self) -> RetrievalService:
        r = self.repos
        return RetrievalService(courses=r.courses, documents=r.documents, chunks=r.chunks, embedder=self.embedder,
                                store=self.vector_store, index=self.index, settings=self.settings)


def build_container(settings: Settings, *, db: Database[Any] | None = None, clock: Clock | None = None,
                    llm: LLMClient | None = None, embedder: Embedder | None = None,
                    prepare_schema: bool = True) -> AppContainer:
    clock = clock or SystemClock()
    if db is None:
        db = get_database(create_client(settings), settings)
        ping(db)
    if prepare_schema:
        ensure_schema(db)
    repos = Repositories.build(db, clock)
    return AppContainer(settings=settings, db=db, clock=clock, repos=repos,
                        users=UserService(repos.users, settings, clock), _llm=llm, _embedder=embedder)