"""Collection names, $jsonSchema validators and index definitions.

Validators are the database's own last line of defence; Pydantic models are the first. They
deliberately check structure (required fields, types, enums) rather than duplicating every rule.
"""

from __future__ import annotations

from typing import Any

from pymongo import ASCENDING, DESCENDING, IndexModel

USERS = "users"
COURSES = "courses"
DOCUMENTS = "documents"
DOCUMENT_CHUNKS = "document_chunks"
QUIZZES = "quizzes"
QUIZ_ATTEMPTS = "quiz_attempts"
PERFORMANCE_SUMMARIES = "performance_summaries"
STUDY_PLANS = "study_plans"
AGENT_EXECUTION_LOGS = "agent_execution_logs"
CONVERSATIONS = "conversations"

ALL_COLLECTIONS = (
    USERS, COURSES, DOCUMENTS, DOCUMENT_CHUNKS, QUIZZES, QUIZ_ATTEMPTS,
    PERFORMANCE_SUMMARIES, STUDY_PLANS, AGENT_EXECUTION_LOGS, CONVERSATIONS,
)

LOG_TTL_SECONDS = 90 * 24 * 3600

OID = {"bsonType": "objectId"}
DATE = {"bsonType": "date"}
OPT_DATE = {"bsonType": ["date", "null"]}
STR = {"bsonType": "string"}
INT = {"bsonType": ["int", "long"]}
NONNEG_INT = {"bsonType": ["int", "long"], "minimum": 0}
NUM = {"bsonType": ["double", "int", "long"]}
ISO_DATE_STR = {"bsonType": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}
TOPIC_ID = {"bsonType": "string", "pattern": r"^[a-z0-9][a-z0-9-]{0,62}$"}
OPTION_KEY = {"enum": ["A", "B", "C", "D"]}


def _obj(required: list[str], properties: dict[str, Any]) -> dict[str, Any]:
    return {"bsonType": "object", "required": required, "properties": properties}


def _arr(items: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"bsonType": "array", "items": items, **extra}


VALIDATORS: dict[str, dict[str, Any]] = {
    USERS: _obj(
        ["email", "password_hash", "display_name", "preferences", "failed_logins", "created_at",
         "updated_at"],
        {
            "email": {"bsonType": "string", "pattern": r"^[^@\sA-Z]+@[^@\sA-Z]+$"},
            "password_hash": {"bsonType": "string", "minLength": 50},
            "display_name": {"bsonType": "string", "minLength": 1, "maxLength": 80},
            "learning_goals": _arr(_obj(["goal_id", "text"], {"goal_id": STR, "text": STR})),
            "preferences": _obj(
                ["weekly_minutes", "max_daily_minutes", "study_days", "timezone"],
                {"weekly_minutes": NONNEG_INT, "max_daily_minutes": INT,
                 "study_days": _arr({"bsonType": ["int", "long"], "minimum": 0, "maximum": 6}),
                 "timezone": STR},
            ),
            "failed_logins": NONNEG_INT,
            "locked_until": OPT_DATE,
            "created_at": DATE, "updated_at": DATE, "last_login_at": OPT_DATE,
        },
    ),
    COURSES: _obj(
        ["user_id", "name", "topics", "vector_index", "is_deleted", "created_at", "updated_at"],
        {
            "user_id": OID,
            "name": {"bsonType": "string", "minLength": 1, "maxLength": 120},
            "exam_date": {"bsonType": ["string", "null"], "pattern": r"^\d{4}-\d{2}-\d{2}$"},
            "topics": _arr(_obj(["topic_id", "name"], {"topic_id": TOPIC_ID, "name": STR})),
            "vector_index": _obj(["next_vector_id", "chunk_count"],
                                 {"next_vector_id": {"bsonType": ["int", "long"], "minimum": 1},
                                  "chunk_count": NONNEG_INT}),
            "is_deleted": {"bsonType": "bool"},
            "created_at": DATE, "updated_at": DATE,
        },
    ),
    DOCUMENTS: _obj(
        ["user_id", "course_id", "original_filename", "storage_key", "content_sha256", "size_bytes",
         "status", "is_deleted", "created_at", "updated_at"],
        {
            "user_id": OID, "course_id": OID,
            "original_filename": STR, "storage_key": STR,
            "content_sha256": {"bsonType": "string", "pattern": r"^[0-9a-f]{64}$"},
            "size_bytes": NONNEG_INT, "page_count": NONNEG_INT, "chunk_count": NONNEG_INT,
            "status": {"enum": ["uploaded", "processing", "indexed", "ocr_required", "failed", "deleted"]},
            "is_deleted": {"bsonType": "bool"},
            "created_at": DATE, "updated_at": DATE, "indexed_at": OPT_DATE,
        },
    ),
    DOCUMENT_CHUNKS: _obj(
        ["user_id", "course_id", "document_id", "vector_id", "chunk_index", "page_start", "page_end",
         "text", "token_count", "created_at"],
        {
            "user_id": OID, "course_id": OID, "document_id": OID,
            "vector_id": {"bsonType": ["int", "long"], "minimum": 1},
            "chunk_index": NONNEG_INT,
            "page_start": {"bsonType": ["int", "long"], "minimum": 1},
            "page_end": {"bsonType": ["int", "long"], "minimum": 1},
            "text": {"bsonType": "string", "minLength": 1},
            "token_count": {"bsonType": ["int", "long"], "minimum": 1},
            "topic_ids": _arr(TOPIC_ID),
            "created_at": DATE,
        },
    ),
    QUIZZES: _obj(
        ["user_id", "course_id", "topic_ids", "difficulty", "questions", "generation", "status",
         "created_at"],
        {
            "user_id": OID, "course_id": OID,
            "topic_ids": _arr(TOPIC_ID, minItems=1),
            "difficulty": {"enum": ["easy", "medium", "hard", "mixed"]},
            "questions": _arr(
                _obj(["question_id", "topic_id", "difficulty", "stem", "options", "correct_key",
                      "explanation", "fingerprint"],
                     {"topic_id": TOPIC_ID,
                      "difficulty": {"enum": ["easy", "medium", "hard"]},
                      "options": _arr(_obj(["key", "text"], {"key": OPTION_KEY, "text": STR}),
                                      minItems=4, maxItems=4),
                      "correct_key": OPTION_KEY}),
                minItems=1,
            ),
            "status": {"enum": ["ready", "submitted", "abandoned"]},
            "created_at": DATE,
        },
    ),
    QUIZ_ATTEMPTS: _obj(
        ["user_id", "course_id", "quiz_id", "attempt_no", "started_at", "submitted_at", "responses",
         "score", "by_topic"],
        {
            "user_id": OID, "course_id": OID, "quiz_id": OID,
            "attempt_no": {"bsonType": ["int", "long"], "minimum": 1},
            "started_at": DATE, "submitted_at": DATE,
            "responses": _arr(_obj(["question_id", "topic_id", "correct_key", "is_correct"],
                                   {"topic_id": TOPIC_ID, "correct_key": OPTION_KEY,
                                    "is_correct": {"bsonType": "bool"}}), minItems=1),
            "score": _obj(["correct", "total", "percent"],
                          {"correct": NONNEG_INT, "total": INT, "percent": NUM}),
        },
    ),
    PERFORMANCE_SUMMARIES: _obj(
        ["user_id", "course_id", "algorithm_version", "computed_at", "source", "overall", "topics"],
        {"user_id": OID, "course_id": OID, "algorithm_version": STR, "computed_at": DATE},
    ),
    STUDY_PLANS: _obj(
        ["user_id", "course_id", "version", "status", "based_on", "items", "created_at"],
        {
            "user_id": OID, "course_id": OID,
            "version": {"bsonType": ["int", "long"], "minimum": 1},
            "status": {"enum": ["active", "superseded"]},
            "items": _arr(_obj(
                ["item_id", "date", "topic_id", "activity_type", "estimated_minutes", "priority", "status"],
                {"date": ISO_DATE_STR, "topic_id": TOPIC_ID,
                 "activity_type": {"enum": ["read", "quiz", "review_mistakes", "summarise", "spaced_review"]},
                 "priority": {"enum": ["high", "medium", "low"]},
                 "status": {"enum": ["not_started", "in_progress", "done", "skipped"]}},
            )),
            "created_at": DATE, "superseded_at": OPT_DATE,
        },
    ),
    AGENT_EXECUTION_LOGS: _obj(
        ["run_id", "workflow", "node", "status", "started_at", "duration_ms"],
        {"run_id": STR, "user_id": {"bsonType": ["objectId", "null"]},
         "status": {"enum": ["success", "retry", "fallback", "error"]},
         "started_at": DATE, "duration_ms": NONNEG_INT},
    ),
    CONVERSATIONS: _obj(
        ["user_id", "course_id", "title", "messages", "created_at", "updated_at"],
        {"user_id": OID, "course_id": OID,
         "messages": _arr(_obj(["role", "content", "at"],
                               {"role": {"enum": ["user", "assistant"]}, "content": STR, "at": DATE})),
         "created_at": DATE, "updated_at": DATE},
    ),
}


INDEXES: dict[str, list[IndexModel]] = {
    USERS: [IndexModel([("email", ASCENDING)], unique=True, name="email_unique")],
    COURSES: [
        IndexModel([("user_id", ASCENDING), ("name", ASCENDING)], unique=True,
                   partialFilterExpression={"is_deleted": False}, name="user_name_unique_active"),
        IndexModel([("user_id", ASCENDING), ("created_at", DESCENDING)], name="user_created"),
    ],
    DOCUMENTS: [
        IndexModel([("user_id", ASCENDING), ("course_id", ASCENDING), ("content_sha256", ASCENDING)],
                   unique=True, partialFilterExpression={"is_deleted": False}, name="course_hash_unique_active"),
        IndexModel([("user_id", ASCENDING), ("course_id", ASCENDING), ("status", ASCENDING)],
                   name="course_status"),
    ],
    DOCUMENT_CHUNKS: [
        IndexModel([("user_id", ASCENDING), ("course_id", ASCENDING), ("vector_id", ASCENDING)],
                   unique=True, name="course_vector_unique"),
        IndexModel([("document_id", ASCENDING), ("chunk_index", ASCENDING)], unique=True,
                   name="document_chunk_unique"),
    ],
    QUIZZES: [
        IndexModel([("user_id", ASCENDING), ("course_id", ASCENDING), ("created_at", DESCENDING)],
                   name="course_created"),
        IndexModel([("user_id", ASCENDING), ("questions.fingerprint", ASCENDING)], name="user_fingerprint"),
    ],
    QUIZ_ATTEMPTS: [
        IndexModel([("user_id", ASCENDING), ("course_id", ASCENDING), ("submitted_at", DESCENDING)],
                   name="course_submitted"),
        IndexModel([("quiz_id", ASCENDING), ("attempt_no", ASCENDING)], unique=True, name="quiz_attempt_unique"),
    ],
    PERFORMANCE_SUMMARIES: [
        IndexModel([("user_id", ASCENDING), ("course_id", ASCENDING), ("computed_at", DESCENDING)],
                   name="course_computed"),
    ],
    STUDY_PLANS: [
        IndexModel([("user_id", ASCENDING), ("course_id", ASCENDING)], unique=True,
                   partialFilterExpression={"status": "active"}, name="one_active_plan"),
        IndexModel([("user_id", ASCENDING), ("course_id", ASCENDING), ("version", DESCENDING)],
                   unique=True, name="course_version_unique"),
        IndexModel([("user_id", ASCENDING), ("items.date", ASCENDING)], name="user_item_date"),
    ],
    AGENT_EXECUTION_LOGS: [
        IndexModel([("run_id", ASCENDING)], name="run"),
        IndexModel([("user_id", ASCENDING), ("started_at", DESCENDING)], name="user_started"),
        IndexModel([("started_at", ASCENDING)], expireAfterSeconds=LOG_TTL_SECONDS, name="ttl_started"),
    ],
    CONVERSATIONS: [
        IndexModel([("user_id", ASCENDING), ("course_id", ASCENDING), ("updated_at", DESCENDING)],
                   name="course_updated"),
    ],
}