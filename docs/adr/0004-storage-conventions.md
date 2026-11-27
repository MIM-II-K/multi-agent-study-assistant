# ADR 0004: Storage conventions

- **Status:** Accepted (2026-11-25)

## Decisions

- **Ownership.** Every student-owned document has `user_id`. Repositories build every filter through `_scoped(user_id, ...)`, which refuses a `user_id` inside the extra filter. A test suite checks that student B can't read or modify any of student A's records.
- **Timestamps.** All timestamps are timezone-aware UTC, truncated to milliseconds to match BSON precision. The clock is injected, so tests control time.
- **Calendar dates** (exam dates, plan days, goal targets) are stored as ISO `YYYY-MM-DD` strings. BSON has no date-only type, and a midnight-UTC datetime would shift days in other time zones. ISO strings also sort correctly.
- **Soft delete.** Courses and documents are soft-deleted with an `is_deleted` boolean. Uniqueness uses partial indexes on `{is_deleted: false}`, because MongoDB partial filters cannot express `deleted_at: null`.
- **Insert-only history.** `quiz_attempts`, `performance_summaries` and `agent_execution_logs` are insert-only. Study plans are versioned (see ADR 0001).
- **Answer keys.** `QuizRepository.get_view()` excludes answer fields with a MongoDB projection, so they never leave the database for student-facing reads.
- **Two layers of validation.** Pydantic models check data at the repository boundary, and `$jsonSchema` validators (strict, error) run in the database.
- **Index creation.** Indexes are created one at a time with `create_index()`. mongomock's `create_indexes()` silently drops `partialFilterExpression`, which would hide uniqueness bugs in tests.
- **Plan version switch.** Superseding a plan and activating the next one uses two single-document writes, not a transaction, so it works on M0 clusters and in tests. The `one_active_plan` partial unique index prevents two active plans, and a failed insert restores the previous plan.