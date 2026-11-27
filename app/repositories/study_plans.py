from __future__ import annotations

from datetime import datetime
from typing import Any

from pymongo import DESCENDING, ReturnDocument
from pymongo.errors import DuplicateKeyError

from app.core.errors import ConflictError, NotFoundError
from app.models.study_plan import ChangeLogEntry, ItemStatus, StudyPlan
from app.repositories.base import Repository


class StudyPlanRepository(Repository[StudyPlan]):
    model = StudyPlan

    def get_active(self, user_id: Any, course_id: Any) -> StudyPlan | None:
        return self._load(self._col.find_one(
            self._scoped(user_id, {"course_id": self._oid(course_id, "course"), "status": "active"})))

    def get(self, user_id: Any, plan_id: Any) -> StudyPlan:
        plan = self._load(self._col.find_one(self._scoped(user_id, {"_id": self._oid(plan_id, "plan")})))
        if plan is None:
            raise NotFoundError("study plan not found")
        return plan

    def history(self, user_id: Any, course_id: Any) -> list[StudyPlan]:
        return list(self._iter(self._scoped(user_id, {"course_id": self._oid(course_id, "course")}),
                               sort=[("version", DESCENDING)]))

    def activate_new_version(self, plan: StudyPlan, at: datetime) -> StudyPlan:
        """Supersede the current active plan (if any) and insert `plan` as the active version.

        Uses two single-document writes instead of a transaction so it also works on M0 clusters and
        in tests. The partial unique index guarantees at most one active plan; if the insert fails the
        previous plan is restored to active.
        """
        previous = self.get_active(plan.user_id, plan.course_id)
        expected_version = (previous.version + 1) if previous else 1
        if plan.version != expected_version:
            raise ConflictError(f"expected plan version {expected_version}, got {plan.version}",
                                user_message="The plan changed while it was being updated. Please retry.")
        if previous is not None:
            plan.supersedes_id = previous.id
            superseded = self._col.update_one(
                {"_id": previous.id, "user_id": plan.user_id, "status": "active"},
                {"$set": {"status": "superseded", "superseded_at": at}})
            if superseded.modified_count != 1:
                raise ConflictError("active plan changed concurrently",
                                    user_message="The plan changed while it was being updated. Please retry.")
        try:
            self._col.insert_one(plan.to_document())
        except DuplicateKeyError as exc:
            if previous is not None:
                self._col.update_one({"_id": previous.id, "user_id": plan.user_id},
                                     {"$set": {"status": "active", "superseded_at": None}})
            raise ConflictError(str(exc), user_message="The plan changed while it was being updated. "
                                                       "Please retry.") from exc
        return plan

    def update_item_status(self, user_id: Any, plan_id: Any, item_id: str, status: ItemStatus,
                           at: datetime) -> StudyPlan:
        completed_at = at if status == "done" else None
        entry = ChangeLogEntry(at=at, change=f"item {item_id} -> {status}").model_dump(mode="python")
        doc = self._col.find_one_and_update(
            self._scoped(user_id, {"_id": self._oid(plan_id, "plan"), "status": "active",
                                   "items.item_id": item_id}),
            {"$set": {"items.$.status": status, "items.$.completed_at": completed_at},
             "$push": {"change_log": entry}},
            return_document=ReturnDocument.AFTER)
        if doc is None:
            raise NotFoundError("plan item not found in the active plan")
        return StudyPlan.from_document(doc)