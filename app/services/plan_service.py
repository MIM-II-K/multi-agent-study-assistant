"""Study Plan page application service.

Creating and updating a plan run through the Orchestrator (fresh statistics, then the planner, traced).
Reading the plan and ticking items off are plain reads and writes.
"""

from __future__ import annotations

from datetime import date

from app.agents.planner_agent import PlannerAgent
from app.models.study_plan import ItemStatus
from app.orchestrator.graph import Orchestrator
from app.schemas.plan import PlanView
from app.schemas.workflow import WorkflowRequest, WorkflowResponse


class PlanService:
    def __init__(self, *, orchestrator: Orchestrator, agent: PlannerAgent) -> None:
        self._orchestrator = orchestrator
        self._agent = agent

    def create(self, user_id: str, course_id: str, *, start_date: date | None = None, days: int = 14,
               minutes_per_day: int | None = None, study_days: list[int] | None = None,
               ai_wording: bool = False) -> WorkflowResponse:
        return self._orchestrator.run(WorkflowRequest(
            request_type="generate_plan", user_id=user_id, course_id=course_id,
            payload={"start_date": start_date, "days": days, "minutes_per_day": minutes_per_day,
                     "study_days": study_days, "ai_wording": ai_wording}))

    def update(self, user_id: str, course_id: str, *, ai_wording: bool = False) -> WorkflowResponse:
        return self._orchestrator.run(WorkflowRequest(request_type="update_plan", user_id=user_id,
                                                      course_id=course_id, payload={"ai_wording": ai_wording}))

    def active(self, user_id: str, course_id: str) -> PlanView | None:
        return self._agent.active(user_id, course_id)

    def today(self, user_id: str) -> date:
        return self._agent.today(user_id)

    def set_item_status(self, user_id: str, course_id: str, plan_id: str, item_id: str,
                        status: ItemStatus) -> PlanView:
        return self._agent.set_item_status(user_id, course_id, plan_id, item_id, status)