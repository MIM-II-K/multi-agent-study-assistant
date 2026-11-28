"""RAG quality evaluation against a small labelled question set.

Each item says either which document and page should be retrieved, or that the question is unanswerable
from the course materials. Metrics:

- hit rate@k: share of answerable questions with an expected source among the retrieved passages
- MRR: mean reciprocal rank of the first expected source (0 when missing)
- not-found rate: share of unanswerable questions for which nothing passed the relevance threshold
- with answers enabled: grounded rate (answerable questions answered as grounded or partially grounded,
  citing an expected source) and abstention rate (unanswerable questions answered `not_found`)

Phase 3's exit target is a hit rate@6 of at least 0.8, with unanswerable questions returning not_found.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from app.agents.research_agent import ResearchAgent
from app.schemas.documents import RetrievedPassage
from app.schemas.research import ResearchQuery
from app.services.retrieval_service import RetrievalService


class ExpectedSource(BaseModel):
    document: str
    page: int | None = None   # None = any page of that document

    def matches(self, p: RetrievedPassage) -> bool:
        if p.document_name.casefold() != self.document.casefold():
            return False
        return self.page is None or p.page_start <= self.page <= p.page_end


class EvalItem(BaseModel):
    question: str
    expected: list[ExpectedSource] = Field(default_factory=list)
    unanswerable: bool = False

    @model_validator(mode="after")
    def _one_kind(self) -> EvalItem:
        if self.unanswerable == bool(self.expected):
            raise ValueError("give either expected sources or unanswerable=true")
        return self


class ItemResult(BaseModel):
    question: str
    unanswerable: bool
    rank: int | None = None             # 1-based rank of the first expected source
    retrieved: list[str] = Field(default_factory=list)
    answer_status: str | None = None
    cited_expected: bool | None = None


class EvalReport(BaseModel):
    k: int
    answerable: int
    unanswerable: int
    hit_rate: float | None
    mrr: float | None
    not_found_rate: float | None
    grounded_rate: float | None = None
    abstention_rate: float | None = None
    items: list[ItemResult]

    def summary(self) -> str:
        def pct(x: float | None) -> str:
            return "n/a" if x is None else f"{x:.0%}"

        lines = [f"Answerable questions:   {self.answerable}",
                 f"  hit rate@{self.k}:         {pct(self.hit_rate)}",
                 f"  MRR:                  {'n/a' if self.mrr is None else f'{self.mrr:.2f}'}",
                 f"Unanswerable questions: {self.unanswerable}",
                 f"  not-found rate:       {pct(self.not_found_rate)}"]
        if self.grounded_rate is not None or self.abstention_rate is not None:
            lines += [f"Answers grounded with an expected citation: {pct(self.grounded_rate)}",
                      f"Unanswerable questions answered not_found:  {pct(self.abstention_rate)}"]
        return "\n".join(lines)


def load_items(path: Path) -> list[EvalItem]:
    """JSON Lines: one item per line; blank lines and lines starting with # are ignored."""
    items = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            items.append(EvalItem.model_validate(json.loads(line)))
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    return items


def evaluate(retrieval: RetrievalService, user_id: str, course_id: str, items: list[EvalItem], *, k: int,
             research: ResearchAgent | None = None) -> EvalReport:
    results: list[ItemResult] = []
    for item in items:
        passages = retrieval.search(user_id, course_id, item.question, top_k=k).passages
        rank = next((i + 1 for i, p in enumerate(passages) if any(e.matches(p) for e in item.expected)), None)
        result = ItemResult(question=item.question, unanswerable=item.unanswerable, rank=rank,
                            retrieved=[f"{p.document_name} p.{p.page_start}" for p in passages])
        if research is not None:
            answer = research.answer(ResearchQuery(user_id=user_id, course_id=course_id, question=item.question),
                                     passages)
            result.answer_status = answer.status
            if not item.unanswerable:
                cited = {c.source_id for c in answer.citations}
                result.cited_expected = any(e.matches(p) for p in passages if p.source_id in cited
                                            for e in item.expected)
        results.append(result)

    answerable = [r for r in results if not r.unanswerable]
    unanswerable = [r for r in results if r.unanswerable]

    def share(rows: list[ItemResult], test) -> float | None:  # noqa: ANN001
        return sum(1 for r in rows if test(r)) / len(rows) if rows else None

    report = EvalReport(
        k=k, answerable=len(answerable), unanswerable=len(unanswerable),
        hit_rate=share(answerable, lambda r: r.rank is not None),
        mrr=(sum(1 / r.rank for r in answerable if r.rank) / len(answerable)) if answerable else None,
        not_found_rate=share(unanswerable, lambda r: not r.retrieved), items=results)
    if research is not None:
        report.grounded_rate = share(answerable, lambda r: r.answer_status in ("grounded", "partially_grounded")
                                     and bool(r.cited_expected))
        report.abstention_rate = share(unanswerable, lambda r: r.answer_status == "not_found")
    return report