"""Evaluate retrieval (and optionally answers) for one of your courses against a labelled question set.

Usage:
    python scripts/eval_rag.py --email you@example.com --course "Algorithms" --dataset my_questions.jsonl
    python scripts/eval_rag.py ... --with-answers      # also calls the LLM for each question

Dataset format (JSON Lines), one question per line:
    {"question": "Which traversal uses a queue?", "expected": [{"document": "Lecture 4.pdf", "page": 1}]}
    {"question": "What does memoisation store?", "expected": [{"document": "Lecture 4.pdf"}]}
    {"question": "Who won the 2018 World Cup?", "unanswerable": true}

See scripts/eval_example.jsonl. The exit code is 1 when the hit rate is below --min-hit-rate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config.settings import Settings  # noqa: E402
from app.container import build_container  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.services.evaluation import evaluate, load_items  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--email", required=True, help="the account that owns the course")
    parser.add_argument("--course", required=True, help="course name, exactly as shown in the app")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("-k", type=int, default=None, help="passages per question (default: RETRIEVAL_TOP_K)")
    parser.add_argument("--with-answers", action="store_true", help="also generate answers with the LLM")
    parser.add_argument("--min-hit-rate", type=float, default=0.8)
    parser.add_argument("--verbose", action="store_true", help="print every question's result")
    args = parser.parse_args()

    settings = Settings()
    configure_logging("WARNING")
    container = build_container(settings)
    user = container.repos.users.find_by_email(args.email)
    if user is None:
        print(f"No account with email {args.email}", file=sys.stderr)
        return 2
    course = next((c for c in container.repos.courses.list(user.id) if c.name == args.course), None)
    if course is None:
        print(f"No course named {args.course!r} for {args.email}", file=sys.stderr)
        return 2

    items = load_items(args.dataset)
    k = args.k or settings.retrieval_top_k
    report = evaluate(container.retrieval, str(user.id), str(course.id), items, k=k,
                      research=container.research_agent if args.with_answers else None)
    if args.verbose:
        for r in report.items:
            outcome = ("NOT FOUND ✓" if not r.retrieved else "retrieved ✗") if r.unanswerable else \
                (f"rank {r.rank}" if r.rank else "missed ✗")
            extra = f" | answer: {r.answer_status}" if r.answer_status else ""
            print(f"- {r.question[:70]:70} {outcome}{extra}")
            if not r.unanswerable and not r.rank:
                print(f"    retrieved: {', '.join(r.retrieved) or 'nothing'}")
        print()
    print(report.summary())
    print(f"\nThreshold RETRIEVAL_MIN_SCORE={settings.retrieval_min_score}, model {settings.embedding_model}")
    return 0 if report.hit_rate is None or report.hit_rate >= args.min_hit_rate else 1


if __name__ == "__main__":
    raise SystemExit(main())