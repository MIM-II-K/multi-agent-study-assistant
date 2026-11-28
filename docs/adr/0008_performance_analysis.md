# ADR 0008: Performance Analysis Agent

- **Status:** Accepted (2026-11-28)

## Workflows

- `submit_quiz`: `validate_request → grade_quiz → analyse_performance → finalize`. A refused or failed submission skips the analysis. The response carries the grade as `result` and the updated report as `performance`.
- `analyse_performance`: `validate_request → analyse_performance → finalize`. The Progress page uses it, with `generate_insights` set when the student asks for AI-written insights.

## Statistics, all in code (`app/agents/performance_stats.py`, version `perf-v1`)

- **Accuracy and confidence.** Per topic: questions, correct, accuracy, and the Wilson 95% lower bound, a cautious estimate that stops 3 out of 3 from looking as good as 30 out of 30.
- **Status.** A topic needs at least 5 questions. Weak means a lower bound below 0.5; strong means at least 0.75; anything in between is developing.
- **Trend.** The least-squares slope of the topic's per-attempt accuracy over at least 3 attempts. Beyond ±0.05 per attempt counts as improving or declining. The slope is rounded to 6 decimals first: a slope of exactly −0.05 came out as −0.0500000004 and was wrongly called "declining" (a test caught this).
- **Recent accuracy** pools the last 3 counted attempts that included the topic.
- **Retakes don't count towards accuracy, confidence, trend or status.** Only the first attempt at each quiz does, because a retake comes after the answers were shown. Retakes still count as practice for "last practised". This settles the question left open in ADR 0007.
- **Skipped questions count as wrong.** Skipping hard questions must not raise accuracy.
- **Only the course's current topics are reported.** Questions on removed topics are ignored, so the overall figures always agree with the topic table.
- **No window option yet.** The architecture's `window_days` is not implemented: recent accuracy and the trend already show recent change, and every snapshot stays reproducible from its attempts alone.

## Insights

- **Rule-based by default.** Insights are written in code: weakness, decline, coverage gap, practice more, improvement and strength, at most 5. They are free, always correct, and also the fallback.
- **AI-written on request.** The LLM receives only the computed statistics (topic ids and names, the metrics, status and trend), never document text, questions or answers. It returns insights with `evidence`. Each insight is checked:
  - its topic exists; a course-level insight can only be `practice_more`;
  - its kind matches the topic: weakness needs a weak status, strength a strong status, improvement and decline the matching trend, and a coverage gap needs zero questions;
  - every evidence metric exists, with the computed value (within 0.0051 for fractions, exact for counts), and the computed value is what gets stored;
  - any percentage in the text is within one point of one of its evidence fractions.
- **Failures fall back.** Insights that fail the checks are dropped. If none survive, the rule-based insights are kept with a warning. If the LLM itself fails after retries (or the quota is used up, which is not retried), the analysis is redone without it and the response is `partial` with a warning.
- **Cost.** Grading and the analysis after it never call the LLM; AI insights cost one request when asked for. Which kind is shown is recorded in the snapshot's `insights_source`.

## Snapshots and reproducibility

Every analysis inserts a `performance_summaries` snapshot with the algorithm version and the last attempt it covered. `verify` re-runs the statistics on exactly those attempts and compares; a test checks this, including detecting a tampered snapshot. Opening the Progress page reuses the latest snapshot while it is current (no newer attempt and the same topics), so browsing saves nothing and costs nothing.

## Consequences

- AI-written insights are replaced by rule-based ones after the next quiz, until the student asks again. That is deliberate: generating them on every submission would spend a request per quiz.
- The checks guarantee the numbers in an insight are right, not that its advice is good. The advice is kept to one or two sentences tied to a single topic.