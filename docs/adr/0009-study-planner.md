# ADR 0009: Study Planner Agent

- **Status:** Accepted (2026-11-28)

## Workflows

- `generate_plan` and `update_plan`: `validate_request → analyse_performance → plan_study → finalize`. Fresh statistics come first, without an LLM call.
- `submit_quiz`: `… → analyse_performance → plan_study → finalize` only when the course has an active plan that hasn't ended (`validate_request` checks). Otherwise the path is unchanged from Phase 5.

## The schedule is code (`app/agents/planner_scheduler.py`)

- **Priority score per topic.** 1 − the Wilson lower bound, +0.2 for a weak status; untested topics count 0.5. Then +0.3 if declining, −0.1 if improving, and up to +0.3 for time since last practice (full after 14 days); minimum 0.1. A first version gave untested topics more weight than proven weaknesses; a trial run showed a topic at 20% getting less time than topics never tested, so a weak status now outranks uncertainty.
- **Days.** The chosen weekdays from the start date, for 1–28 days, never past the course's exam date.
- **Each day.** Spaced reviews due that day are booked first (15 minutes). The rest is split into sessions: 30 minutes, or longer (up to 90) when the daily budget would otherwise mean many sessions per topic. Each session goes to the topic furthest below its share of the time (score / sum of scores). A topic gets one session a day unless it is a whole session behind its share; a test caught that, without this exception, a weak topic's review blocked its main session and capped its share.
- **Activities.** Untested topics: read → quiz → summarise. Weak: read → review mistakes → quiz. Declining: review mistakes → quiz. Developing: quiz → summarise. Strong: quiz. The last two study days before an exam are quizzes.
- **Spaced reviews.** Weak and untested topics get 15-minute reviews 1, 3 and 7 days after they are first studied (on the next study day on or after each).
- **Resources.** For each topic, the page ranges of the chunks tagged with it, merged per document, most material first. Reading and review sessions rotate through them.
- **Rationale.** Written in code from the same numbers: each topic's state, minutes and share of the time, plus lines for spaced reviews, the exam date and the student's goals for the course.

## Wording

The objectives and activity descriptions are templates by default, so a plan costs nothing. With "Write the activities with AI", one request rewrites them for the fixed slots. Each rewrite is checked: it must name a known slot and stay within length, and every number in it must be the slot's minutes, one of its page numbers, or 5 (the quiz size), so it can't invent pages. Failures keep the template. If the request fails (or the quota is used up), the plan is built with the templates and a warning.

## Versions and updates

- **Versions.** Creating or updating inserts a new version and supersedes the previous one. The repository guarantees one active plan per course.
- **What an update keeps.** Every item already started, done or skipped, and every past item, is kept unchanged. Only upcoming untouched items are rescheduled, within the same window, minutes and weekdays, from the latest statistics. Kept minutes on a day are subtracted from that day's budget.
- **Change summary.** Written in code: how many sessions were rescheduled and kept, and the upcoming minutes per topic before → after.
- **Ended plans.** A plan whose end date has passed is not updated. The page asks for a new one.
- **After a quiz.** A planner failure after a quiz submission only adds a warning; the grade and progress are already saved.

## Not done (yet)

- Goals appear in the rationale but don't change the schedule. Only the exam date does.
- Days are calendar days in the student's time zone (`preferences.timezone`; UTC if the zone is unknown). There's no time-of-day scheduling.