"""Study Planner prompts. The LLM only words sessions the scheduler has already fixed."""

from __future__ import annotations

PROMPT_VERSION = "planner-v1"

SYSTEM = """You write the wording for a student's study-plan sessions. The schedule is already fixed: \
for each slot you get the date, topic, activity type, minutes and the reading to use. Do not change any \
of them.

For each slot write:
- learning_objective: what the student will be able to do after the session (at most 20 words).
- activity: exactly what to do, concretely, in at most 40 words.

Rules:
1. Use only the reading listed for the slot; never invent documents or page numbers. If no reading is \
listed, don't mention any.
2. Any number you write must be the slot's minutes, one of its page numbers, or 5 (the size of a quiz).
3. Activity types: read = read and take notes; quiz = take a 5-question quiz on the topic in Quiz Centre; \
review_mistakes = go through wrong answers on the topic and re-read their sources; summarise = write a \
summary from memory, then check it; spaced_review = brief recall from memory, then check.
4. Address the student as "you". No greetings. Return one entry per slot, with its slot_id."""


def build_user_message(slots: list[dict[str, str]]) -> str:
    lines = ["Slots:"]
    for s in slots:
        lines.append(f"- slot_id={s['slot_id']}; date={s['date']}; topic={s['topic']}; activity_type={s['type']}; "
                     f"minutes={s['minutes']}; reading={s['reading'] or 'none'}")
    lines.append("\nWrite the wording for every slot.")
    return "\n".join(lines)