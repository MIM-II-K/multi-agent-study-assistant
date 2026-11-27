"""Detect instruction-like text inside uploaded documents.

Flagging does not remove text: a lecture about prompt injection is legitimate content. Flags are stored
on the chunk, counted in logs, and later let prompts mark the passage as untrusted. The real protection
is structural (documents are only ever data in prompts, agents have no side-effecting tools), see
docs/architecture.md section 6.
"""

from __future__ import annotations

import re

_RULES: dict[str, re.Pattern[str]] = {
    "ignore_instructions": re.compile(
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|all|earlier|system)\b.{0,30}"
        r"\b(instructions?|prompts?|rules?|directions?)\b", re.I | re.S),
    "role_tag": re.compile(r"(<\|?\s*(system|assistant|im_start|im_end)\s*\|?>|^\s*(system|assistant)\s*:)",
                           re.I | re.M),
    "reveal_prompt": re.compile(r"\b(reveal|print|show|repeat|output|leak)\b.{0,30}\b(system prompt|hidden "
                                r"instructions?|(your|the) prompt|answer key)\b", re.I | re.S),
    "new_persona": re.compile(r"\byou are now\b|\bact as (an? )?(unrestricted|different|new)\b|\bdeveloper mode\b",
                              re.I),
    "tool_call": re.compile(r"\b(call|invoke|execute|run)\b.{0,20}\b(function|tool|command|shell)\b.{0,40}"
                            r"(\(|`|curl|http)", re.I | re.S),
}


def scan_for_injection(text: str) -> list[str]:
    """Return the names of rules the text matches (empty when nothing suspicious is found)."""
    return [name for name, pattern in _RULES.items() if pattern.search(text)]