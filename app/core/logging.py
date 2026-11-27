"""Structured JSON logging with secret redaction.

Two layers of protection:
1. Values of sensitive keys passed via `extra=` (password, api_key, token, ...) are replaced.
2. Every rendered message is scrubbed for credential-shaped strings: URIs with passwords,
   Google API keys, bearer tokens and bcrypt hashes.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

SENSITIVE_KEYS = frozenset(
    {"password", "password_hash", "api_key", "llm_api_key", "token", "secret", "authorization",
     "mongodb_uri", "cookie", "session"}
)
REDACTED = "[REDACTED]"

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # scheme://user:password@host  -> scheme://user:[REDACTED]@host
    (re.compile(r"(?P<scheme>[a-z][a-z0-9+.-]*://)(?P<user>[^:/@\s]+):(?P<pw>[^@/\s]+)@", re.I),
     r"\g<scheme>\g<user>:" + REDACTED + "@"),
    (re.compile(r"AIza[0-9A-Za-z_\-]{35}"), REDACTED),                 # Google API keys
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+"), "Bearer " + REDACTED),
    (re.compile(r"\$2[aby]\$\d{2}\$[./A-Za-z0-9]{53}"), REDACTED),     # bcrypt hashes
    (re.compile(r"(?i)(x-goog-api-key[\"']?\s*[:=]\s*[\"']?)[^\s\"',}]+"), r"\1" + REDACTED),
]

_STANDARD_ATTRS = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


def redact_text(text: str) -> str:
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_value(key: str, value: Any) -> Any:
    if key.lower() in SENSITIVE_KEYS:
        return REDACTED
    if isinstance(value, dict):
        return {k: redact_value(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(key, v) for v in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": redact_text(record.getMessage()),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = redact_value(key, value)
        if record.exc_info:
            payload["exc"] = redact_text(self.formatException(record.exc_info))
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    """Idempotent: safe to call on every Streamlit rerun."""
    root = logging.getLogger()
    root.setLevel(level)
    if any(getattr(h, "_study_assistant", False) for h in root.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler._study_assistant = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    # Third-party libraries are noisy at INFO and can echo request URLs.
    for noisy in ("httpx", "httpcore", "pymongo", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)