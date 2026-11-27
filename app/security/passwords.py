"""Password hashing and policy.

bcrypt only uses the first 72 bytes of a password (bcrypt 5 raises instead of silently truncating),
so the policy rejects longer passwords rather than pre-hashing them.
"""

from __future__ import annotations

import bcrypt

MIN_LENGTH = 10
MAX_BYTES = 72


def check_password_policy(password: str) -> list[str]:
    """Return human-readable problems; an empty list means the password is acceptable."""
    problems: list[str] = []
    if len(password) < MIN_LENGTH:
        problems.append(f"Use at least {MIN_LENGTH} characters.")
    if len(password.encode("utf-8")) > MAX_BYTES:
        problems.append(f"Use at most {MAX_BYTES} bytes (about {MAX_BYTES} plain characters).")
    if not any(c.isalpha() for c in password) or not any(c.isdigit() for c in password):
        problems.append("Include at least one letter and one number.")
    if password.strip() != password:
        problems.append("Do not start or end with a space.")
    return problems


def hash_password(password: str, *, rounds: int = 12) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=rounds)).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    encoded = password.encode("utf-8")
    if len(encoded) > MAX_BYTES:
        return False
    try:
        return bcrypt.checkpw(encoded, password_hash.encode("ascii"))
    except ValueError:
        return False


class DummyHash:
    """A real hash checked when the email is unknown, so response time does not reveal which emails exist."""

    def __init__(self, rounds: int) -> None:
        self._hash = hash_password("dummy-password-0", rounds=rounds)

    def verify(self, password: str) -> None:
        verify_password(password, self._hash)