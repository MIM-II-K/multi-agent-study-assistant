"""Settings, logging redaction, clock, ids and password policy."""

from __future__ import annotations

import json
import logging
from datetime import timedelta

import pytest
from bson import ObjectId
from pydantic import ValidationError

from app.config.settings import Settings
from app.core.clock import FixedClock, ensure_utc
from app.core.errors import NotFoundError
from app.core.ids import parse_object_id
from app.core.logging import REDACTED, JsonFormatter, redact_text
from app.security.passwords import check_password_policy, hash_password, verify_password
from tests.conftest import T0


class TestSettings:
    def test_defaults_and_secret_hidden(self) -> None:
        s = Settings(_env_file=None, llm_api_key="AIza" + "x" * 35)  # type: ignore[call-arg]
        assert s.llm_provider == "gemini"
        assert "AIza" not in repr(s)
        assert s.indexes_dir == s.data_dir / "indexes"

    def test_blank_api_key_becomes_none(self) -> None:
        assert Settings(_env_file=None, llm_api_key="  ").llm_api_key is None  # type: ignore[call-arg]

    def test_mongomock_only_in_test_env(self) -> None:
        with pytest.raises(ValidationError, match="mongomock"):
            Settings(_env_file=None, app_env="dev", mongodb_uri="mongomock://x")  # type: ignore[call-arg]

    @pytest.mark.parametrize("overrides, message", [
        ({"llm_provider": "fake"}, "fake"),
        ({"llm_api_key": None}, "LLM_API_KEY"),
        ({"auth_bcrypt_rounds": 10}, "BCRYPT"),
    ])
    def test_prod_guards(self, overrides: dict, message: str) -> None:
        base = {"app_env": "prod", "llm_api_key": "k", "mongodb_uri": "mongodb+srv://u:p@h/"}
        with pytest.raises(ValidationError, match=message):
            Settings(_env_file=None, **{**base, **overrides})  # type: ignore[call-arg]

    def test_reads_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_MODEL", "gemini-test-model")
        monkeypatch.setenv("AUTH_LOCKOUT_MINUTES", "30")
        s = Settings(_env_file=None)  # type: ignore[call-arg]
        assert (s.llm_model, s.auth_lockout_minutes) == ("gemini-test-model", 30)


class TestRedaction:
    @pytest.mark.parametrize("raw, secret", [
        ("mongodb+srv://alice:s3cretPW@cluster0.abc.mongodb.net/db", "s3cretPW"),
        ("key=AIza" + "A1b2C3d4" * 4 + "xyz", "AIza" + "A1b2C3d4" * 4 + "xyz"),
        ("Authorization: Bearer abc.def.ghi", "abc.def.ghi"),
        ("hash $2b$12$" + "a" * 53, "a" * 53),
        ('{"x-goog-api-key": "plainkey123"}', "plainkey123"),
    ])
    def test_text_patterns(self, raw: str, secret: str) -> None:
        cleaned = redact_text(raw)
        assert secret not in cleaned and REDACTED in cleaned

    def test_formatter_redacts_extra_and_message(self) -> None:
        record = logging.LogRecord("t", logging.INFO, __file__, 1,
                                   "connecting to mongodb://u:pw123@h:27017", None, None)
        record.password = "hunter2"
        record.nested = {"api_key": "k", "ok": "fine"}
        out = json.loads(JsonFormatter().format(record))
        assert "pw123" not in out["msg"]
        assert out["password"] == REDACTED
        assert out["nested"] == {"api_key": REDACTED, "ok": "fine"}


class TestClockAndIds:
    def test_fixed_clock_advances_and_truncates_to_ms(self) -> None:
        c = FixedClock(T0.replace(microsecond=123456))
        assert c.now().microsecond == 123000
        c.advance(timedelta(minutes=5))
        assert c.now() - T0 == timedelta(minutes=5, microseconds=123000)

    def test_naive_datetime_rejected(self) -> None:
        with pytest.raises(ValueError, match="naive"):
            ensure_utc(T0.replace(tzinfo=None))

    def test_parse_object_id(self) -> None:
        oid = ObjectId()
        assert parse_object_id(str(oid)) == oid
        with pytest.raises(NotFoundError):
            parse_object_id("not-an-id")


class TestPasswords:
    def test_hash_and_verify(self) -> None:
        h = hash_password("correct horse 1", rounds=4)
        assert verify_password("correct horse 1", h)
        assert not verify_password("wrong horse 1", h)
        assert not verify_password("x" * 100, h)

    @pytest.mark.parametrize("pw, ok", [
        ("short1", False), ("onlyletters", False), ("1234567890", False),
        (" leadingspace1", False), ("a1" * 40, False), ("goodpassword1", True), ("pässwörd-ünï-1", True),
    ])
    def test_policy(self, pw: str, ok: bool) -> None:
        assert (check_password_policy(pw) == []) is ok