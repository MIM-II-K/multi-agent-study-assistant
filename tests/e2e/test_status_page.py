"""The System status page renders and its LLM connection test reports the reply."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest


def _status_app() -> None:
    import mongomock

    from app.config.settings import Settings
    from app.container import build_container
    from app.ui.pages import system_status

    settings = Settings(_env_file=None, app_env="test", mongodb_uri="mongomock://x", llm_provider="fake",
                        auth_bcrypt_rounds=4)
    db = mongomock.MongoClient(tz_aware=True)["status"]
    system_status.render(build_container(settings, db=db))


def test_status_page_and_llm_check() -> None:
    at = AppTest.from_function(_status_app, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Collections ready"] == "10 / 10"
    assert metrics["Provider"] == "fake" and metrics["API key"] == "missing"
    next(b for b in at.button if b.label == "Test the LLM connection").click()
    at.run()
    assert not at.exception, at.exception
    assert at.success and at.success[0].value.startswith("Model replied:")