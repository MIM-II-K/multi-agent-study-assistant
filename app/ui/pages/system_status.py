"""Setup check: database, collections and LLM connectivity. Shows no secrets."""

from __future__ import annotations

import streamlit as st

from app.container import AppContainer
from app.core.errors import AppError
from app.database.client import is_mock
from app.database.schema import ALL_COLLECTIONS
from app.llm.base import ChatMessage, LLMRequest
from app.llm.factory import estimate_cost_usd


def render(container: AppContainer) -> None:
    st.title("System status")
    settings = container.settings

    st.subheader("Database")
    present = set(container.db.list_collection_names())
    missing = [c for c in ALL_COLLECTIONS if c not in present]
    col1, col2, col3 = st.columns(3)
    col1.metric("Database", settings.mongodb_db)
    col2.metric("Collections ready", f"{len(ALL_COLLECTIONS) - len(missing)} / {len(ALL_COLLECTIONS)}")
    col3.metric("Backend", "in-memory (test)" if is_mock(container.db) else "MongoDB")
    if missing:
        st.warning(f"Missing collections: {', '.join(missing)}. Run `python scripts/init_db.py`.")

    st.subheader("Embeddings and search index")
    col1, col2, col3 = st.columns(3)
    col1.metric("Embedding provider", settings.embedding_provider)
    col2.metric("Embedding model", settings.embedding_model if settings.embedding_provider != "hashing"
                else "hashing (test)")
    col3.metric("Index folder", "present" if settings.indexes_dir.exists() else "not created yet")
    st.caption(f"Chunks: {settings.chunk_size_tokens} tokens with {settings.chunk_overlap_tokens} overlap · "
               f"relevance threshold {settings.retrieval_min_score}")

    st.subheader("Language model")
    col1, col2, col3 = st.columns(3)
    col1.metric("Provider", settings.llm_provider)
    col2.metric("Model", settings.llm_model)
    col3.metric("API key", "configured" if settings.llm_api_key else "missing")
    if st.button("Test the LLM connection"):
        with st.spinner("Sending a short test request…"):
            try:
                response = container.llm.complete(LLMRequest(
                    system="You are a connectivity check. Reply with exactly: OK",
                    messages=[ChatMessage(role="user", content="Reply with OK.")],
                    max_tokens=256, purpose="system.ping"))
            except AppError as exc:
                st.error(f"{exc.user_message} ({exc.code})")
            else:
                cost = estimate_cost_usd(response.usage, settings)
                st.success(f"Model replied: {response.text.strip()[:80]!r}")
                st.caption(f"Model {response.model} · {response.latency_ms} ms · "
                           f"tokens in/out: {response.usage.prompt_tokens if response.usage else '?'}/"
                           f"{response.usage.completion_tokens if response.usage else '?'} · "
                           f"estimated cost: {'unknown' if cost is None else f'${cost:.6f}'}")