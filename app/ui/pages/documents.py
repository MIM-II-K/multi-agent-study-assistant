"""Document management: upload and index PDFs, see their status, re-index or delete them, test search."""

from __future__ import annotations

import streamlit as st

from app.container import AppContainer
from app.core.errors import AppError
from app.models.document import Document
from app.security.session import AuthSession

STATUS_LABEL = {
    "uploaded": "⏳ Uploaded", "processing": "⚙️ Processing", "indexed": "✅ Indexed",
    "ocr_required": "🖼️ Needs OCR", "failed": "❌ Failed", "deleted": "Deleted",
}


def course_picker(container: AppContainer, session: AuthSession) -> str | None:
    """Shared course selector; remembers the choice across pages."""
    courses = container.repos.courses.list(session.user_id)
    if not courses:
        st.info("Create a course first on the **Courses** page.")
        return None
    ids = [str(c.id) for c in courses]
    current = st.session_state.get("selected_course")
    index = ids.index(current) if current in ids else 0
    chosen = st.selectbox("Course", ids, index=index, format_func=lambda cid: next(
        c.name for c in courses if str(c.id) == cid), key="course_picker")
    st.session_state["selected_course"] = chosen
    return chosen


def _ensure_embedder(container: AppContainer) -> bool:
    try:
        with st.spinner("Loading the embedding model (the first time can take a minute)…"):
            _ = container.embedder
    except Exception:
        st.error("The embedding model could not be loaded. Check EMBEDDING_MODEL and your internet connection "
                 "(the model is downloaded once and then cached).")
        return False
    return True


def _upload_section(container: AppContainer, session: AuthSession, course_id: str) -> None:
    st.subheader("Upload lecture notes")
    s = container.settings
    upload_key = f"uploader_{st.session_state.get('uploader_nonce', 0)}"
    files = st.file_uploader(f"PDF files (up to {s.upload_max_mb} MB and {s.upload_max_pages} pages each)",
                             type=["pdf"], accept_multiple_files=True, key=upload_key)
    if not st.button("Upload and index", type="primary", disabled=not files):
        return
    results: list[tuple[str, str]] = []
    for file in files or []:
        bar = st.progress(0.0, text=f"{file.name}: starting")

        def report(fraction: float, message: str, name: str = file.name, progress_bar=bar) -> None:  # noqa: ANN001
            progress_bar.progress(min(max(fraction, 0.0), 1.0), text=f"{name}: {message}")

        try:
            result = container.documents.upload(session.user_id, course_id, file.name, file.getvalue(),
                                                progress=report)
        except AppError as exc:
            results.append(("error", f"{file.name}: {exc.user_message}"))
        else:
            kind = {"indexed": "success", "ocr_required": "warning", "failed": "error"}.get(
                result.document.status, "info")
            results.append(("info" if not result.created else kind, result.message))
        bar.empty()
    st.session_state["upload_results"] = results
    st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
    st.rerun()


def _document_row(container: AppContainer, session: AuthSession, doc: Document, topic_names: dict[str, str]) -> None:
    with st.container(border=True):
        top = st.columns([4, 2, 1, 1])
        top[0].markdown(f"**{doc.original_filename}**")
        top[0].caption(f"Uploaded {doc.created_at:%Y-%m-%d %H:%M} UTC · {doc.page_count} pages · "
                       f"{doc.chunk_count} passages")
        top[1].write(STATUS_LABEL.get(doc.status, doc.status))
        if top[2].button("Re-index", key=f"re_{doc.id}", help="Process the stored file again"):
            with st.spinner(f"Re-indexing {doc.original_filename}…"):
                try:
                    updated = container.documents.reindex(session.user_id, str(doc.id))
                except AppError as exc:
                    st.session_state["upload_results"] = [("error", exc.user_message)]
                else:
                    st.session_state["upload_results"] = [
                        ("success" if updated.status == "indexed" else "warning",
                         f"Re-indexed “{doc.original_filename}”: {STATUS_LABEL[updated.status]}.")]
            st.rerun()
        if top[3].button("Delete", key=f"del_{doc.id}"):
            st.session_state[f"confirm_{doc.id}"] = True
        if st.session_state.get(f"confirm_{doc.id}"):
            st.warning(f"Delete “{doc.original_filename}” and its index entries?")
            yes, no = st.columns(2)
            if yes.button("Yes, delete", key=f"yes_{doc.id}", type="primary"):
                container.documents.delete(session.user_id, str(doc.id))
                st.session_state.pop(f"confirm_{doc.id}", None)
                st.session_state["upload_results"] = [("success", f"Deleted “{doc.original_filename}”.")]
                st.rerun()
            if no.button("Cancel", key=f"no_{doc.id}"):
                st.session_state.pop(f"confirm_{doc.id}", None)
                st.rerun()
        if doc.error:
            st.caption(f"⚠️ {doc.error}")
        if doc.topic_ids:
            st.caption("Topics: " + ", ".join(topic_names.get(t, t) for t in doc.topic_ids))


def _search_section(container: AppContainer, session: AuthSession, course_id: str) -> None:
    st.subheader("Check what the assistant can find")
    st.caption("Search your indexed notes directly. The Research Assistant (next phase) answers from these passages.")
    with st.form("search_form"):
        query = st.text_input("Search query", placeholder="e.g. Which graph traversal uses a queue?")
        if not st.form_submit_button("Search"):
            return
    try:
        result = container.retrieval.search(session.user_id, course_id, query)
    except AppError as exc:
        st.error(exc.user_message)
        return
    if result.index_rebuilt:
        st.info("The search index was rebuilt from the database before searching.")
    if not result.found:
        st.warning("Nothing in this course's documents matched closely enough.")
        return
    for p in result.passages:
        with st.container(border=True):
            st.markdown(f"**[{p.source_id}] {p.document_name}, {p.pages_label}** · relevance {p.score:.2f}")
            st.write(p.text if len(p.text) <= 700 else p.text[:700] + "…")


def render(container: AppContainer, session: AuthSession) -> None:
    st.title("Documents")
    course_id = course_picker(container, session)
    if course_id is None:
        return
    for kind, message in st.session_state.pop("upload_results", []):
        getattr(st, kind)(message)
    if not _ensure_embedder(container):
        return

    _upload_section(container, session, course_id)

    st.subheader("Your documents")
    try:
        documents = container.documents.list(session.user_id, course_id)
    except AppError as exc:
        st.error(exc.user_message)
        return
    if not documents:
        st.info("No documents in this course yet. Upload a lecture PDF above to get started.")
        return
    course = container.courses.get(session.user_id, course_id)
    topic_names = {t.topic_id: t.name for t in course.topics}
    indexed = sum(d.status == "indexed" for d in documents)
    st.caption(f"{len(documents)} documents · {indexed} indexed · "
               f"{course.vector_index.chunk_count} passages searchable")
    for doc in documents:
        _document_row(container, session, doc, topic_names)

    if indexed:
        _search_section(container, session, course_id)