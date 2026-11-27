# ADR 0001: Architecture baseline

- **Status:** Accepted (2026-11-25)
- **Context:** The project brief defines four agents, a LangGraph orchestrator, MongoDB, FAISS and Streamlit. A design review found eleven gaps or inconsistencies in it. See [architecture.md](../architecture.md), section 2.

## Decisions

1. **Every request enters the LangGraph graph.** Agents never call each other; the graph moves typed state between them.
2. **The course's topic list is the taxonomy.** Every quiz question carries a `topic_id` from it, and chunks are tagged with topics when they are indexed.
3. **Statistics are computed deterministically.** The Performance Analysis Agent computes all numbers in code. The LLM only phrases insights, which must cite computed figures.
4. **Scheduling is computed deterministically.** The Study Planner's scheduler allocates minutes in code. The LLM writes the objectives and activity wording, with a template fallback.
5. **Study plans are versioned.** A regeneration supersedes the active version and carries completed items forward.
6. **FAISS indexes live on a persistent volume.** They are checked against a manifest when loaded and can be rebuilt from `document_chunks`. A `VectorStore` interface keeps MongoDB Atlas Vector Search available as a later replacement.
7. **UI screens send an explicit `request_type`.** Only free-text chat goes through intent classification: rules first, then the LLM.
8. **A tenth collection, `conversations`, stores chat history.**
9. **Duplicate quiz questions are detected** by a fingerprint of the normalised stem plus an embedding-similarity check.
10. **Services are in-process Python** with Pydantic contracts. There is no REST layer.
11. **Each phase ships a thin Streamlit page.** The LangGraph skeleton starts in Phase 3.

Platform choices: Google Gemini as the LLM, MongoDB Atlas M0 for the database, Railway for deployment.

## Consequences

Deployment needs a host with a persistent volume (Railway volumes). Performance summaries are reproducible. Most workflows can be tested without an LLM.