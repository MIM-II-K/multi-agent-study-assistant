# Multi-Agent AI Study Assistant

A study app that works from **your own course materials**. Upload lecture PDFs, ask questions and get answers with page citations, practise with generated quizzes, track topic-level performance and get a personalised revision plan.

Four specialised agents (Research, Quiz, Performance Analysis, Study Planner) are coordinated by a LangGraph orchestrator. MongoDB Atlas stores the data, FAISS provides semantic search, Google Gemini is the LLM, and Streamlit provides the interface.

## Status

| Phase | Scope | State |
| --- | --- | --- |
| 1. Foundation | Settings, logging, MongoDB schema and repositories, LLM abstraction (Gemini), authentication | ✅ Done |
| 2. Document processing | Courses and topics, PDF upload and validation, extraction, cleaning, chunking, embeddings, topic tagging, persistent self-healing FAISS index, retrieval with page citations | ✅ Done |
| 3. Research Agent | LangGraph orchestrator (validation, routing, retries, fallbacks, tracing), Research Agent with citation-checked grounded answers, Research Assistant chat with saved conversations, RAG evaluation script | ✅ Done |
| 4. Quiz Agent | Quizzes generated from your notes with quality checks and no repeats, code-only grading with explanations and sources, retakes, Quiz Centre with history | ✅ Done |
| 5. Performance Analysis Agent | Per-topic accuracy, confidence, trend and status computed in code, rule-based insights with optional AI-written ones checked against the numbers, reproducible snapshots, Progress page | ✅ Done |
| 6. Study Planner Agent | Revision plans of up to 28 days scheduled in code from your progress, time and exam date, spaced reviews, reading from your own pages, optional AI wording, versioned updates after each quiz, Study plan page | ✅ Done |
| 7. Orchestrator workflows | Remaining workflows and cross-agent chat | Next |
| 8–10 | Full UI, QA, Railway deployment | Planned |

The design is in [docs/architecture.md](docs/architecture.md), and decisions are recorded in [docs/adr/](docs/adr/).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # Linux only: CPU build
pip install -r requirements-dev.txt
cp .env.example .env                                    # then fill in MONGODB_URI and LLM_API_KEY
python scripts/init_db.py                               # creates collections, validators and indexes
streamlit run app/main.py                               # http://localhost:8501
```

`requirements.txt` already lists every dependency the finished project needs, so it doesn't change between phases.

Step-by-step instructions for MongoDB Atlas and the Gemini API key are in [docs/setup.md](docs/setup.md). After you sign in, open **System status** to confirm that the database is ready and to send a test request to Gemini.

Then create a course with a few topics on **Courses**, upload a lecture PDF on **Documents**, and ask questions on **Research Assistant**. Answers cite the document and page they come from. On **Quiz Centre**, generate a quiz for some topics, take it, and review each answer with its explanation and sources. **Progress** then shows your accuracy, confidence and trend per topic, with insights on what to work on, and **Study plan** turns that into a day-by-day revision plan that updates after each quiz. The embedding model (~130 MB) downloads on first use.

To measure retrieval quality on your own notes, write a few labelled questions (see `scripts/eval_example.jsonl`) and run:

```bash
python scripts/eval_rag.py --email you@example.com --course "Algorithms" --dataset my_questions.jsonl --verbose
```

## Tests

```bash
pytest                 # unit, isolation and end-to-end UI tests (in-memory DB, fake LLM)
pytest -m mongo        # validators and indexes on a real MongoDB (needs MONGODB_URI_TEST)
RUN_LLM_TESTS=1 pytest -m llm   # live Gemini calls (needs LLM_API_KEY; about 7 requests, see docs/setup.md on limits)
RUN_EMBEDDING_TESTS=1 pytest -m embeddings   # downloads bge-small and checks it ranks the right passage first
```

The default suite needs no network access. The real-service suites are skipped unless you opt in as shown. On Windows PowerShell, set a variable first, for example `$env:RUN_LLM_TESTS=1; pytest -m llm`.

## Project layout

```text
app/
  config/        settings (Pydantic Settings, .env)
  core/          logging with redaction, errors, clock, ids
  database/      client, $jsonSchema validators, indexes, setup
  models/        documents as stored in MongoDB
  schemas/       request/response shapes that cross boundaries
  repositories/  one per collection; every query is scoped by user_id
  llm/           provider-independent interface, Gemini adapter, FakeLLM, structured output
  processing/    PDF extraction, cleaning, chunking, embeddings, topic tagging, MMR, FAISS store, file store
  security/      password hashing, sessions, upload validation, prompt-injection scanner
  services/      users, courses, documents (ingestion), index consistency, retrieval, research, quiz, performance, plans, evaluation
  agents/        Research, Quiz, Performance Analysis and Study Planner Agents, the statistics and scheduling cores, prompts
  orchestrator/  LangGraph state, graph, routing and per-node tracing
  ui/            Streamlit pages
  container.py   dependency wiring
scripts/         init_db.py, eval_rag.py (+ eval_example.jsonl)
tests/           unit/, agents/ (agents and orchestrator), integration/ (real services), e2e/ (Streamlit AppTest)
```

## License

MIT