# Multi-Agent AI Study Assistant

A study app that works from **your own course materials**. Upload lecture PDFs, ask questions and get answers with page citations, practise with generated quizzes, track topic-level performance and get a personalised revision plan.

Four specialised agents (Research, Quiz, Performance Analysis, Study Planner) are coordinated by a LangGraph orchestrator. MongoDB Atlas stores the data, FAISS provides semantic search, Google Gemini is the LLM, and Streamlit provides the interface.

## Status

| Phase | Scope | State |
| --- | --- | --- |
| 1. Foundation | Settings, logging, MongoDB schema and repositories, LLM abstraction (Gemini), authentication | ✅ Done |
| 2. Document processing | Courses and topics, PDF upload and validation, extraction, cleaning, chunking, embeddings, topic tagging, persistent self-healing FAISS index, retrieval with page citations | ✅ Done |
| 3. Research Agent | LangGraph orchestrator, grounded answers with citations, chat | Next |
| 4–7 | Quiz, Performance and Planner agents; complete workflows | Planned |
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

Then create a course with a few topics on **Courses**, upload a lecture PDF on **Documents**, and use **Check what the assistant can find** to see which passages, documents and pages match a question. The embedding model (~130 MB) downloads on first use.

## Tests

```bash
pytest                 # unit, isolation and end-to-end UI tests (in-memory DB, fake LLM)
pytest -m mongo        # validators and indexes on a real MongoDB (needs MONGODB_URI_TEST)
pytest -m llm          # one live Gemini call, plain and structured (needs LLM_API_KEY)
RUN_EMBEDDING_TESTS=1 pytest -m embeddings   # downloads bge-small and checks it ranks the right passage first
```

The default suite needs no network access. The real-service suites are skipped automatically when their credentials are not set.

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
  services/      users, courses, documents (ingestion), index consistency, retrieval
  ui/            Streamlit pages
  container.py   dependency wiring
scripts/         init_db.py
tests/           unit/, integration/ (real services), e2e/ (Streamlit AppTest)
```

## License

MIT