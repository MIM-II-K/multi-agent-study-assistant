# Setup

## 1. Python environment

You need Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env
```

## 2. MongoDB Atlas (free M0 cluster)

1. Sign in at https://cloud.mongodb.com and create a project.
2. **Create cluster → M0 (Free)**. Pick a region close to you and to your deployment host.
3. **Database Access → Add New Database User.** Choose password authentication and the role *Read and write to any database*. Save the password somewhere safe.
4. **Network Access → Add IP Address.** Add your current IP for local development. For Railway, outbound IPs are not fixed on most plans, so you will need `0.0.0.0/0`. That is acceptable only because the database user has a strong password; revisit this for real production use.
5. **Connect → Drivers → Python.** Copy the connection string into `.env`:
   ```
   MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
   MONGODB_DB=study_assistant
   ```
   If the password contains special characters such as `@`, `:` or `/`, URL-encode them.
6. Create the collections, validators and indexes:
   ```bash
   python scripts/init_db.py
   ```
   The app also does this on startup, so the script is only needed for a first check or after a schema change.

**Optional: real-MongoDB tests.** Set `MONGODB_URI_TEST` to the same cluster and run `pytest -m mongo`. The tests create and then drop a database named `sa_test_<random>`, so they never touch `study_assistant`.

## 3. Google Gemini API key

1. Open https://aistudio.google.com/apikey and create an API key.
2. Put it in `.env`:
   ```
   LLM_PROVIDER=gemini
   LLM_MODEL=gemini-3.8-flash
   LLM_API_KEY=<your key>
   ```
   Model codes change over time. Check https://ai.google.dev/gemini-api/docs/models and use any current text model.
3. Optionally, set `LLM_INPUT_PRICE_PER_MTOK` and `LLM_OUTPUT_PRICE_PER_MTOK` (USD per million tokens, from the Gemini pricing page). The analytics then show estimated costs; otherwise cost is reported as *unknown*.
4. Check the key with `pytest -m llm`, or sign in to the app and use **System status → Test the LLM connection**.

## 4. Embedding model

The default `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5` (about 130 MB) is downloaded from Hugging Face the first time you open the Documents page, then cached in `~/.cache/huggingface`. The Docker image downloads it at build time.

On Linux, install the CPU build of PyTorch **before** the requirements, to avoid about 2 GB of CUDA libraries you don't need:

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

macOS and Windows wheels from PyPI are already CPU builds.

Check the real model with `RUN_EMBEDDING_TESTS=1 pytest -m embeddings`.

## 5. Run

```bash
streamlit run app/main.py
```

Or run everything in Docker, with a local MongoDB container instead of Atlas:

```bash
docker compose up --build
```

## 6. Check retrieval quality on your notes

1. Upload a few real lecture PDFs to a course.
2. Copy `scripts/eval_example.jsonl` and write 15–30 questions your notes answer, each with the document and page where the answer is. Add 5–10 questions the notes cannot answer, marked `"unanswerable": true`.
3. Run the evaluation:
   ```bash
   python scripts/eval_rag.py --email you@example.com --course "Your course" --dataset my_questions.jsonl --verbose
   ```
   Add `--with-answers` to also check that Gemini cites the right sources (this makes one LLM call per question).
4. Tune `RETRIEVAL_MIN_SCORE` if needed:
   - If unanswerable questions still retrieve passages, raise it slightly.
   - If answerable questions come back as not found, lower it.

   The target is a hit rate@6 of at least 80%.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| “The database is not reachable right now” | Your IP is not in Atlas Network Access, or `MONGODB_URI` is wrong |
| “The app could not start because of a configuration problem” | An invalid value in `.env`; the server log names the field |
| “The AI service rejected the configured credentials” | Wrong or revoked `LLM_API_KEY` |
| A Gemini 404 or bad-request error naming the model | `LLM_MODEL` is not a current model code |
| “Too many failed sign-in attempts” | The account is locked for `AUTH_LOCKOUT_MINUTES` (15 by default) |
| “The embedding model could not be loaded” | No internet on the first run, or a wrong `EMBEDDING_MODEL` |
| A document shows “Needs OCR” | The PDF is scanned images. Run OCR (for example, “Make searchable” in Acrobat, or `ocrmypdf`) and upload it again |
| Answers say “not found” for questions your notes do cover | `RETRIEVAL_MIN_SCORE` is too high for your material; check with `scripts/eval_rag.py` |
| An answer is labelled “partial” and shows passages only | Gemini failed after retries (timeouts or rate limits); the passages are still from your notes |
| “The search index was rebuilt” | The index files were missing or out of date (for example, after a redeploy without a volume); it was rebuilt automatically from MongoDB |