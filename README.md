# PDF RAG Chatbot

A local, PDF-grounded chatbot built with Streamlit, ChromaDB, BM25 keyword
search, CrossEncoder reranking, and a Hugging Face language model. It answers
questions from uploaded PDFs and rejects questions when the retrieved evidence
is not relevant enough.

## Retrieval feature status

The requested retrieval improvements are now included in the project:

- [x] **Hybrid search (partial):** Combines ChromaDB vector search with BM25
    keyword search and Reciprocal Rank Fusion (RRF). The implementation is
    functional, while further tuning of ranking quality can still improve it.
- [x] **Semantic reranking:** Reorders retrieved chunks with the
    `cross-encoder/ms-marco-MiniLM-L-6-v2` CrossEncoder model.
- [x] **Query expansion:** Generates LLM-based variations when
    `QUERY_EXPANSION_MODE=llm`, with deterministic synonym fallback.
- [x] **Multi-query retrieval:** Runs expanded queries in parallel, then
    deduplicates and merges their results.
- [x] **Metadata filtering:** Extracts and applies filters for plant, floor,
    asset type, department, machine, document type, and date during retrieval.

## Full stack

```text
User question
        -> Redis cache lookup
    -> [cache hit: validated cited answer]
    -> [cache miss: Chroma + BM25 retrieval]
    -> Reciprocal Rank Fusion
    -> CrossEncoder reranking
    -> Best 3 chunks
    -> Evidence gate
        -> Local Hugging Face LLM
        -> Cited answer
```

### What each layer does

- **PDF parsing:** PyMuPDF extracts text and page numbers from uploaded PDFs.
- **Chunking:** LangChain's recursive splitter divides pages into searchable
    chunks while keeping a configurable overlap.
- **Embeddings:** `BAAI/bge-small-en-v1.5` converts chunks and questions into
    vectors for semantic similarity search.
- **ChromaDB:** Stores chunk text, embeddings, and source-page metadata in the
    persistent `chroma_db/` directory.
- **BM25:** Searches exact terms and identifiers such as `E-1043`; the custom
    tokenizer keeps hyphenated part numbers together.
- **Reciprocal Rank Fusion:** Combines semantic and keyword rankings so both
    meaning and exact wording influence retrieval.
- **CrossEncoder:** Scores the merged question/chunk pairs with
    `cross-encoder/ms-marco-MiniLM-L-6-v2` and improves the final ordering.
- **Top chunks:** Only the three highest-ranked chunks are sent as context to
    keep the prompt focused and reduce generation time.
- **Evidence gate:** Uses the best vector relevance score and
    `MIN_RELEVANCE_SCORE` to reject unrelated questions before LLM generation.
- **Redis cache:** Reuses previously evidence-validated answers before
    retrieval. Cache keys include the corpus version, metadata filters,
    retrieval selection, and retrieval/model settings, so document or
    configuration changes do not reuse stale or incompatible answers.
- **Local LLM:** Qwen generates the answer on the local machine using only the
    selected PDF context.
- **Citations:** The prompt requires source file and page citations after
    claims, for example `(manual.pdf, p.3)`.
- **Retrieval selection:** The chat sidebar can run BM25, RRF, and CrossEncoder
    individually or together. The selection is also included in the Redis
    cache key so answers from another retrieval combination are not reused.
- **Query filters:** Questions can extract explicit `plant`, `floor`, and
    `asset type`, `department`, `machine`, `document type`, and `date` values
    and use them to filter ChromaDB and BM25 results. Date expressions such as
    `after 2024`, `before 2024`, and `between 2022 and 2024` are supported.
    Existing PDFs are automatically refreshed once when the metadata schema
    changes.
- **Query expansion:** The configured answer model can generate a small set of
    search variations while preserving the original query. If the model is
    unavailable, Cognis falls back to deterministic technical synonyms.
- **Multi-query retrieval:** Expanded queries run in parallel, then their
    results are deduplicated and merged before the final context is selected.
- **OCR and tables:** Image-only pages can use optional Tesseract OCR, and
    supported PyMuPDF versions contribute extracted table rows to the index.
- **Providers:** Local Hugging Face generation is the default; an optional
    OpenAI-compatible hosted provider can be selected with environment variables.
- **Enterprise records:** Read-only SQLite records and vendor-neutral SAP/MES
    style dictionaries can be normalized into the same RAG record shape.
- **Controlled tools:** Only registered read-only tools can run, with timeouts;
    write tools remain disabled unless explicitly enabled.

## Project flow

### Ingesting a PDF

1. The user uploads one or more PDFs in Streamlit.
2. PyMuPDF extracts page text.
3. Text is split into overlapping chunks.
4. Chunks are embedded and stored in ChromaDB with source and page metadata.
5. The in-memory BM25 keyword index is rebuilt after ingestion.

Re-ingesting a file removes its old chunks first, preventing duplicates. When
a PDF is deleted, its ChromaDB chunks and BM25 entries are refreshed as well.

### Answering a question

1. Redis checks for an answer bound to the current corpus, filters, and settings.
2. On a cache hit, the previously validated cited answer is returned immediately.
3. On a miss, ChromaDB retrieves semantic candidates.
4. BM25 retrieves exact keyword candidates.
5. Reciprocal Rank Fusion merges both result lists.
6. The CrossEncoder reranks the merged candidates.
7. The best three chunks become the model context.
8. The evidence gate rejects weak or unrelated retrieval results.
9. The local Hugging Face model generates a cited answer.
10. Only successful, evidence-supported answers are cached and saved to chat
     history.

## Setup

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

The embedding model, reranker, and LLM download automatically the first time
they are needed and are then reused from the local Hugging Face cache.

## Run

Start the Streamlit application:

```bash
streamlit run app.py --server.port 8502
```

The application supports PDF upload, ingestion progress, multiple chats,
document deletion, Redis answer caching, and optional Postgres chat history.

## Local login

Cognis requires an account before the chat workspace is shown. Select **Create
account** on the login screen to create a local email/password account, then
sign in with those credentials. Passwords are stored as salted PBKDF2 hashes in
the local `auth.db` SQLite file; plaintext passwords are never saved.

Saved chats are scoped to the signed-in account. This is local application
authentication, not email ownership verification: it does not send emails or
confirm that an address belongs to the person registering it. For internet or
multi-user deployment, put Cognis behind HTTPS and use a production identity
provider with rate limiting and email verification.

CLI ingestion is also available:

```bash
python ingest.py
python ingest.py data/pdfs/example.pdf
```

Run retrieval evaluation against a JSONL file:

```powershell
python evaluate.py evaluation/questions.example.jsonl
```

Evaluation rows may also include an `answer` or `reference_answer` field. When
present, the evaluator generates an answer and reports exact match and token
F1 alongside source hit rate and precision. Use a larger, reviewed dataset of
real questions, expected sources, and reference answers for production
benchmarks.

For scanned PDFs, install Tesseract separately and enable OCR with
`OCR_ENABLED=true`. Optional hosted generation uses `MODEL_PROVIDER=hosted`,
`HOSTED_BASE_URL`, `HOSTED_MODEL`, and `HOSTED_API_KEY`.

Read-only SQL records can be indexed with `ingest_configured_sql_source()`
after setting `SQL_SOURCE_PATH` and a `SELECT`-only `SQL_SOURCE_QUERY`.

## Configuration

The main settings are in `config.py`:

| Setting | Purpose | Default |
| --- | --- | --- |
| `CHUNK_SIZE` | Maximum chunk size in characters | `800` |
| `CHUNK_OVERLAP` | Overlap between chunks | `100` |
| `TOP_K` | Number of final context chunks | `3` |
| `MIN_RELEVANCE_SCORE` | Evidence-gate similarity threshold | `0.45` |
| `HYBRID_ENABLED` | Enable BM25 alongside vector search | `True` |
| `RETRIEVE_CANDIDATES` | Candidate count before reranking | `20` |
| `RERANK_ENABLED` | Enable CrossEncoder reranking | `True` |
| `RERANK_MODEL` | CrossEncoder model name | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `QUERY_EXPANSION_ENABLED` | Enable query expansion | `True` |
| `QUERY_EXPANSION_COUNT` | Maximum expanded queries | `4` |
| `QUERY_EXPANSION_MODE` | `llm` or `deterministic` expansion | `deterministic` |
| `MULTI_QUERY_WORKERS` | Parallel retrieval workers | `4` |
| `LLM_MODEL` | Local answer-generation model | `Qwen/Qwen2.5-1.5B-Instruct` |
| `MAX_NEW_TOKENS` | Maximum generated answer length | `250` |
| `CACHE_ENABLED` | Enable Redis answer caching | `True` |
| `DB_ENABLED` | Enable Postgres chat persistence | `True` |

## Changing the language model

Edit `LLM_MODEL` in `config.py`:

- `Qwen/Qwen2.5-0.5B-Instruct`: lowest RAM usage, weakest answers.
- `Qwen/Qwen2.5-1.5B-Instruct`: default balance of quality and resource use.
- `microsoft/Phi-3-mini-4k-instruct`: stronger answers, requires more RAM.

## Optional services

The core PDF chatbot runs locally without separate services. Redis enables
answer caching, and Postgres enables persistent chat history. If either service
is unavailable, the application continues running with the corresponding
feature disabled or kept in memory.

Set these environment variables when using the optional services:

```text
REDIS_URL or REDIS_HOST, REDIS_PORT, REDIS_DB
DATABASE_URL
```

## Main files

- `app.py`: Streamlit interface, chat workflow, upload, and document controls.
- `ingest.py`: PDF parsing, chunking, embedding, and ChromaDB ingestion.
- `rag.py`: hybrid retrieval, RRF, reranking, evidence gate, and LLM calls.
- `keyword_index.py`: BM25 index and identifier-preserving tokenizer.
- `store.py`: ChromaDB access, source listing, and source deletion.
- `redis_cache.py`: cache keys, corpus versions, settings fingerprints, and
    cached answers.
- `chat_db.py`: optional Postgres chat persistence.
- `auth.py`: local account creation, password hashing, and login verification.
- `config.py`: retrieval, model, cache, database, and chunking settings.
- `providers.py`: local and OpenAI-compatible generation providers.
- `connectors.py`: read-only SQL and normalized enterprise records.
- `tools.py`: allowlisted, timed, read-only tool execution.
- `evaluate.py`: JSONL retrieval and answer-quality evaluation command.

## Validation

Useful checks after installation:

```powershell
python -m py_compile app.py rag.py config.py ingest.py store.py redis_cache.py keyword_index.py
python -c "from keyword_index import tokenize; assert 'e-1043' in tokenize('Use E-1043'); print('tokenization passed')"
python -m unittest discover -s tests
```