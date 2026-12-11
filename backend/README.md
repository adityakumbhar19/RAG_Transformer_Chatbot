# OmniDoc AI — FastAPI Milestone 1

This milestone establishes the API application, settings, CORS, Swagger UI,
and health/readiness endpoints. It deliberately does not implement authentication,
document ingestion, chat, or RAG endpoints yet.

## 1. Environment setup

From the repository root:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and replace:
- `YOUR_POSTGRES_PASSWORD` with your local PostgreSQL password.
- `YOUR_OPENAI_API_KEY` with your OpenAI API key.
- `JWT_SECRET_KEY` with a long random secret before Milestone 2.

Do not commit `.env`.

## 2. Create and activate a virtual environment

Use your existing project virtual environment if you prefer. Otherwise:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the backend dependencies:

```powershell
pip install -r backend/requirements.txt
```

## 3. Create the PostgreSQL database

Create a database named `omnidoc_ai` in your local PostgreSQL server.
For example, in `psql`:

```sql
CREATE DATABASE omnidoc_ai;
```

The API does not create a database or modify schemas in Milestone 1.

## 4. Run the API

From the `backend` directory:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open:
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- Liveness: http://127.0.0.1:8000/api/v1/health
- Readiness: http://127.0.0.1:8000/api/v1/health/ready

Expected liveness response:

```json
{
  "status": "ok",
  "service": "OmniDoc AI API",
  "version": "0.1.0"
}
```

Readiness returns database availability. If PostgreSQL is not running or the
connection string is incorrect, it returns `not_ready`; the API process itself
still starts.

## Notes

- `HOSTED_API_KEY` and `OPENAI_API_KEY` are both configured because answer generation
  and embeddings are separate concerns. For OpenAI, they may contain the same key.
- Your current legacy `store.py` still creates embeddings with SentenceTransformers.
  The OpenAI embedding provider is configured here but will be wired into `store.py`
  during RAG/ingestion integration.
- Keep the existing Streamlit app and root Python modules unchanged for now.
- Add `.env`, virtual environments, and generated databases to the root `.gitignore`.
