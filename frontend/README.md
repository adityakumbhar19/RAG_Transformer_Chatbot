# DocInsight RAG frontend
Run: `npm install`, `cp .env.example .env`, `npm run dev` (http://localhost:5173).

## Connect FastAPI
1. Fill in `src/services/endpoints.ts`. Request shapes are noted there and in `types.ts`; they are proposals.
2. Enable CORS for http://localhost:5173 with `allow_credentials=True` (no `*` origin).
3. Set the refresh cookie `HttpOnly`, with CSRF protection. Document status should end in `completed` or `failed`.

No endpoints exist yet, so sign-in reports that it isn't configured. There is no mock data.

## Not built yet
shadcn/ui, PDF and citation preview, code highlighting, regenerate, forgot password, retrieval comparison, filter display, settings page, tests.
