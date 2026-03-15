# Sales Hybrid Chatbot (React + Mistral API)

This app uses a hybrid architecture:
- Embeddings: retrieves relevant schema columns for each question.
- Embeddings entity resolution: maps user-provided categorical values to closest dataset values (for example `New York` -> `New York City`).
- SQL on full dataset: executes generated DuckDB SQL over the complete file.
- SQL cache (optional): reuses generated SQL for repeated question patterns.
- Semantic SQL cache (optional): reuses SQL from similar questions using embedding similarity.
- Token counters: returns per-question and cumulative token usage.

## Request Flow

```mermaid
flowchart TD
    A[User asks question in React UI] --> B[POST /chat with question + session_id]
    B --> C[Follow-up resolver uses session memory]
    C --> D[Entity extraction from question text]
    D --> E[Entity matching against categorical values<br/>lexical + embedding similarity]
    E --> F[Question rewrite with resolved column/value hints]
    F --> G{Ambiguous request?}
    G -- Yes --> H[Return clarification question/options]
    G -- No --> I[SQL generation<br/>template or LLM]
    I --> J[SQL validation + safety checks]
    J --> K[DuckDB executes SQL on full dataset]
    K --> L[Direct answer or LLM summary]
    L --> M[Return answer + SQL + token usage + sources]
    M --> N[Update conversation memory for next turn]
```

Step-by-step:
1. Frontend sends `question` and stable `session_id` to backend.
2. Backend resolves follow-up context (clarifications, "same", rank follow-ups like `give by customer id`).
3. Backend extracts entity candidates and maps them to closest categorical values.
4. Backend rewrites question with explicit column/value hints.
5. If request is ambiguous (for example `top 5 city`), backend asks a clarification.
6. Backend generates SQL (template-first, then LLM if needed), validates it, and enforces intent rules (for example `how many ... sold` -> `SUM(quantity)`).
7. DuckDB executes SQL on the full dataset.
8. Backend returns final answer with details (`sources`, SQL, row counts, and token counters).
9. Backend stores memory for next turns (resolved entities + rank intent + follow-up state).

## 1) Backend setup

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `backend/.env`:
- `MISTRAL_API_KEY=...`

Run API:

```powershell
uvicorn app:app --reload --port 8000
```

## 2) Frontend setup

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Environment variables

- `DATA_FILE`: CSV or XLSX path
- `MISTRAL_CHAT_MODEL`: chat model
- `MISTRAL_EMBED_MODEL`: embedding model
- `SCHEMA_TOP_N`: top relevant columns to include in SQL prompt
- `SQL_MAX_ROWS`: row cap for non-aggregate SQL queries
- `RESULT_PREVIEW_ROWS`: max rows sent to LLM for explanation
- `SQL_CACHE_FILE`: JSON file path for SQL cache
- `SQL_CACHE_ENABLED`: enable/disable SQL cache usage (`false` by default)
- `SQL_CACHE_MAX_ENTRIES`: cache size limit
- `SQL_CACHE_MIN_SIMILARITY`: minimum cosine similarity for semantic cache hit
- `ENTITY_MATCH_MIN_SIMILARITY`: minimum cosine similarity for categorical value resolution
- `ENTITY_EMBED_MAX_CANDIDATES`: max candidate values embedded per column during entity resolution
- `ENTITY_MAX_TARGET_COLS`: max categorical columns tested for entity resolution per phrase
- `ENTITY_LEXICAL_MIN_SCORE`: lexical prefilter threshold before embedding entity candidates
- `MISTRAL_MAX_RETRIES`: retry attempts for Mistral 429/5xx responses
- `MISTRAL_RETRY_BASE_SECONDS`: exponential backoff base seconds for Mistral retries

## Endpoints

- `POST /chat`: returns answer, SQL/source metadata, and token usage
- `GET /metrics/tokens`: returns cumulative token counters
- `GET /health`: health check
- `POST /debug/validate-question`: generates SQL for a question and returns SQL, cache info, row count, and preview rows
- `POST /debug/validate-sql`: validates and executes pasted SQL, then returns row count and preview rows

## Follow-up Memory

- `POST /chat` accepts optional `session_id`.
- If a question is ambiguous (for example, `top 5 city`), bot asks a follow-up.
- If next user message in same `session_id` is an option (for example, `sales`), backend resolves it to full question (`top 5 city by sales`) and answers.
