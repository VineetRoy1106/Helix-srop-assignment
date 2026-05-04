# Helix SROP — AI Support Concierge

> **Stateful RAG Orchestration Pipeline** — ServiceHive GenAI Engineer Take-Home

---

## Setup (< 5 minutes)

### Prerequisites
- Python 3.11+
- [uv](https://github.com/astral-sh/uv) (`pip install uv`)
- Google API key from [AI Studio](https://aistudio.google.com/app/apikey)

### Steps

```bash
# 1. Clone and enter the repo
git clone <your-repo-url>
cd helix-srop

# 2. Install dependencies
uv sync
# or: pip install -e ".[dev]"

# 3. Configure environment
cp .env.example .env
# Edit .env — set GOOGLE_API_KEY=your-key-here

# 4. Ingest documentation into ChromaDB
python -m app.rag.ingest --path docs/

# 5. Start the server
uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** to use the Swagger UI.

---

## Quick Test (curl)

```bash
# Create a session
SESSION=$(curl -s -X POST localhost:8000/v1/sessions \
  -H "Content-Type: application/json" \
  -d '{"user_id": "u_demo", "plan_tier": "pro"}' | python3 -c "import sys,json; print(json.load(sys.stdin)['session_id'])")

# Knowledge question → KnowledgeAgent (RAG)
curl -s -X POST localhost:8000/v1/chat/$SESSION \
  -H "Content-Type: application/json" \
  -d '{"content": "How do I rotate a deploy key?"}' | python3 -m json.tool

# Account question → AccountAgent
curl -s -X POST localhost:8000/v1/chat/$SESSION \
  -H "Content-Type: application/json" \
  -d '{"content": "Show me my last 3 failed builds"}' | python3 -m json.tool

# Fetch trace
TRACE_ID=<trace_id from above response>
curl -s localhost:8000/v1/traces/$TRACE_ID | python3 -m json.tool
```

---

## Run Tests

```bash
pytest -q
```

---

## Docker (Extension E6)

```bash
docker compose up --build
# Server starts at http://localhost:8000
```

---

## Architecture

```
POST /v1/chat/{session_id}
         │
         ▼
┌──────────────────────────────────┐
│  SROP Pipeline (app/srop/)       │
│  1. Load SessionState from DB    │
│  2. Inject state into instruction│
│  3. Run ADK root agent           │
│  4. Extract events (routing,     │
│     tool calls, chunk IDs)       │
│  5. Write AgentTrace to DB       │
│  6. Save updated SessionState    │
└────────────┬─────────────────────┘
             │  routes via ADK AgentTool
    ┌────────┼────────┬──────────────┐
    ▼        ▼        ▼              ▼
Knowledge  Account  Escalation    (smalltalk
 Agent     Agent    Agent (E2)    handled by
(search_  (builds,  (tickets)      root)
 docs)    status)
    │
 ChromaDB  App DB (SQLite)
(doc chunks) (sessions, messages,
              agent_traces, tickets)
```

---

## Design Decisions

### State persistence — Pattern 3 (system prompt injection)

**Choice:** Load `SessionState` from the `sessions.state` JSON column each turn and inject it into the root agent's instruction. After the turn, save the updated state back to DB.

**Why:** Simplest implementation that fully satisfies the requirement. No custom ADK session service needed. State survives restarts because SQLite is the single source of truth. Each turn's context window stays small since we only pass 5 fields, not full message history.

**Trade-off:** The agent doesn't see prior conversation turns unless they're in the current message. For most support workflows this is fine — users re-state context naturally. Full message history hydration (Pattern 2) would be better for complex multi-step debugging conversations.

### Chunking strategy — heading-aware with sentence fallback

Split Markdown on `##`/`###` headings; sub-chunk long sections by sentence with overlap.

**Why:** The `docs/` folder is Markdown with clear heading structure. Heading-aware chunks stay topically coherent — a chunk about "Rotating Deploy Keys" only contains deploy-key content, not adjacent topics. Sentence-aware fallback handles the rare very long section without breaking mid-sentence.

**Trade-off:** Chunk sizes vary (50–800 chars). Fixed-size would be more uniform but breaks mid-sentence frequently.

### Vector store — ChromaDB

ChromaDB with cosine similarity and `PersistentClient`. Simple, zero-config, persists to disk.

### Embedding model — Google text-embedding-004 (768d)

Same model used at ingest and query time (different task types: `retrieval_document` vs `retrieval_query`). Free tier available; high quality for technical docs.

---

## API Reference

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/v1/sessions` | Create session (`{user_id, plan_tier}`) → `{session_id}` |
| `POST` | `/v1/chat/{session_id}` | Send message → `{reply, routed_to, trace_id}` |
| `GET`  | `/v1/traces/{trace_id}` | Fetch turn debug trace |
| `GET`  | `/healthz` | Health check |

**Headers:**
- `Idempotency-Key` (optional) on `/v1/chat` — replay returns original response

---

## Extensions Completed

- **E1 — Idempotency** (6 pts): `Idempotency-Key` header; cached response returned without re-running pipeline; race condition handled via `IntegrityError`
- **E2 — Escalation agent** (5 pts): third sub-agent with `create_ticket` tool; ticket IDs stored in `SessionState.open_ticket_ids`; writes to `tickets` DB table
- **E5 — Guardrails** (4 pts): off-topic requests refused before hitting LLM; PII redacted from trace logs
- **E6 — Docker** (3 pts): `Dockerfile` + `docker-compose.yml`; `docker compose up` starts everything

---

## Known Limitations

- Account tools return mock data (as permitted by the assignment)
- ADK event API for extracting `tool_call`/`tool_result` events may need minor adjustments depending on the installed `google-adk` version
- No streaming SSE (E3) — would require switching to SSE response type in the chat route

---

## What I'd Do With More Time

- Implement Pattern 2 (full message history hydration) for richer multi-turn context
- Add E3 streaming SSE and E4 LLM reranker
- Add Alembic migrations for production DB schema evolution
- Load-test with locust to validate async performance under concurrency

---

## Time Spent

| Phase | Time |
|-------|------|
| Reading all docs + architecture planning | 45 min |
| DB models + FastAPI boilerplate | 30 min |
| RAG ingest + search_docs | 40 min |
| ADK agents (orchestrator + 3 sub-agents) | 45 min |
| Pipeline (state, tracing, timeout) | 50 min |
| API routes (sessions, chat, traces) | 25 min |
| Tests + conftest | 30 min |
| Extensions (E1, E2, E5, E6) | 40 min |
| README + .env.example | 20 min |
| **Total** | **~5h 45min** |
