# Helix SROP — AI Support Concierge

> **Stateful RAG Orchestration Pipeline** — ServiceHive GenAI Engineer Assignment

A production-grade AI support chatbot backend built with FastAPI, Google ADK, ChromaDB, and SQLite. Routes user queries intelligently between specialized AI agents using LLM-based routing (not string parsing).

---

## Demo

> Full walkthrough video: [https://www.loom.com/share/62883485323c464d9e271ac3e2fbabd7]

---

## Architecture

```
User Request
     │
     ▼
FastAPI (REST API)
     │
     ▼
┌─────────────────────────────────────┐
│         SROP Pipeline               │
│  1. Load SessionState from SQLite   │
│  2. Inject history + context        │
│  3. Run ADK Root Agent              │
│  4. Collect events + traces         │
│  5. Save state back to SQLite       │
└──────────────┬──────────────────────┘
               │ ADK AgentTool routing (LLM decides)
    ┌──────────┼──────────┬────────────┐
    ▼          ▼          ▼            ▼
Knowledge   Account   Escalation   Guardrail
 Agent      Agent      Agent       (E5)
(RAG +     (builds,  (tickets,
ChromaDB)   status)   SQLite)
    │
Cross-encoder
Reranker (E4)
    │
ChromaDB
(sentence-transformers
 embeddings)
```

---

## Features

| Feature | Details |
|---|---|
| Multi-agent routing | Google ADK `AgentTool` — LLM decides, no string parsing |
| RAG pipeline | ChromaDB + `all-MiniLM-L6-v2` embeddings |
| Reranking (E4) | Cross-encoder conditional reranking (≥3 chunks) |
| State persistence | SQLite — survives server restarts |
| Observability | Full trace per turn — tool calls, chunk IDs, latency |
| Streaming SSE (E3) | Word-by-word token streaming |
| Idempotency (E1) | `Idempotency-Key` header — cached response replay |
| Escalation (E2) | Creates support tickets in DB |
| Guardrails (E5) | Off-topic refusal + PII redaction in traces |
| Docker (E6) | `Dockerfile` + `docker-compose.yml` |
| Eval harness (E7) | Routing accuracy report script |

---

## Setup (under 5 minutes)

### Prerequisites
- Python 3.11+
- [uv](https://github.com/astral-sh/uv) — `pip install uv`
- Google API key from [AI Studio](https://aistudio.google.com/app/apikey)

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/helix-srop.git
cd helix-srop

# 2. Install dependencies
uv sync

# 3. Configure environment
cp .env.example .env
# Edit .env — set GOOGLE_API_KEY=your-key-here

# 4. Ingest documentation into ChromaDB (one-time)
python -m app.rag.ingest --path docs/

# 5. Start the server
uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** for Swagger UI.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/healthz` | Health check |
| `POST` | `/v1/sessions` | Create session |
| `POST` | `/v1/chat/{session_id}` | Send message, get reply |
| `GET` | `/v1/traces/{trace_id}` | Fetch turn debug trace |
| `POST` | `/v1/stream/{session_id}` | Streaming SSE response (E3) |

### Create Session
```bash
curl -X POST http://localhost:8000/v1/sessions \
  -H "Content-Type: application/json" \
  -d '{"user_id": "u_demo", "plan_tier": "pro"}'
```

### Send Message
```bash
curl -X POST http://localhost:8000/v1/chat/{session_id} \
  -H "Content-Type: application/json" \
  -d '{"content": "How do I rotate a deploy key?"}'
```

### Idempotency (E1)
```bash
# Send twice with same key — second returns cached response instantly
curl -X POST http://localhost:8000/v1/chat/{session_id} \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: my-unique-key-001" \
  -d '{"content": "What is my account status?"}'
```

### Streaming (E3)
```bash
curl -X POST http://localhost:8000/v1/stream/{session_id} \
  -H "Content-Type: application/json" \
  -d '{"content": "How do I rotate a deploy key?"}'
```

---

## Running Tests

```bash
# Run all tests
uv run pytest -q

# Expected output
# 13 passed
```

---

## Eval Harness (E7)

```bash
# Make sure server is running first
python eval/run_eval.py --base-url http://localhost:8000

# Output example:
# Routing accuracy: 9/10 (90%)
# Result: ✅ PASS (threshold: 80%)
```

---

## Docker (E6)

```bash
docker compose up --build
# Server starts at http://localhost:8000
```

---

## Extensions Completed

| Extension | Points | Description |
|---|---|---|
| E1 — Idempotency | 6 pts | `Idempotency-Key` header; cached response without re-running LLM |
| E2 — Escalation Agent | 5 pts | Creates tickets in DB; ticket IDs tracked in SessionState |
| E3 — Streaming SSE | 5 pts | `POST /v1/stream/{session_id}` streams tokens word by word |
| E4 — LLM Reranker | 4 pts | Cross-encoder reranking when ≥3 chunks returned (local, no API) |
| E5 — Guardrails | 4 pts | Off-topic refusal before LLM; PII redacted from traces |
| E6 — Docker | 3 pts | `Dockerfile` + `docker-compose.yml` |
| E7 — Eval Harness | 3 pts | `eval/run_eval.py` — routing accuracy report |

---

## Design Decisions

### State Persistence — Pattern 3 (System Prompt Injection)
SessionState stored as JSON in `sessions.state` SQLite column. Loaded each turn and injected into the root agent instruction alongside recent message history. Survives any process restart — SQLite is the single source of truth.

**Trade-off:** Agent doesn't see full conversation in its context window — only last 3 turns and metadata. For most support workflows this is fine. Full hydration would be better for complex multi-step debugging.

### Chunking — Heading-Aware with Sentence Fallback
Split Markdown on `##`/`###` headings, sub-chunk long sections by sentence. Keeps chunks topically coherent. Stable SHA-256 chunk IDs ensure re-ingest is idempotent.

### Embeddings — Local sentence-transformers
Uses `all-MiniLM-L6-v2` for both ingest and query — no API quota issues. Same model at both ends ensures embedding space consistency.

### Reranking — Cross-Encoder (Conditional)
`cross-encoder/ms-marco-MiniLM-L-6-v2` reranks ChromaDB results when ≥3 chunks returned. Local model, zero API cost, significantly improves answer quality.

### Cosine Similarity
ChromaDB returns cosine distance ∈ [0, 2]. Correctly converted to similarity: `score = 1 - distance/2`.

---

## Project Structure

```
helix-srop/
├── app/
│   ├── main.py                    # FastAPI app + lifespan
│   ├── settings.py                # Pydantic settings from .env
│   ├── api/
│   │   ├── routes_sessions.py     # POST /v1/sessions
│   │   ├── routes_chat.py         # POST /v1/chat/{session_id}
│   │   ├── routes_traces.py       # GET /v1/traces/{trace_id}
│   │   ├── routes_stream.py       # POST /v1/stream/{session_id} (E3)
│   │   └── errors.py              # RFC 7807 error responses
│   ├── agents/
│   │   ├── orchestrator.py        # Root + 3 sub-agents (ADK)
│   │   └── tools/
│   │       ├── search_docs.py     # RAG tool (KnowledgeAgent)
│   │       ├── account_tools.py   # Mock account tools
│   │       └── escalation_tools.py # create_ticket (E2)
│   ├── db/
│   │   ├── models.py              # SQLAlchemy models
│   │   └── session.py             # Async engine + get_db
│   ├── rag/
│   │   ├── ingest.py              # CLI ingest pipeline
│   │   └── reranker.py            # Cross-encoder reranker (E4)
│   ├── srop/
│   │   ├── pipeline.py            # Core turn pipeline
│   │   └── state.py               # SessionState schema
│   └── obs/
│       └── logging.py             # Structlog configuration
├── eval/
│   └── run_eval.py                # E7 eval harness
├── tests/
│   ├── conftest.py                # Fixtures + mock_adk
│   ├── test_api.py                # Integration tests
│   └── test_retriever.py          # Unit tests (chunking + RAG)
├── docs/                          # Helix product documentation
├── Dockerfile                     # E6
├── docker-compose.yml             # E6
├── pyproject.toml
├── .env.example
└── README.md
```

