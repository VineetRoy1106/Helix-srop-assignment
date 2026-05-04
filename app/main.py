"""
Helix SROP — FastAPI application entry point.

Registers lifespan (DB init), routers, and exception handlers.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import routes_chat, routes_sessions, routes_traces
from app.api.errors import HelixError, helix_error_handler
from app.db.session import init_db
from app.obs.logging import configure_logging
from app.api.routes_stream import router as stream_router  
          

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[type-arg]
    """Startup: configure logging and initialise the database."""
    configure_logging()
    await init_db()
    logger.info("Helix SROP started — DB ready")
    yield
    logger.info("Helix SROP shutting down")


app = FastAPI(
    title="Helix SROP",
    version="0.1.0",
    description="Stateful RAG Orchestration Pipeline — AI Support Concierge",
    lifespan=lifespan,
)

# --- Routers ---
app.include_router(routes_sessions.router, prefix="/v1")
app.include_router(routes_chat.router, prefix="/v1")
app.include_router(routes_traces.router, prefix="/v1")
app.include_router(stream_router, prefix="/v1")  

# --- Exception handlers ---
app.add_exception_handler(HelixError, helix_error_handler)  # type: ignore[arg-type]


@app.get("/healthz", tags=["ops"])
async def healthz() -> dict[str, str]:
    """Health check — returns 200 OK when the server is running."""
    return {"status": "ok"}
