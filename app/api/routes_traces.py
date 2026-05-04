"""
GET /v1/traces/{trace_id} — fetch the full debug trace for one turn.

Returns which agent ran, all tool calls with args and results,
retrieved chunk IDs, and latency in ms. Useful for debugging misbehaving agents.
"""
import logging
from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.errors import TraceNotFoundError
from app.db.models import AgentTrace
from app.db.session import get_db

logger = logging.getLogger(__name__)
router = APIRouter(tags=["traces"])


class TraceResponse(BaseModel):
    trace_id: str
    session_id: str
    routed_to: str
    tool_calls: list[dict[str, Any]]
    retrieved_chunk_ids: list[str]
    latency_ms: int
    created_at: str


@router.get("/traces/{trace_id}", response_model=TraceResponse)
async def get_trace(
    trace_id: str,
    db: AsyncSession = Depends(get_db),
) -> TraceResponse:
    """Retrieve the full observability trace for one pipeline turn."""
    result = await db.execute(
        select(AgentTrace).where(AgentTrace.trace_id == trace_id)
    )
    trace = result.scalar_one_or_none()
    if trace is None:
        raise TraceNotFoundError(f"Trace {trace_id} does not exist")

    return TraceResponse(
        trace_id=trace.trace_id,
        session_id=trace.session_id,
        routed_to=trace.routed_to,
        tool_calls=trace.tool_calls or [],
        retrieved_chunk_ids=trace.retrieved_chunk_ids or [],
        latency_ms=trace.latency_ms,
        created_at=trace.created_at.isoformat(),
    )
