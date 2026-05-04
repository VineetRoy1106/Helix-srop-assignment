"""
E3 — Streaming SSE endpoint.

POST /v1/stream/{session_id}

Streams the AI response token by token using Server-Sent Events.
Client receives chunks as they arrive instead of waiting for full response.

SSE format:
    data: {"token": "According", "done": false}
    data: {"token": " to", "done": false}
    data: {"token": "", "done": true, "routed_to": "knowledge", "trace_id": "..."}
"""
import asyncio
import json
import logging
import os
import re
import time
import uuid

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types

from app.agents.orchestrator import build_root_agent
from app.api.errors import SessionNotFoundError
from app.db.models import AgentTrace, Message, Session as SessionModel
from app.db.session import get_db
from app.srop.state import SessionState
from app.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter(tags=["stream"])

os.environ["GOOGLE_API_KEY"] = settings.google_api_key


class StreamRequest(BaseModel):
    content: str = Field(min_length=1, max_length=8192)


@router.post("/stream/{session_id}")
async def stream_message(
    session_id: str,
    body: StreamRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """
    Stream AI response as Server-Sent Events.

    Each SSE event contains a token chunk. Final event contains
    routed_to and trace_id for observability.
    """
    # Verify session exists
    result = await db.execute(select(SessionModel).where(SessionModel.session_id == session_id))
    if result.scalar_one_or_none() is None:
        raise SessionNotFoundError(f"Session {session_id} does not exist")

    return StreamingResponse(
        _stream_generator(session_id, body.content, db),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _stream_generator(session_id: str, user_message: str, db: AsyncSession):
    """Generate SSE events from ADK response stream."""
    trace_id = str(uuid.uuid4())
    start_ms = int(time.time() * 1000)

    # Load session state
    result = await db.execute(select(SessionModel).where(SessionModel.session_id == session_id))
    session_row = result.scalar_one_or_none()
    state = SessionState.from_db_dict(session_row.state)

    context_instruction = (
        f"Current user context:\n"
        f"  user_id: {state.user_id}\n"
        f"  plan_tier: {state.plan_tier}\n"
        f"  last_agent: {state.last_agent or 'none'}\n"
        f"  turn_count: {state.turn_count}\n"
    )

    root_agent = build_root_agent(context_instruction)
    runner = InMemoryRunner(agent=root_agent)

    await runner.session_service.create_session(
        app_name=runner.app_name,
        user_id=state.user_id,
        session_id=session_id,
    )

    new_message = genai_types.Content(
        role="user",
        parts=[genai_types.Part(text=user_message)],
    )

    routed_to = "smalltalk"
    full_text = ""
    tool_calls: list[dict] = []

    try:
        async for event in runner.run_async(
            user_id=state.user_id,
            session_id=session_id,
            new_message=new_message,
        ):
            if hasattr(event, "content") and event.content:
                parts = getattr(event.content, "parts", []) or []
                for part in parts:
                    # Stream text tokens
                    if hasattr(part, "text") and part.text:
                        full_text += part.text
                        # Stream word by word
                        words = part.text.split(" ")
                        for word in words:
                            if word:
                                chunk = json.dumps({"token": word + " ", "done": False})
                                yield f"data: {chunk}\n\n"
                                await asyncio.sleep(0.01)

                    # Track tool calls
                    if hasattr(part, "function_call") and part.function_call:
                        fc = part.function_call
                        tool_calls.append({
                            "tool_name": getattr(fc, "name", "unknown"),
                            "args": dict(getattr(fc, "args", {}) or {}),
                        })

            if event.is_final_response():
                author = getattr(event, "author", None)
                if author and author != "srop_root":
                    routed_to = author.replace("_agent", "")
                elif tool_calls:
                    first = tool_calls[0].get("tool_name", "")
                    if "knowledge" in first:
                        routed_to = "knowledge"
                    elif "account" in first:
                        routed_to = "account"
                    elif "escalation" in first:
                        routed_to = "escalation"

    except Exception as e:
        error_chunk = json.dumps({"error": str(e), "done": True})
        yield f"data: {error_chunk}\n\n"
        return

    # Save to DB
    latency_ms = int(time.time() * 1000) - start_ms
    db.add(AgentTrace(
        trace_id=trace_id, session_id=session_id, routed_to=routed_to,
        tool_calls=tool_calls, retrieved_chunk_ids=[], latency_ms=latency_ms,
    ))
    db.add(Message(
        message_id=str(uuid.uuid4()), session_id=session_id,
        role="assistant", content=full_text, routed_to=routed_to, trace_id=trace_id,
    ))
    state.turn_count += 1
    state.last_agent = routed_to  # type: ignore[assignment]
    await db.execute(
        update(SessionModel)
        .where(SessionModel.session_id == session_id)
        .values(state=state.to_db_dict())
    )
    await db.commit()

    # Final SSE event
    final = json.dumps({
        "token": "",
        "done": True,
        "routed_to": routed_to,
        "trace_id": trace_id,
        "session_id": session_id,
    })
    yield f"data: {final}\n\n"
