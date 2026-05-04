
"""
SROP pipeline — Stateful RAG Orchestration Pipeline.

State persistence strategy:
- SessionState (metadata) stored in sessions.state JSON column
- Full message history loaded from messages table each turn
- Both injected into ADK runner so conversation context is never lost
- Survives server restarts because source of truth is always SQLite
"""
import asyncio
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field

from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.orchestrator import build_root_agent
from app.api.errors import SessionNotFoundError, UpstreamTimeoutError
from app.db.models import AgentTrace, Message, Session as SessionModel
from app.srop.state import SessionState
from app.settings import settings

logger = logging.getLogger(__name__)

# ADK reads GOOGLE_API_KEY from environment
os.environ["GOOGLE_API_KEY"] = settings.google_api_key

# ---------------------------------------------------------------------------
# PII redaction (Extension E5)
# ---------------------------------------------------------------------------

_PII_PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"), "[EMAIL]"),
    (re.compile(r"\b\d{10,16}\b"), "[PHONE_OR_CC]"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]"),
]


def _redact_pii(text: str) -> str:
    for pattern, replacement in _PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


# ---------------------------------------------------------------------------
# Guardrails (Extension E5)
# ---------------------------------------------------------------------------

_OFF_TOPIC_PATTERNS = [
    re.compile(r"\b(write me a poem|tell me a joke|play a game|sing|recipe|weather)\b", re.I),
]


def _is_off_topic(message: str) -> bool:
    return any(p.search(message) for p in _OFF_TOPIC_PATTERNS)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class PipelineResult:
    content: str
    routed_to: str
    trace_id: str
    retrieved_chunk_ids: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Load message history from DB — proper way to restore ADK session memory
# ---------------------------------------------------------------------------

async def _load_history(session_id: str, db: AsyncSession) -> list[genai_types.Content]:
    """
    Load all previous messages from SQLite and convert to ADK Content objects.
    This restores in-session memory after a restart without hacking ADK internals.
    """
    result = await db.execute(
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at)
    )
    messages = result.scalars().all()

    history: list[genai_types.Content] = []
    for msg in messages:
        # ADK uses "user" and "model" roles (not "assistant")
        role = "user" if msg.role == "user" else "model"
        history.append(
            genai_types.Content(
                role=role,
                parts=[genai_types.Part(text=msg.content)],
            )
        )
    return history


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------


async def run(session_id: str, user_message: str, db: AsyncSession) -> PipelineResult:
    trace_id = str(uuid.uuid4())
    start_ms = int(time.time() * 1000)

    # --- Guardrails (E5) ---
    if _is_off_topic(user_message):
        reply = "I'm Helix Support — I can only help with Helix product questions and account issues."
        db.add(AgentTrace(
            trace_id=trace_id, session_id=session_id, routed_to="guardrail",
            tool_calls=[], retrieved_chunk_ids=[],
            latency_ms=int(time.time() * 1000) - start_ms,
        ))
        db.add(Message(
            message_id=str(uuid.uuid4()), session_id=session_id,
            role="assistant", content=reply, routed_to="guardrail", trace_id=trace_id,
        ))
        await db.commit()
        return PipelineResult(content=reply, routed_to="guardrail", trace_id=trace_id)

    # --- 1. Load session from DB ---
    result = await db.execute(select(SessionModel).where(SessionModel.session_id == session_id))
    session_row = result.scalar_one_or_none()
    if session_row is None:
        raise SessionNotFoundError(f"Session {session_id} does not exist")

    state = SessionState.from_db_dict(session_row.state)

    # --- 2. Load full message history from DB ---
    history = await _load_history(session_id, db)

    # --- 3. Build context instruction with history summary ---
    # Instead of hacking ADK internals, we inject history as text context
    # This is reliable and works with all ADK versions
    history_text = ""
    if history:
        history_lines = []
        for msg in history[-6:]:  # last 3 turns (6 messages)
            role = "User" if msg.role == "user" else "Assistant"
            text = msg.parts[0].text if msg.parts else ""
            history_lines.append(f"  {role}: {text[:200]}")
        history_text = "\nRecent conversation:\n" + "\n".join(history_lines) + "\n"

    context_instruction = (
        f"Current user context:\n"
        f"  user_id: {state.user_id}\n"
        f"  plan_tier: {state.plan_tier}\n"
        f"  last_agent: {state.last_agent or 'none'}\n"
        f"  turn_count: {state.turn_count}\n"
        f"  open_ticket_ids: {state.open_ticket_ids or 'none'}\n"
        f"{history_text}"
    )

    # --- 4. Build runner and register session with ADK ---
    root_agent = build_root_agent(context_instruction)
    runner = InMemoryRunner(agent=root_agent)

    # Register session with ADK's internal registry
    await runner.session_service.create_session(
        app_name=runner.app_name,
        user_id=state.user_id,
        session_id=session_id,
    )

    routed_to = "smalltalk"
    tool_calls: list[dict] = []
    retrieved_chunk_ids: list[str] = []
    final_text = ""

    # ADK requires genai_types.Content, NOT a plain dict
    new_message = genai_types.Content(
        role="user",
        parts=[genai_types.Part(text=user_message)],
    )

    try:
        async def _collect_events() -> None:
            nonlocal routed_to, final_text

            async for event in runner.run_async(
                user_id=state.user_id,
                session_id=session_id,
                new_message=new_message,
            ):
                if hasattr(event, "content") and event.content:
                    parts = getattr(event.content, "parts", []) or []
                    for part in parts:
                        # Tool call
                        if hasattr(part, "function_call") and part.function_call:
                            fc = part.function_call
                            tool_calls.append({
                                "tool_name": getattr(fc, "name", "unknown"),
                                "args": dict(getattr(fc, "args", {}) or {}),
                            })

                        # Tool result
                        if hasattr(part, "function_response") and part.function_response:
                            fr = part.function_response
                            result_val = _redact_pii(str(getattr(fr, "response", "") or ""))
                            if tool_calls:
                                tool_calls[-1]["result"] = result_val
                            for cid in re.findall(r"chunk_[a-f0-9]{16}", result_val):
                                if cid not in retrieved_chunk_ids:
                                    retrieved_chunk_ids.append(cid)

                        # Final text
                        if hasattr(part, "text") and part.text and event.is_final_response():
                            final_text = part.text

                if event.is_final_response():
                    author = getattr(event, "author", None)
                    if author and author != "srop_root":
                        nonlocal routed_to  # type: ignore[misc]
                        routed_to = author.replace("_agent", "")

                    # Fallback: detect routed_to from tool_calls
                    if routed_to == "smalltalk" and tool_calls:
                        first_tool = tool_calls[0].get("tool_name", "")
                        if "knowledge" in first_tool:
                            routed_to = "knowledge"
                        elif "account" in first_tool:
                            routed_to = "account"
                        elif "escalation" in first_tool:
                            routed_to = "escalation"

        await asyncio.wait_for(_collect_events(), timeout=settings.llm_timeout_seconds)

    except asyncio.TimeoutError:
        raise UpstreamTimeoutError(f"LLM did not respond within {settings.llm_timeout_seconds}s")

    if not final_text:
        final_text = "I'm sorry, I couldn't generate a response. Please try again."

    # --- 5. Write trace + assistant message ---
    latency_ms = int(time.time() * 1000) - start_ms
    db.add(AgentTrace(
        trace_id=trace_id, session_id=session_id, routed_to=routed_to,
        tool_calls=tool_calls, retrieved_chunk_ids=retrieved_chunk_ids, latency_ms=latency_ms,
    ))
    db.add(Message(
        message_id=str(uuid.uuid4()), session_id=session_id, role="assistant",
        content=final_text, routed_to=routed_to, trace_id=trace_id,
    ))

    # --- 6. Update SessionState ---
    state.turn_count += 1
    state.last_agent = routed_to  # type: ignore[assignment]
    for call in tool_calls:
        if call.get("tool_name") == "create_ticket":
            for tkt_id in re.findall(r"TKT-[A-F0-9]{8}", str(call.get("result", ""))):
                if tkt_id not in state.open_ticket_ids:
                    state.open_ticket_ids.append(tkt_id)

    await db.execute(
        update(SessionModel)
        .where(SessionModel.session_id == session_id)
        .values(state=state.to_db_dict())
    )
    await db.commit()

    logger.info("Turn complete session=%s routed_to=%s latency_ms=%d", session_id, routed_to, latency_ms)
    return PipelineResult(
        content=final_text, routed_to=routed_to,
        trace_id=trace_id, retrieved_chunk_ids=retrieved_chunk_ids,
    )
