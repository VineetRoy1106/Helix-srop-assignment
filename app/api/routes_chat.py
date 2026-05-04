
"""
POST /v1/chat/{session_id} — send a message and receive an AI reply.
"""
import logging
import uuid

from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.errors import SessionNotFoundError
from app.db.models import Message, Session as SessionModel
from app.db.session import get_db, AsyncSessionLocal
from app.srop import pipeline

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=8192)


class SendMessageResponse(BaseModel):
    reply: str
    routed_to: str
    trace_id: str
    session_id: str


@router.post("/chat/{session_id}", response_model=SendMessageResponse)
async def send_message(
    session_id: str,
    body: SendMessageRequest,
    db: AsyncSession = Depends(get_db),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> SendMessageResponse:
    # --- Verify session exists ---
    result = await db.execute(select(SessionModel).where(SessionModel.session_id == session_id))
    if result.scalar_one_or_none() is None:
        raise SessionNotFoundError(f"Session {session_id} does not exist")

    # --- Idempotency check FIRST (E1) ---
    if idempotency_key:
        cached = await _check_idempotency(session_id, idempotency_key, db)
        if cached:
            logger.info("Idempotency cache hit for key=%s", idempotency_key)
            return cached

    # --- Save user message ---
    user_msg = Message(
        message_id=str(uuid.uuid4()),
        session_id=session_id,
        role="user",
        content=body.content,
    )
    db.add(user_msg)
    await db.commit()

    # --- Run SROP pipeline ---
    result_obj = await pipeline.run(session_id, body.content, db)

    # --- Store idempotency_key on assistant message using FRESH db session ---
    if idempotency_key:
        try:
            async with AsyncSessionLocal() as fresh_db:
                await fresh_db.execute(
                    update(Message)
                    .where(Message.trace_id == result_obj.trace_id)
                    .where(Message.role == "assistant")
                    .where(Message.idempotency_key == None)  # noqa: E711
                    .values(idempotency_key=idempotency_key)
                )
                await fresh_db.commit()
                logger.info("Idempotency key stored for trace=%s", result_obj.trace_id)
        except Exception as e:
            logger.warning("Could not store idempotency key: %s", e)

    return SendMessageResponse(
        reply=result_obj.content,
        routed_to=result_obj.routed_to,
        trace_id=result_obj.trace_id,
        session_id=session_id,
    )


async def _check_idempotency(
    session_id: str,
    idempotency_key: str | None,
    db: AsyncSession,
) -> SendMessageResponse | None:
    if not idempotency_key:
        return None

    result = await db.execute(
        select(Message).where(
            Message.session_id == session_id,
            Message.idempotency_key == idempotency_key,
            Message.role == "assistant",
        )
    )
    msg = result.scalar_one_or_none()
    if msg:
        logger.info("Idempotency hit — returning cached response trace=%s", msg.trace_id)
        return SendMessageResponse(
            reply=msg.content,
            routed_to=msg.routed_to or "unknown",
            trace_id=msg.trace_id or "",
            session_id=session_id,
        )
    return None
