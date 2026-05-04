"""
POST /v1/sessions — create a new chat session.

Creates a User row (upsert) and a Session row with initial SessionState.
Returns session_id for use in subsequent /v1/chat calls.
"""
import logging
import uuid
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Session as SessionModel, User
from app.db.session import get_db
from app.srop.state import SessionState

logger = logging.getLogger(__name__)
router = APIRouter(tags=["sessions"])


class CreateSessionRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    plan_tier: Literal["free", "pro", "enterprise"] = "free"


class CreateSessionResponse(BaseModel):
    session_id: str
    user_id: str
    plan_tier: str


@router.post("/sessions", response_model=CreateSessionResponse, status_code=201)
async def create_session(
    body: CreateSessionRequest,
    db: AsyncSession = Depends(get_db),
) -> CreateSessionResponse:
    """Create a new chat session for a user."""
    # Upsert user
    result = await db.execute(select(User).where(User.user_id == body.user_id))
    user = result.scalar_one_or_none()
    if user is None:
        user = User(user_id=body.user_id, plan_tier=body.plan_tier)
        db.add(user)
    else:
        user.plan_tier = body.plan_tier

    # Create session with initial state
    session_id = str(uuid.uuid4())
    initial_state = SessionState(user_id=body.user_id, plan_tier=body.plan_tier)
    session = SessionModel(
        session_id=session_id,
        user_id=body.user_id,
        state=initial_state.to_db_dict(),
    )
    db.add(session)
    await db.commit()

    logger.info("Session created: %s for user=%s plan=%s", session_id, body.user_id, body.plan_tier)
    return CreateSessionResponse(
        session_id=session_id,
        user_id=body.user_id,
        plan_tier=body.plan_tier,
    )
