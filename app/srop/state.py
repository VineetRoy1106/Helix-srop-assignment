"""
Session state schema — persisted in sessions.state (JSON column).

Only stores what the agent CANNOT re-derive from message history.
Survives process restarts because it lives in SQLite.
"""
from typing import Literal

from pydantic import BaseModel, Field


class SessionState(BaseModel):
    user_id: str
    plan_tier: Literal["free", "pro", "enterprise"] = "free"
    last_agent: Literal["knowledge", "account", "escalation", "smalltalk"] | None = None
    turn_count: int = 0
    open_ticket_ids: list[str] = Field(default_factory=list)

    def to_db_dict(self) -> dict:  # type: ignore[type-arg]
        return self.model_dump()

    @classmethod
    def from_db_dict(cls, data: dict) -> "SessionState":  # type: ignore[type-arg]
        return cls.model_validate(data)
