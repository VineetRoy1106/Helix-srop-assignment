"""
Escalation tools — used by EscalationAgent (Extension E2).

create_ticket writes a row to the tickets table and returns a ticket ID
that the agent surfaces to the user. The ticket ID is also stored in
SessionState.open_ticket_ids for follow-up turns.
"""
import logging
import uuid
from datetime import datetime

from app.db.models import Ticket
from app.db.session import AsyncSessionLocal

logger = logging.getLogger(__name__)


async def create_ticket(user_id: str, summary: str, priority: str = "medium") -> str:
    """
    Create a support ticket for unresolved issues and escalate to the support team.

    Use this when the user is frustrated, has a billing dispute, reports a bug,
    or explicitly asks to speak with a human or raise a ticket.

    Args:
        user_id: the Helix user identifier
        summary: brief description of the issue (1-3 sentences)
        priority: one of low, medium, high, critical (default medium)

    Returns:
        Confirmation string with the new ticket ID.
    """
    valid_priorities = {"low", "medium", "high", "critical"}
    if priority not in valid_priorities:
        priority = "medium"

    ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"

    async with AsyncSessionLocal() as db:
        ticket = Ticket(
            ticket_id=ticket_id,
            session_id="",  # will be patched by pipeline if needed
            user_id=user_id,
            summary=summary,
            priority=priority,
            status="open",
            created_at=datetime.utcnow(),
        )
        db.add(ticket)
        await db.commit()

    logger.info("Ticket created: %s for user=%s priority=%s", ticket_id, user_id, priority)
    return (
        f"Support ticket created successfully.\n"
        f"  Ticket ID: {ticket_id}\n"
        f"  Priority: {priority}\n"
        f"  Status: open\n"
        f"The support team will reach out to you shortly."
    )
