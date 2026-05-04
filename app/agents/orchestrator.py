
"""
SROP Root Orchestrator — Google ADK agents.

Architecture:
  root_agent (srop_root)
    ├── AgentTool → knowledge_agent  (RAG + search_docs)
    ├── AgentTool → account_agent   (get_recent_builds, get_account_status)
    └── AgentTool → escalation_agent (create_ticket) [Extension E2]

Routing is done by the LLM via ADK's tool-selection — NOT string parsing.
Agents are created once at module load to avoid per-turn init overhead.
"""
import logging

from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool

from app.agents.tools.account_tools import get_account_status, get_recent_builds
from app.agents.tools.escalation_tools import create_ticket
from app.agents.tools.search_docs import search_docs
from app.settings import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# KnowledgeAgent — answers product docs questions via RAG
# ---------------------------------------------------------------------------

KNOWLEDGE_INSTRUCTION = """
You are the Helix Knowledge Agent — a specialist in Helix product documentation.

Answer the user's question using ONLY the context chunks returned by search_docs.
Always cite chunk IDs inline, e.g. "According to [chunk_abc123], you can rotate a
deploy key by...".

Rules:
- Call search_docs with a concise, keyword-rich query derived from the user's question.
- If the retrieved context does not contain the answer, say so explicitly — do NOT guess.
- Do not reveal chunk scores or raw metadata to the user.
- Be concise and accurate.
"""

knowledge_agent = LlmAgent(
    name="knowledge_agent",
    model=settings.adk_model,
    instruction=KNOWLEDGE_INSTRUCTION,
    tools=[search_docs],
)

# ---------------------------------------------------------------------------
# AccountAgent — looks up user account data
# ---------------------------------------------------------------------------

ACCOUNT_INSTRUCTION = """
You are the Helix Account Agent — a specialist in user account and CI/CD data.

You have access to two tools:
- get_recent_builds: returns CI/CD build history for a user
- get_account_status: returns plan tier, usage limits, and storage

Always call the appropriate tool before answering.
Format the response clearly. If the user asks about failures, highlight them.
"""

account_agent = LlmAgent(
    name="account_agent",
    model=settings.adk_model,
    instruction=ACCOUNT_INSTRUCTION,
    tools=[get_recent_builds, get_account_status],
)

# ---------------------------------------------------------------------------
# EscalationAgent — creates support tickets (Extension E2)
# ---------------------------------------------------------------------------

ESCALATION_INSTRUCTION = """
You are the Helix Escalation Agent — you handle issues that need human support.

IMPORTANT: Call create_ticket IMMEDIATELY without asking for more information.
Use the user_id from the context provided. Summarise the issue from what the user said.

Steps:
1. Call create_ticket right away with user_id from context, a summary of the issue, and priority.
2. Return the ticket ID and confirmation message to the user.

Priority guide: critical=service down, high=data loss risk, medium=feature broken, low=cosmetic.
Do NOT ask for clarification. Act immediately.
"""

escalation_agent = LlmAgent(
    name="escalation_agent",
    model=settings.adk_model,
    instruction=ESCALATION_INSTRUCTION,
    tools=[create_ticket],
)

# ---------------------------------------------------------------------------
# Root Orchestrator — routes via AgentTool (LLM decides, not string parsing)
# ---------------------------------------------------------------------------

ROOT_INSTRUCTION = """
You are the Helix Support Concierge — a routing agent.

Your ONLY job is to route the user's message to the correct specialist tool.
Call exactly one tool per turn based on intent:

Intent → tool:
- HOW to do something, WHAT a feature is, docs/config/API questions → knowledge_agent
- Their builds, CI/CD pipelines, account status, plan/usage/storage → account_agent
- Frustrated user, billing dispute, bug report, wants human help, asks to raise a ticket → escalation_agent
- Simple greeting, thank you, off-topic → respond directly without calling any tool (max 1 sentence)

NEVER answer knowledge or account questions yourself — always delegate.
The user's context (user_id, plan_tier, turn count, last agent) will be
provided in the instruction. Use it to personalise responses.
"""


def build_root_agent(context_instruction: str) -> LlmAgent:
    """
    Build the root agent with injected session context.

    Called per-turn so the instruction always reflects the current
    SessionState (Pattern 3 from the ADK guide). Agent objects are
    lightweight — init overhead is negligible vs the LLM call.
    """
    return LlmAgent(
        name="srop_root",
        model=settings.adk_model,
        instruction=ROOT_INSTRUCTION + "\n\n" + context_instruction,
        tools=[
            AgentTool(agent=knowledge_agent),
            AgentTool(agent=account_agent),
            AgentTool(agent=escalation_agent),
        ],
    )
