"""
Account tools — used by AccountAgent.

Mock data is used for the take-home; the wiring to ADK is what's evaluated.
"""
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class BuildSummary:
    build_id: str
    pipeline: str
    status: str  # passed | failed | cancelled
    branch: str
    started_at: datetime
    duration_seconds: int


@dataclass
class AccountStatus:
    user_id: str
    plan_tier: str
    concurrent_builds_used: int
    concurrent_builds_limit: int
    storage_used_gb: float
    storage_limit_gb: float


# ---------------------------------------------------------------------------
# Mock data store (deterministic from user_id)
# ---------------------------------------------------------------------------

_MOCK_BUILDS: dict[str, list[BuildSummary]] = {}  # populated lazily


def _seed_builds(user_id: str) -> list[BuildSummary]:
    """Generate deterministic mock builds for any user_id."""
    now = datetime.utcnow()
    statuses = ["failed", "passed", "failed", "passed", "cancelled", "passed", "failed"]
    pipelines = ["deploy", "test", "lint", "build", "deploy", "test", "build"]
    branches = ["main", "feat/oauth", "fix/timeout", "main", "chore/deps", "main", "feat/sse"]

    return [
        BuildSummary(
            build_id=f"bld_{user_id[:4]}_{i:04d}",
            pipeline=pipelines[i % len(pipelines)],
            status=statuses[i % len(statuses)],
            branch=branches[i % len(branches)],
            started_at=now - timedelta(hours=i * 3),
            duration_seconds=60 + i * 15,
        )
        for i in range(10)
    ]


# ---------------------------------------------------------------------------
# Tool functions
# ---------------------------------------------------------------------------


async def get_recent_builds(user_id: str, limit: int = 5) -> str:
    """
    Return the most recent CI/CD builds for a user, newest first.

    Args:
        user_id: the Helix user identifier
        limit: how many builds to return (default 5, max 10)

    Returns:
        A formatted string listing each build with its status and metadata.
    """
    logger.info("get_recent_builds called for user=%s limit=%d", user_id, limit)
    limit = min(max(1, limit), 10)

    if user_id not in _MOCK_BUILDS:
        _MOCK_BUILDS[user_id] = _seed_builds(user_id)

    builds = _MOCK_BUILDS[user_id][:limit]

    lines = [f"Recent builds for {user_id}:"]
    for b in builds:
        ts = b.started_at.strftime("%Y-%m-%d %H:%M UTC")
        lines.append(
            f"  [{b.build_id}] {b.pipeline} | {b.branch} | {b.status.upper()} | {ts} | {b.duration_seconds}s"
        )
    return "\n".join(lines)


async def get_account_status(user_id: str) -> str:
    """
    Return the current account status including plan tier and resource usage.

    Args:
        user_id: the Helix user identifier

    Returns:
        A formatted string with plan, concurrent build usage, and storage quota.
    """
    logger.info("get_account_status called for user=%s", user_id)

    # Deterministic mock based on user_id hash
    tier_map = {"pro": 10, "enterprise": 50}
    plan = "pro" if len(user_id) % 2 == 0 else "enterprise"
    limit = tier_map.get(plan, 10)
    used = len(user_id) % limit

    status = AccountStatus(
        user_id=user_id,
        plan_tier=plan,
        concurrent_builds_used=used,
        concurrent_builds_limit=limit,
        storage_used_gb=round(used * 1.7, 2),
        storage_limit_gb=100.0,
    )

    return (
        f"Account status for {user_id}:\n"
        f"  Plan: {status.plan_tier}\n"
        f"  Concurrent builds: {status.concurrent_builds_used}/{status.concurrent_builds_limit}\n"
        f"  Storage: {status.storage_used_gb} GB / {status.storage_limit_gb} GB"
    )
