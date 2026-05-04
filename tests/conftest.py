"""
Test fixtures.

Key fixtures:
  - client     : async HTTPX client backed by in-memory SQLite
  - mock_adk   : patches pipeline.run so tests never hit the real LLM
  - seeded_session : pre-created session_id ready for chat tests
"""
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.db.models import Base
from app.db.session import get_db
from app.main import app
from app.srop.pipeline import PipelineResult

TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"

test_engine = create_async_engine(TEST_DATABASE_URL, echo=False)
TestSessionLocal = async_sessionmaker(test_engine, expire_on_commit=False)


@pytest_asyncio.fixture(autouse=True)
async def setup_test_db() -> None:  # type: ignore[misc]
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield  # type: ignore[misc]
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture
async def db() -> AsyncSession:  # type: ignore[misc]
    async with TestSessionLocal() as session:
        yield session  # type: ignore[misc]


@pytest_asyncio.fixture
async def client(db: AsyncSession):  # type: ignore[misc]
    """Async test client with DB dependency overridden to in-memory SQLite."""
    app.dependency_overrides[get_db] = lambda: db
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def mock_adk(monkeypatch: pytest.MonkeyPatch):  # type: ignore[misc]
    """
    Patch pipeline.run so tests don't call the real LLM.

    Routing decision is based on keywords in the message so tests can
    assert which sub-agent would have been selected.
    """

    async def _mock_run(session_id: str, user_message: str, db: AsyncSession) -> PipelineResult:
        msg = user_message.lower()
        if any(k in msg for k in ("deploy key", "rotate", "how", "what", "docs", "guide")):
            routed = "knowledge_agent"
        elif any(k in msg for k in ("build", "account", "status", "pipeline", "storage")):
            routed = "account_agent"
        elif any(k in msg for k in ("ticket", "escalate", "human", "support")):
            routed = "escalation_agent"
        else:
            routed = "smalltalk"

        return PipelineResult(
            content=f"Mock response for: {user_message}",
            routed_to=routed,
            trace_id="mock-trace-001",
            retrieved_chunk_ids=["chunk_abc123"] if routed == "knowledge_agent" else [],
        )

    monkeypatch.setattr("app.srop.pipeline.run", _mock_run)
    monkeypatch.setattr("app.api.routes_chat.pipeline.run", _mock_run)
    return _mock_run


@pytest_asyncio.fixture
async def seeded_session(client: AsyncClient) -> str:
    """Create a session and return its session_id."""
    resp = await client.post(
        "/v1/sessions",
        json={"user_id": "u_test_001", "plan_tier": "pro"},
    )
    assert resp.status_code == 201
    return resp.json()["session_id"]
