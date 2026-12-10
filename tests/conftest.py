import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
DEMO = ROOT / "examples" / "demo_mcp_agent"


@pytest.fixture(scope="session")
def mock_server():
    """Deterministic mock LLM upstream on a free port (in-thread uvicorn)."""
    from mock_llm_server import create_app
    from agentvcr.proxy.llm_proxy import ProxyServer
    app = create_app()
    with ProxyServer(app) as srv:
        srv.mock = app.state.mock
        yield srv
