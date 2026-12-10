"""Run the unmodified demo agent through an in-process agentvcr proxy."""
import json
import os
import subprocess
import sys
from pathlib import Path

from agentvcr.cli import agent_env
from agentvcr.proxy.llm_proxy import ProxyServer, create_app
from agentvcr.proxy.session import Session

DEMO = Path(__file__).resolve().parents[2] / "examples" / "demo_mcp_agent"
FAKE_KEYS = ("sk-demo-NOT-A-REAL-KEY", "sk-ant-demo-NOT-A-REAL-KEY")


def mcp_cmd(noisy: bool = False) -> str:
    return json.dumps([sys.executable, "-m", "agentvcr.proxy.mcp_stdio_proxy", "--name", "demo", "--",
                       sys.executable, str(DEMO / "mcp_server.py"), *(["--noisy"] if noisy else [])])


def run_agent(session: Session, upstream: str, state_dir: Path, noisy: bool = False, **env) -> subprocess.CompletedProcess:
    ups = {"openai": upstream, "anthropic": upstream}
    with ProxyServer(create_app(session, ups)) as srv:
        e = {**agent_env(srv.url), "DEMO_STATE_DIR": str(state_dir), "MCP_SERVER_CMD": mcp_cmd(noisy),
             "OPENAI_API_KEY": "sk-demo-NOT-A-REAL-KEY-0123456789abcdef",
             "ANTHROPIC_API_KEY": "sk-ant-demo-NOT-A-REAL-KEY-0123456789", **env}
        p = subprocess.run([sys.executable, str(DEMO / "agent.py")], env=e, capture_output=True, text=True, timeout=120)
    session.flush()
    return p


def side_effects(state_dir: Path) -> int:
    return sum(len(f.read_text().splitlines()) for f in state_dir.glob("*.jsonl")) if state_dir.exists() else 0
