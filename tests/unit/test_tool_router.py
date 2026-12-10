import sys
from pathlib import Path

from agentvcr.replay.fork_engine import ToolRouter
from agentvcr.schemas import Entry

DEMO = Path(__file__).resolve().parents[2] / "examples" / "demo_mcp_agent"


def mcp(server, endpoint, response=None, tool=None):
    return Entry(kind="mcp", provider="mcp", endpoint=endpoint, response=response, tool_name=tool, meta={"server": server})


def test_routes_from_recording_then_live_discovery():
    srv = lambda tools: {"cmd": [sys.executable, str(DEMO / "mcp_server.py"), "--tools", tools], "cwd": str(DEMO)}
    servers = {"fs": srv("list_files,read_file"), "ops": srv("db_insert,send_email")}
    entries = [mcp("fs", "tools/list", {"result": {"tools": [{"name": "read_file"}]}}),
               mcp("ops", "tools/call", {"result": {}}, tool="send_email"),
               mcp("gone", "tools/list", {"result": {"tools": [{"name": "db_insert"}]}})]  # not configured: ignored
    r = ToolRouter(servers, entries)
    try:
        assert r.route == {"read_file": "fs", "send_email": "ops"} and not r.live  # nothing launched yet
        assert r.server_for("db_insert") == "ops"  # unseen -> live tools/list on fs, then ops
        assert r.server_for("list_files") == "fs" and r.server_for("nope") is None
        assert r.client("ops").request("tools/call", {"name": "read_file", "arguments": {"path": "x"}})["error"]
    finally:
        r.close()
