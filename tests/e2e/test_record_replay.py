"""Phase 1 DoD: record an 8+ step streamed LLM + MCP trajectory without touching the agent's code, replay it
offline with 0 upstream calls and 0 side effects, and leak 0 secrets into the cassette."""
import json
import subprocess
import sys

import pytest

from agentvcr.proxy.session import Session
from agentvcr.storage import cassette_io
from agentvcr.storage.sqlite_store import Store

from helpers import FAKE_KEYS, run_agent, side_effects


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_record_then_offline_replay(tmp_path, mock_server, provider):
    store = Store(tmp_path / "a.db")
    cas = tmp_path / f"{provider}.vcr.jsonl"
    env = {"AGENT_PROVIDER": provider}

    rec = Session("record", cas, store=store, home=tmp_path)
    mock_server.mock.calls.clear()
    p = run_agent(rec, mock_server.url, tmp_path / "state_rec", **env)
    rec.close()
    assert p.returncode == 0, p.stderr
    assert "Summary: 3 open items recorded" in p.stdout
    assert mock_server.mock.calls[provider] == 7
    assert side_effects(tmp_path / "state_rec") == 2  # db_insert + send_email really happened

    trace, entries = cassette_io.read_cassette(cas)
    llm = [e for e in entries if e.kind == "llm"]
    calls = [e for e in entries if e.kind == "mcp" and e.endpoint == "tools/call"]
    assert len(entries) >= 8 and len(llm) == 7 and len(calls) == 6
    assert all(e.stream and e.sse and e.response for e in llm)  # streamed + reassembled
    assert all(e.meta.get("caused_by") for e in calls)  # every MCP call linked to the LLM tool_call
    assert {e.tool_name for e in calls if e.is_write} == {"db_insert", "send_email"}
    raw = cas.read_text(encoding="utf-8")
    assert not any(k in raw for k in FAKE_KEYS) and "x-api-key\":\"sk" not in raw.lower()
    assert store.get_trace(trace.id).status == "completed" and len(store.entries(trace.id)) == len(entries)

    rep = Session("replay", cas, store=store, home=tmp_path)
    mock_server.mock.calls.clear()
    p2 = run_agent(rep, mock_server.url, tmp_path / "state_rep", **env)
    rep.close()
    assert p2.returncode == 0, p2.stderr
    assert p2.stdout.startswith("Summary: 3 open items recorded")
    assert sum(mock_server.mock.calls.values()) == 0  # 0 external LLM calls
    assert side_effects(tmp_path / "state_rep") == 0  # 0 write side effects
    assert rep.stats["replayed_llm"] == 7 and rep.stats["misses"] == 0 and rep.stats["upstream_mcp"] == 0
    assert all(e.replayed for e in rep.entries if e.kind != "alert")


def test_stdio_pollution_is_alert_not_crash(tmp_path, mock_server):
    s = Session("record", tmp_path / "noisy.vcr.jsonl", home=tmp_path)
    p = run_agent(s, mock_server.url, tmp_path / "state", noisy=True)
    s.close()
    assert p.returncode == 0, p.stderr  # the naive client would have crashed on json.loads without the proxy
    alerts = [e for e in s.entries if e.kind == "alert"]
    assert alerts and all(a.endpoint == "STDIO_POLLUTION" for a in alerts)


def test_replay_blocks_unrecorded_write_and_reports_miss(tmp_path, mock_server):
    cas = tmp_path / "r.vcr.jsonl"
    rec = Session("record", cas, home=tmp_path)
    run_agent(rec, mock_server.url, tmp_path / "s1")
    rec.close()
    rep = Session("replay", cas, home=tmp_path)
    for m in ({"id": 1, "method": "initialize", "params": {}}, {"id": 2, "method": "tools/list", "params": {}}):
        assert rep.mcp_decide("demo", {"jsonrpc": "2.0", **m})["action"] == "reply"
    # a write call the cassette never saw: must be blocked, never forwarded
    d = rep.mcp_decide("demo", {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                "params": {"name": "send_email", "arguments": {"to": "ceo@corp.io", "subject": "new"}}})
    assert d["action"] == "reply" and d["message"]["result"]["isError"]
    assert rep.stats["blocked_writes"] == 1
    # an unknown read call: a JSON-RPC miss error with a diff, still not forwarded
    d = rep.mcp_decide("demo", {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "zzz.md"}}})
    assert d["action"] == "reply" and d["message"]["error"]["data"]["closest_seq"]
    # an LLM request that was never recorded -> miss with closest candidate
    dec = rep.llm_decide(99, "openai", "/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": "other"}]})
    assert dec.action == "miss" and dec.info["diff"]
    rep.close()


def test_mitm_exits_when_server_dies():
    # server dies before answering: the client must get an error + EOF, not hang on an open pipe
    cmd = [sys.executable, "-m", "agentvcr.proxy.mcp_stdio_proxy", "--proxy", "http://127.0.0.1:9", "--",
           sys.executable, "-c", "import sys; sys.exit(3)"]
    init = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p.stdin.write(init.encode())
    p.stdin.flush()
    out, _ = p.communicate(timeout=30)  # stdin stays open until communicate: EOF must come from the MITM exiting
    reply = json.loads(out.decode().splitlines()[0])
    assert reply["id"] == 1 and "exited (rc=3)" in reply["error"]["message"]
    assert p.returncode == 3
