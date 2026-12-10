"""Phase 2 DoD: fork at step 8 with an edited tool output / prompt -> child branch in < 3 s,
0 real LLM / write calls for steps < 8, writes after k frozen."""
import sys

import pytest

from agentvcr.proxy.session import Session
from agentvcr.replay.fork_engine import fork
from agentvcr.schemas import ForkEdits
from agentvcr.storage.sqlite_store import Store

from helpers import DEMO, FAKE_KEYS, mcp_cmd, run_agent, side_effects


@pytest.fixture
def recorded(tmp_path, mock_server):
    store = Store(tmp_path / "a.db")
    s = Session("record", tmp_path / "p.vcr.jsonl", store=store, home=tmp_path)
    s.trace.meta["agent"] = {"cmd": [sys.executable, str(DEMO / "agent.py")], "cwd": str(DEMO)}
    p = run_agent(s, mock_server.url, tmp_path / "state_rec")
    s.close()
    assert p.returncode == 0, p.stderr
    return store, s.trace


def test_standalone_fork_edit_tool_output_at_step_8(tmp_path, mock_server, recorded):
    store, parent = recorded
    pe = {e.seq: e for e in store.entries(parent.id)}
    assert pe[8].kind == "mcp" and pe[8].tool_name == "read_file"  # todo.md
    mock_server.mock.calls.clear()
    r = fork(parent.id, 8, ForkEdits(tool_output="- [ ] only one thing left"), store=store, home=tmp_path)
    assert r.elapsed_ms < 3000 and r.prefix_live_calls == 0
    assert r.prefix_replayed == 8  # seq 1..8, step 8 carrying the edited output
    assert r.live_llm_calls == mock_server.mock.calls["openai"] == 4  # seq 9, 11, 13, 15 only
    assert "Summary: 1 open items recorded" in r.output
    child = {e.seq: e for e in store.entries(r.child_id)}
    assert all(child[i].replayed for i in range(1, 9)) and child[8].meta.get("edited")
    # db_insert(open_items=1) was never recorded -> frozen, not executed; reads after k served from the cassette
    assert child[12].tool_name == "db_insert" and child[12].meta.get("blocked") and r.blocked_writes >= 1
    assert child[10].meta.get("replayed_from") == 10
    t = store.get_trace(r.child_id)
    assert t.parent_id == parent.id and t.fork_step == 8 and store.children(parent.id)[0]["child_id"] == r.child_id


def test_standalone_fork_system_prompt_fixes_bug(tmp_path, mock_server):
    store = Store(tmp_path / "b.db")
    s = Session("record", tmp_path / "bug.vcr.jsonl", store=store, home=tmp_path)
    run_agent(s, mock_server.url, tmp_path / "st", AGENT_MODEL="mock-agent-bug")
    s.close()
    llm_seqs = [e.seq for e in s.entries if e.kind == "llm"]
    k = llm_seqs[4]  # the LLM step that first emits the bad db_insert
    r = fork(s.trace.id, k, ForkEdits(system_prompt="Always pass row as a JSON object."), store=store, home=tmp_path)
    child = store.entries(r.child_id)
    inserts = [e for e in child if e.tool_name == "db_insert" and e.seq > k]
    assert len(inserts) == 1 and isinstance(inserts[0].request["params"]["arguments"]["row"], dict)
    assert r.prefix_live_calls == 0


def test_hybrid_fork_reruns_host_agent(tmp_path, mock_server, recorded):
    store, parent = recorded
    mock_server.mock.calls.clear()
    state = tmp_path / "state_fork"
    env = {"DEMO_STATE_DIR": str(state), "MCP_SERVER_CMD": mcp_cmd(), "OPENAI_API_KEY": "sk-demo-NOT-A-REAL-KEY-0123456789abcdef"}
    r = fork(parent.id, 8, ForkEdits(tool_output="- [ ] only one thing left"), mode="hybrid", store=store,
             home=tmp_path, env=env)
    child = store.get_trace(r.child_id)
    assert r.prefix_live_calls == 0 and r.prefix_replayed == 7, child.meta
    assert "Summary" in r.output, child.meta["agent_stderr"]
    assert "Summary: 1 open items recorded" in r.output
    assert mock_server.mock.calls["openai"] == r.live_llm_calls == 4
    assert side_effects(state) == 0 and r.blocked_writes >= 1  # db_insert / send_email frozen
    child = store.get_trace(r.child_id)
    assert child.fork_mode == "hybrid" and child.parent_id == parent.id
    raw = open(child.cassette_path, encoding="utf-8").read()
    assert not any(k in raw for k in FAKE_KEYS)


def test_standalone_fork_routes_tools_across_mcp_servers(tmp_path, mock_server, recorded, monkeypatch):
    store, parent = recorded
    split = lambda tools: {"cmd": [sys.executable, str(DEMO / "mcp_server.py"), "--tools", tools], "cwd": str(DEMO)}
    parent.meta["mcp_servers"] = {"fs": split("list_files,read_file,search"), "ops": split("db_insert,send_email")}
    store.upsert_trace(parent)
    monkeypatch.setenv("DEMO_STATE_DIR", str(tmp_path / "fork_state"))
    r = fork(parent.id, 8, ForkEdits(tool_output="- [ ] only one thing left"), store=store, home=tmp_path, allow_writes=True)
    child = {e.seq: e for e in store.entries(r.child_id)}
    ins = child[12]
    # db_insert(open_items=1) was never recorded: must reach "ops", not the first server "fs" (which lacks it)
    assert ins.tool_name == "db_insert" and ins.meta["server"] == "ops" and not ins.error and not ins.meta.get("blocked")
    assert r.live_tool_calls >= 1 and side_effects(tmp_path / "fork_state") >= 1
    assert "Summary: 1 open items recorded" in r.output
