"""DevTools API: list -> inspect -> fork at step 8 -> branch diff, all through HTTP like the UI does."""
from fastapi.testclient import TestClient

from agentvcr.proxy.session import Session
from agentvcr.server.api import STATIC, create_app
from agentvcr.storage.sqlite_store import Store

from helpers import run_agent


def test_ui_fork_flow(tmp_path, mock_server):
    s = Session("record", tmp_path / "p.vcr.jsonl", store=Store(tmp_path / "agentvcr.db"), home=tmp_path)
    run_agent(s, mock_server.url, tmp_path / "st")
    s.close()
    c = TestClient(create_app(tmp_path))
    rows = c.get("/api/traces").json()
    assert rows[0]["id"] == s.trace.id and rows[0]["llm_steps"] == 7
    d = c.get(f"/api/traces/{s.trace.id}").json()
    assert d["steps"][7]["seq"] == 8 and d["steps"][7]["summary"]["title"].startswith("read_file(")
    hits = c.get("/api/search", params={"q": "read_file"}).json()  # the UI search bar's call
    assert any(h["trace_id"] == s.trace.id and h["seq"] == 8 and "\x02read_file\x03" in h["snippet"] for h in hits)
    mock_server.mock.calls.clear()
    r = c.post(f"/api/traces/{s.trace.id}/fork", json={"step": 8, "edits": {"tool_output": "- [ ] one"}}).json()
    assert r["elapsed_ms"] < 3000 and r["prefix_live_calls"] == 0 and mock_server.mock.calls["openai"] == 4
    diff = c.get(f"/api/diff?a={s.trace.id}&b={r['child_id']}").json()
    assert diff["first_divergence"] == 8
    assert not any(row["changed"] for row in diff["rows"] if row["seq"] < 8)
    tree = {t["id"]: t for t in c.get("/api/traces").json()}
    assert tree[r["child_id"]]["parent_id"] == s.trace.id
    assert c.post(f"/api/traces/{s.trace.id}/fork", json={"step": 999}).status_code == 400
    if (STATIC / "index.html").exists():
        assert "<div id=\"root\">" in c.get("/").text and "<div id=\"root\">" in c.get("/some/spa/route").text
