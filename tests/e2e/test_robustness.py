"""Edge cases: gzip cassettes end to end, and CLI failure paths (one-line error, exit 2, no traceback)."""
import os
import subprocess
import sys
from pathlib import Path

from agentvcr.proxy.session import Session
from agentvcr.schemas import Entry, Trace
from agentvcr.storage import cassette_io
from agentvcr.storage.sqlite_store import Store

from helpers import run_agent, side_effects


def test_gz_cassette_record_import_replay(tmp_path, mock_server):
    cas = tmp_path / "g.vcr.jsonl.gz"
    rec = Session("record", cas, home=tmp_path)  # appends one gzip member per entry; readers see one stream
    assert run_agent(rec, mock_server.url, tmp_path / "s1").returncode == 0
    rec.close()
    assert cas.read_bytes()[:2] == b"\x1f\x8b"
    trace, entries = cassette_io.read_cassette(cas)
    st = Store(tmp_path / "fresh.db")  # import into a clean store, as `agentvcr import` does
    st.import_trace(trace, entries)
    assert len(st.entries(trace.id)) == len(entries) >= 8
    rep = Session("replay", cas, store=st, home=tmp_path)
    mock_server.mock.calls.clear()
    p = run_agent(rep, mock_server.url, tmp_path / "s2")
    rep.close()
    assert p.returncode == 0 and p.stdout.startswith("Summary: 3 open items recorded"), p.stderr
    assert sum(mock_server.mock.calls.values()) == 0 and side_effects(tmp_path / "s2") == 0 and rep.stats["misses"] == 0


def _cli(tmp_path, *args):
    env = {**os.environ, "AGENTVCR_HOME": str(tmp_path / "home"), "PYTHONIOENCODING": "utf-8", "NO_PROXY": "*"}
    return subprocess.run([sys.executable, "-m", "agentvcr.cli", *args], env=env, capture_output=True, text=True,
                          encoding="utf-8", timeout=60)


def test_cli_error_paths(tmp_path, mock_server):
    t = Trace(name="tiny")
    cas = cassette_io.write_cassette(tmp_path / "t.vcr.jsonl", t, [
        Entry(trace_id=t.id, seq=1, kind="llm", provider="openai", endpoint="/v1/chat/completions",
              request={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
              response={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})])
    bad_suite = tmp_path / "suite.json"
    bad_suite.write_text('{"agent": ["python"]}', encoding="utf-8")
    broken = tmp_path / "broken.vcr.jsonl"
    broken.write_bytes(cas.read_bytes() + b'{"seq": 2, "trunc')  # crash mid-append
    cases = [
        (["diagnose", "t_doesnotexist"], "cassette not found"),
        (["fork", str(cas), "-k", "99"], "step 99 not in trace"),
        (["eval", str(bad_suite)], "suite needs"),
        (["eval", str(tmp_path / "missing.json")], "missing.json"),
        (["diagnose", str(broken)], "broken.vcr.jsonl:3 invalid entry"),
        (["export-otel", str(cas), "--endpoint", mock_server.url], "404"),  # collector rejects -> no silent success
    ]
    for args, msg in cases:
        p = _cli(tmp_path, *args)
        assert p.returncode == 2, (args, p.returncode, p.stdout, p.stderr)
        assert "error:" in p.stderr and msg in p.stderr and "Traceback" not in p.stderr, (args, p.stderr)
    ok = _cli(tmp_path, "export-otel", str(cas), "--out", str(tmp_path / "o.json"))
    assert ok.returncode == 0 and Path(tmp_path / "o.json").exists(), ok.stderr
