"""Phase 3: L1 rules fire on real recorded agent runs with injected defects; clean run stays clean."""
import pytest

from agentvcr.diagnose import diagnose
from agentvcr.proxy.session import Session
from agentvcr.storage.sqlite_store import Store

from helpers import run_agent


def _record(tmp_path, mock_server, model, noisy=False):
    store = Store(tmp_path / f"{model}.db")
    s = Session("record", tmp_path / f"{model}.vcr.jsonl", store=store, home=tmp_path)
    run_agent(s, mock_server.url, tmp_path / f"st_{model}", noisy=noisy, AGENT_MODEL=model)
    s.close()
    return diagnose(s.trace, store.entries(s.trace.id), use_l2=True), store.entries(s.trace.id)


def test_clean_run_has_no_errors(tmp_path, mock_server):
    r, _ = _record(tmp_path, mock_server, "mock-agent")
    assert not [f for f in r.findings if f.severity == "error"], r.findings
    assert r.elapsed_ms < 200 and r.tokens_used == 0


def test_bug_run_root_cause(tmp_path, mock_server):
    r, entries = _record(tmp_path, mock_server, "mock-agent-bug")
    codes = {f.code for f in r.findings}
    assert {"SCHEMA_VIOLATION", "REPEATED_CALL_LOOP", "UNHANDLED_TOOL_ERROR"} <= codes, r.findings
    first_bad = min(e.seq for e in entries if e.kind == "llm" and "db_insert" in str(e.response))
    assert r.root_cause_step == first_bad  # the LLM step that first emitted the string row -> fork here


@pytest.mark.parametrize("model,code,noisy", [("mock-loop", "REPEATED_CALL_LOOP", False),
                                              ("mock-hallucinate", "HALLUCINATED_TOOL", False),
                                              ("mock-agent", "STDIO_POLLUTION", True)])
def test_rule_fires(tmp_path, mock_server, model, code, noisy):
    r, _ = _record(tmp_path, mock_server, model, noisy)
    assert code in {f.code for f in r.findings}, r.findings
