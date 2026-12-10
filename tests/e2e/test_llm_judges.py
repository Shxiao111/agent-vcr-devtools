"""L2 attribution and the A/B position-swapped judge over real HTTP (mock judge models, no API key needed)."""
from agentvcr.diagnose import diagnose
from agentvcr.eval.runner import pairwise_judge
from agentvcr.proxy.session import Session

from helpers import run_agent


def _judge_env(monkeypatch, url: str, model: str):
    monkeypatch.setenv("AGENTVCR_L2_BASE_URL", url + "/v1")
    monkeypatch.setenv("AGENTVCR_L2_API_KEY", "sk-judge-NOT-A-REAL-KEY")
    monkeypatch.setenv("AGENTVCR_L2_MODEL", model)


def test_l2_attribution_over_http(tmp_path, mock_server, monkeypatch):
    s = Session("record", tmp_path / "bug.vcr.jsonl", home=tmp_path)
    run_agent(s, mock_server.url, tmp_path / "st", AGENT_MODEL="mock-agent-bug")
    s.close()
    l1 = diagnose(s.trace, s.entries)
    _judge_env(monkeypatch, mock_server.url, "mock-l2")
    mock_server.mock.prompts.clear()
    r = diagnose(s.trace, s.entries, use_l2=True)
    sent = mock_server.mock.prompts[-1]
    assert mock_server.mock.calls["mock-l2"] >= 1 and "L1 findings:" in sent  # compressed, anchored prompt went out
    first = l1.findings[0]
    assert r.l2["source"] == "mock-l2" and r.l2["step"] == first.step == r.root_cause_step  # prose+fence JSON parsed
    assert r.l2["labels"] and r.l2["labels"][0].startswith(first.mast.split()[0])
    assert r.tokens_used == r.l2["tokens"] > 0 and r.l2["agent"] == "TOOL"


def test_pairwise_judge_position_swap_over_http(mock_server, monkeypatch):
    short, long = "3 items", "Summary: 3 open items recorded in the db and emailed"
    _judge_env(monkeypatch, mock_server.url, "mock-judge")
    j = pairwise_judge("summarize", short, long)
    assert j["winner"] == "v2" and j["votes"] == ["B", "A"] and j["tokens"] > 0
    _judge_env(monkeypatch, mock_server.url, "mock-judge-biased")  # always "A": swap must cancel it
    j = pairwise_judge("summarize", short, long)
    assert j["winner"] == "tie" and j["votes"] == ["A", "A"]
