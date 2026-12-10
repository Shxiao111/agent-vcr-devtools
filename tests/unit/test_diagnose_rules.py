from agentvcr.diagnose.l1_rules import l1_messages, run_l1, schema_errors
from agentvcr.diagnose.l2_attributor import attribute, compress
from agentvcr.schemas import Entry, Trace


def llm(seq, text="", calls=(), fin="stop", tok=100):
    msg = {"role": "assistant", "content": text or None}
    if calls:
        msg["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}}
                             for i, (n, a) in enumerate(calls)]
    return Entry(seq=seq, kind="llm", response={"choices": [{"message": msg, "finish_reason": fin}]},
                 usage={"input_tokens": tok, "output_tokens": 5})


def test_schema_errors():
    s = {"type": "object", "required": ["row"], "properties": {"row": {"type": "object"}, "n": {"type": "integer"}}}
    assert schema_errors({"row": {}, "n": 1}, s) == []
    assert schema_errors({"row": "x", "n": True}, s) == [".row: expected object, got str", ".n: expected integer, got bool"]
    assert schema_errors({}, s) == [".row: required"]


def test_truncation_spike_maxsteps_badjson():
    es = [llm(1, tok=500), llm(2, tok=600), llm(3, "", [("f", "{bad")], tok=9000), llm(4, "half an ans", fin="length")]
    codes = {f.code: f for f in run_l1(es)}
    assert codes["TOKEN_SPIKE"].step == 3 and codes["SCHEMA_VIOLATION"].step == 3
    assert codes["EMPTY_OR_TRUNCATED"].step == 4
    loop = [llm(i, "", [("f", "{}")]) for i in range(1, 6)]
    assert "MAX_STEPS_EXCEEDED" in {f.code for f in run_l1(loop, max_steps=5)}


def test_message_heuristics_and_l2_fallback(monkeypatch):
    monkeypatch.delenv("AGENTVCR_L2_BASE_URL", raising=False)
    m = lambda s, who, t: Entry(seq=s, kind="message", endpoint=who, response={"content": t})
    es = [m(1, "human", "find the answer please"), m(2, "WebSurfer", "I searched the web but no results were found for that query."),
          m(3, "Orchestrator", "ok"), m(4, "WebSurfer", "Traceback (most recent call last): boom error happened here")]
    fs = l1_messages(es)
    assert [f.step for f in fs if f.code == "UNHANDLED_TOOL_ERROR"] == [2, 4]
    out = attribute(Trace(id="t"), es, fs)
    assert out["step"] == 2 and out["agent"] == "WebSurfer" and out["tokens"] == 0 and out["source"] == "heuristic"
    assert "[2] WebSurfer" in compress(es, fs)
