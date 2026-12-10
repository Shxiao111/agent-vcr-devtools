"""Phase 3: eval runner (pass@k / pass^k, final-state asserts), v1 vs v2 diff report, OTLP export."""
import json
from pathlib import Path

from agentvcr.eval import diff_report
from agentvcr.eval.runner import pass_at_k, pass_hat_k, run_suite
from agentvcr.export.otlp_exporter import to_otlp
from agentvcr.storage.sqlite_store import Store

SUITE = Path(__file__).resolve().parents[2] / "examples" / "demo_mcp_agent" / "eval_suite.json"


def test_pass_k_math():
    assert pass_at_k(3, 0, 3) == 0 and pass_at_k(3, 1, 3) == 1 and pass_hat_k(3, 3, 3) == 1 and pass_hat_k(3, 2, 3) == 0
    assert abs(pass_at_k(5, 2, 2) - 0.7) < 1e-9 and abs(pass_hat_k(5, 2, 2) - 0.1) < 1e-9


def test_eval_regression_and_otlp(tmp_path, mock_server):
    store = Store(tmp_path / "a.db")
    ups = {"openai": mock_server.url, "anthropic": mock_server.url}
    v1 = run_suite(SUITE, k=2, label="v1", store=store, home=tmp_path, upstreams=ups)
    v2 = run_suite(SUITE, k=2, label="v2", store=store, home=tmp_path, upstreams=ups, overrides={"AGENT_MODEL": "mock-agent-bug"})
    assert v1["summary"]["pass^k"] == 1, json.dumps(v1, indent=1)[:3000]
    assert v2["summary"]["pass^k"] == 0 and v2["tasks"][0]["trials"][0]["root_cause_step"] is not None
    md = diff_report.markdown(v1, v2)
    assert "REGRESSED" in md and "| UNHANDLED_TOOL_ERROR | 0 | 4 | new |" in md
    assert "<table>" in diff_report.to_html(v1, v2)

    tid = v1["tasks"][0]["trials"][0]["trace_id"]
    o = to_otlp(store.get_trace(tid), store.entries(tid))
    spans = o["resourceSpans"][0]["scopeSpans"][0]["spans"]
    attrs = lambda s: {a["key"]: a["value"] for a in s["attributes"]}  # noqa: E731
    chat = [s for s in spans if attrs(s).get("gen_ai.operation.name") == {"stringValue": "chat"}]
    tools = [s for s in spans if attrs(s).get("gen_ai.operation.name") == {"stringValue": "execute_tool"}]
    assert len(chat) == 7 and len(tools) == 6 and len(spans[0]["traceId"]) == 32
    assert attrs(tools[0])["gen_ai.tool.name"]["stringValue"] == "list_files" and "gen_ai.tool.call.id" in attrs(tools[0])
    # both providers stream usage (demo agent sets stream_options.include_usage for OpenAI): tokens are real, not 0
    for task in v1["tasks"]:
        tid = task["trials"][0]["trace_id"]
        es = [e for e in store.entries(tid) if e.kind == "llm"]
        assert all(e.stream and e.usage and e.usage["input_tokens"] > 0 and e.usage["output_tokens"] > 0 for e in es), task["name"]
        assert task["trials"][0]["tokens"] == sum(e.usage["input_tokens"] + e.usage["output_tokens"] for e in es) > 0
        spans = to_otlp(store.get_trace(tid), store.entries(tid))["resourceSpans"][0]["scopeSpans"][0]["spans"]
        chats = [s for s in spans if s["name"].startswith("chat ")]
        assert len(chats) == len(es)
        for s, e in zip(chats, es):  # OTLP/JSON: intValue is a decimal string
            a = attrs(s)
            assert a["gen_ai.system"] == {"stringValue": e.provider} and a["gen_ai.request.model"] == {"stringValue": e.request["model"]}
            assert a["gen_ai.usage.input_tokens"] == {"intValue": str(e.usage["input_tokens"])}, a
            assert a["gen_ai.usage.output_tokens"] == {"intValue": str(e.usage["output_tokens"])}
    assert "| 0 → 0 (0) |" not in md
