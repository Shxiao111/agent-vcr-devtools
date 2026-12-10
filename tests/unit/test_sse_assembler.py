"""Fragmented tool_call reassembly: OpenAI delta.tool_calls and Anthropic input_json_delta, any chunk boundary."""
import json
import random

import pytest
from starlette.testclient import TestClient

from agentvcr.proxy.sse_assembler import StreamAssembler, normalize_usage, text_of, tool_calls_of
from mock_llm_server import create_app

TOOL_RESULTS = ["notes.md todo.md data.csv", "notes", "- [ ] a\n- [ ] b\n- [ ] c", "deadline: friday"]


def _stream(provider: str, body: dict) -> bytes:
    c = TestClient(create_app())
    path = "/v1/messages" if provider == "anthropic" else "/v1/chat/completions"
    r = c.post(path, json={**body, "stream": True})
    assert r.headers["content-type"].startswith("text/event-stream")
    return r.content


def _feed(provider: str, raw: bytes, sizes) -> dict:
    a = StreamAssembler(provider, "/v1/messages" if provider == "anthropic" else "/v1/chat/completions")
    i = 0
    for n in sizes:
        a.feed(raw[i:i + n])
        i += n
    a.feed(raw[i:])
    assert not a.errors
    return a.result()


def _openai_body():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}]
    for i, r in enumerate(TOOL_RESULTS):  # 4 tool results -> mock plans db_insert with a nested JSON row
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "x", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": r})
    return {"model": "mock-agent", "messages": msgs, "stream_options": {"include_usage": True}}


@pytest.mark.parametrize("chunking", ["one-byte", "random", "whole"])
def test_openai_fragmented_tool_calls(chunking):
    raw = _stream("openai", _openai_body())
    assert raw.count(b"tool_calls") > 2  # really fragmented over several events
    sizes = {"one-byte": [1] * len(raw), "random": [random.Random(7).randint(1, 40) for _ in range(len(raw))], "whole": []}[chunking]
    body = _feed("openai", raw, sizes)
    (tc,) = tool_calls_of(body)
    assert tc["name"] == "db_insert"
    assert tc["args"] == {"table": "summaries", "row": {"title": "daily", "open_items": 3}}
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert normalize_usage(body)["output_tokens"] > 0


def test_openai_crlf_and_text():
    body = {"model": "mock-chat", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}
    raw = _stream("openai", body).replace(b"\n", b"\r\n")
    out = _feed("openai", raw, [3] * len(raw))
    assert len(text_of(out)) > 10


def test_anthropic_input_json_delta_and_thinking():
    msgs = [{"role": "user", "content": "go"}]
    for i, r in enumerate(TOOL_RESULTS):
        msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "x", "input": {}}]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": r}]})
    raw = _stream("anthropic", {"model": "mock-agent", "system": "s", "messages": msgs, "max_tokens": 512,
                                "thinking": {"type": "enabled", "budget_tokens": 1024}})
    assert b"input_json_delta" in raw and b"thinking_delta" in raw
    body = _feed("anthropic", raw, [random.Random(3).randint(1, 9) for _ in range(len(raw))])
    kinds = [b["type"] for b in body["content"]]
    assert kinds[0] == "thinking" and body["content"][0]["thinking"] and body["content"][0].get("signature")
    (tc,) = tool_calls_of(body)
    assert tc["name"] == "db_insert" and tc["args"]["row"] == {"title": "daily", "open_items": 3}
    assert body["stop_reason"] == "tool_use"
    assert normalize_usage(body)["output_tokens"] > 0


def test_anthropic_invalid_partial_json_flagged():
    ev = lambda n, d: f"event: {n}\ndata: {json.dumps(d)}\n\n".encode()
    raw = (ev("message_start", {"type": "message_start", "message": {"id": "m", "role": "assistant", "content": []}})
           + ev("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "f", "input": {}}})
           + ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"a\": 1"}})
           + ev("content_block_stop", {"type": "content_block_stop", "index": 0}))
    body = _feed("anthropic", raw, [])
    assert body["content"][0]["_invalid_json"] is True


def test_responses_api_completed():
    ev = lambda n, d: f"event: {n}\ndata: {json.dumps(d)}\n\n".encode()
    final = {"id": "r", "object": "response", "output": [{"type": "function_call", "call_id": "c", "name": "f", "arguments": "{\"x\":1}"}],
             "usage": {"input_tokens": 3, "output_tokens": 4}}
    raw = ev("response.output_text.delta", {"type": "response.output_text.delta", "delta": "hi"}) + \
        ev("response.completed", {"type": "response.completed", "response": final})
    a = StreamAssembler("openai", "/v1/responses")
    a.feed(raw)
    assert tool_calls_of(a.result()) == [{"id": "c", "name": "f", "args": {"x": 1}}]
