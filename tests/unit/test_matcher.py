import json
import time
from pathlib import Path

import pytest

from agentvcr.replay.matcher import Matcher, canonical_key, canonicalize, strict_key
from agentvcr.schemas import Entry


def llm(seq, content, **extra):
    return Entry(seq=seq, kind="llm", provider="openai", endpoint="/v1/chat/completions",
                 request={"model": "m", "messages": [{"role": "user", "content": content}], **extra}, response={"n": seq})


def mcp(seq, tool, args):
    return Entry(seq=seq, kind="mcp", provider="mcp", endpoint="tools/call", tool_name=tool,
                 request={"method": "tools/call", "params": {"name": tool, "arguments": args}}, response={"result": seq})


def test_strict_is_key_order_sensitive_canonical_is_not():
    a = {"model": "m", "messages": [], "user": "u-1f0c5a3e-8d2b-4c7e-9a1b-2c3d4e5f6a7b"}
    b = {"messages": [], "model": "m", "user": "u-00000000-1111-2222-3333-444444444444"}
    assert strict_key(a) != strict_key(b)
    assert canonical_key(a) == canonical_key(b)


def test_canonical_strips_volatile_and_tool_call_ids():
    r1 = {"model": "m", "messages": [{"role": "assistant", "tool_calls": [{"id": "call_abc", "function": {"name": "f"}}]},
                                     {"role": "tool", "tool_call_id": "call_abc", "content": "at 2026-01-02T03:04:05Z"}],
          "metadata": {"request_id": "r1"}}
    r2 = {"model": "m", "messages": [{"role": "assistant", "tool_calls": [{"id": "call_zzz", "function": {"name": "f"}}]},
                                     {"role": "tool", "tool_call_id": "call_zzz", "content": "at 2027-11-12T13:14:15Z"}],
          "metadata": {"request_id": "r2"}}
    assert canonicalize(r1) == canonicalize(r2)


def test_levels_and_occurrence_cursor():
    rec = [llm(1, "hello"), mcp(2, "read_file", {"path": "a"}), mcp(3, "read_file", {"path": "a"}), llm(4, "hello")]
    m = Matcher(rec)
    # same request twice -> consumed in recording order, never the first one twice
    assert m.match("mcp", "tools/call", rec[1].request).entry.seq == 2
    assert m.match("mcp", "tools/call", rec[1].request).entry.seq == 3
    assert not m.match("mcp", "tools/call", rec[1].request).hit
    assert m.match("llm", "/v1/chat/completions", {"messages": [{"content": "hello", "role": "user"}], "model": "m"}).level == "canonical"
    assert m.match("llm", "/v1/chat/completions", rec[3].request).entry.seq == 4


def test_fuzzy_for_small_prompt_edit_and_miss_diff():
    long = "summarize the team notes and the todo list then record a row and email the team please today"
    m = Matcher([llm(1, long)])
    r = m.match("llm", "/v1/chat/completions", llm(9, long + " now").request, consume=False)
    assert r.level == "fuzzy" and r.score >= 0.8
    miss = Matcher([llm(1, long)], levels=("strict", "canonical")).match("llm", "/v1/chat/completions", llm(9, "totally different").request)
    assert not miss.hit and miss.closest_seq == 1
    assert any(d["path"].startswith("$.messages") for d in miss.diff)


def test_fuzzy_never_crosses_tool_names_or_shape():
    m = Matcher([mcp(1, "send_email", {"to": "a"})])
    assert not m.match("mcp", "tools/call", {"method": "tools/call", "params": {"name": "read_file", "arguments": {"to": "a"}}}).hit
    m2 = Matcher([llm(1, "x y z")])
    two = {"model": "m", "messages": [{"role": "user", "content": "x y z"}, {"role": "assistant", "content": "x"}]}
    assert not m2.match("llm", "/v1/chat/completions", two).hit


def test_fuzzy_needs_every_message_close():
    tools = [{"type": "function", "function": {"name": f"tool_{i}", "description": f"does thing number {i} with files"}} for i in range(30)]
    sysm = {"role": "system", "content": "You are a helpful assistant that uses tools carefully and reports results."}
    rec = Entry(seq=1, kind="llm", endpoint="/v1/chat/completions", response={"n": 1},
                request={"model": "m", "tools": tools, "messages": [sysm, {"role": "user", "content": "summarize my notes and todo list"}]})
    m = Matcher([rec])
    other = {"model": "m", "tools": tools, "messages": [sysm, {"role": "user", "content": "translate the contract into French"}]}
    assert not m.match("llm", "/v1/chat/completions", other).hit  # global Jaccard is high (shared tools) but the task changed
    edited = {"model": "m", "tools": tools, "messages": [{**sysm, "content": sysm["content"] + " Be concise."}, rec.request["messages"][1]]}
    assert m.match("llm", "/v1/chat/completions", edited).level == "fuzzy"


PAIRS = json.loads((Path(__file__).parents[2] / "eval" / "matcher_pairs.json").read_text(encoding="utf-8"))


def replay_pair(p, **kw):
    """Record p["recorded"], replay p["live"]."""
    make = (lambda v: mcp(1, "tool", v)) if p.get("kind") == "mcp" else (lambda v: llm(1, v))
    rec, live = make(p["recorded"]), make(p["live"])
    return Matcher([rec], **kw).match(rec.kind, rec.endpoint, live.request)


@pytest.mark.parametrize("p", [p for p in PAIRS if p["class"] in ("number", "negation")], ids=lambda p: str(p["live"])[:50])
def test_changed_number_or_negation_never_fuzzy_hits(p):
    r = replay_pair(p)
    assert not r.hit and r.closest_seq == 1 and r.diff


@pytest.mark.parametrize("p", [p for p in PAIRS if p["class"] == "benign"], ids=lambda p: str(p["live"])[:50])
def test_benign_rewording_passes_the_guard(p):
    assert replay_pair(p, threshold=0.6).level == "fuzzy"


def test_guard_covers_system_prompt_and_tool_results_behind_big_schemas():
    tools = [{"type": "function", "function": {"name": f"tool_{i}", "description": f"does thing number {i} with files"}} for i in range(30)]
    sysm = "You are a careful ops assistant. Do not email customers. Report the results to the team lead."

    def req(system=sysm, result='{"open": 3, "done": 7}', args='{"dir": "notes", "limit": 10, "all": true}'):
        return {"model": "m", "tools": tools, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": "count the todo items"},
            {"role": "assistant", "tool_calls": [{"id": "call_abc123", "type": "function", "function": {"name": "count", "arguments": args}}]},
            {"role": "tool", "tool_call_id": "call_abc123", "content": result}]}
    rec = Entry(seq=1, kind="llm", endpoint="/v1/chat/completions", request=req(), response={"n": 1})

    def level(**kw):
        return Matcher([rec]).match("llm", rec.endpoint, req(**kw)).level
    assert level(system=sysm.replace("Do not email", "Do email")) is None
    assert level(result='{"open": 4, "done": 7}') is None
    assert level(result='{"open": 7, "done": 3}') is None  # same digits, swapped
    assert level(args='{"dir": "notes", "limit": 100, "all": true}') is None
    assert level(args='{"all":true,"limit":10,"dir":"notes"}') == "fuzzy"  # re-serialized arguments are not a change
    assert level(system=sysm + " Be concise.") == "fuzzy"


def test_guard_sees_ids_used_as_keys_and_survives_hostile_nesting():
    assert not replay_pair({"kind": "mcp", "recorded": {"set": {"42": "shipped"}}, "live": {"set": {"43": "shipped"}}}).hit
    deep = "[" * 100_000
    assert replay_pair({"recorded": deep + " open the notes file please", "live": deep + " open the notes file"}).level == "fuzzy"


def test_guard_picks_the_recording_with_the_right_number():
    text = "Look up order {} in the billing system and write a one paragraph summary for the support team"
    m = Matcher([llm(1, text.format(41)), llm(2, text.format(42))])
    assert m.match("llm", "/v1/chat/completions", llm(9, "Please " + text.format(42)).request).entry.seq == 2


def test_mcp_handshake_survives_client_version_bump():
    def init(v):
        return {"method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {"roots": {"listChanged": True}},
                                                   "clientInfo": {"name": "acme agent client", "version": v}}}
    rec = Entry(seq=1, kind="mcp", provider="mcp", endpoint="initialize", request=init("1.26.0"), response={"result": {}})
    assert Matcher([rec]).match("mcp", "initialize", init("1.27.0")).level == "fuzzy"


def test_miss_diff_shows_the_changed_number_deep_in_a_long_message():
    pad = "summarize the notes for the team lead " * 20
    d = replay_pair({"recorded": pad + "order 42", "live": pad + "order 43"}).diff[0]
    assert d["recorded"].endswith("order 42") and d["live"].endswith("order 43")


def test_guard_is_linear_on_base64_like_runs():
    t0 = time.perf_counter()
    replay_pair({"recorded": "look at this image " + "A" * 200_000, "live": "look at that image " + "A" * 200_000})
    assert time.perf_counter() - t0 < 2
