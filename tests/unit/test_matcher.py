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
