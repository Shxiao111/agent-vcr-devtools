"""Two-layer Time-Travel Fork.

Standalone (proxy-layer, no host restart)
    Steps < k are copied from the parent as replayed (0 tokens, 0 side effects). From step k a built-in executor
    takes over the standard tool-calling loop: LLM calls go live with the edits applied; tool calls are served from
    the parent cassette when identical, else run live for read-only tools (relaunching the recorded MCP server),
    and write tools are frozen (blocked stub) unless allow_writes. It cannot see the host agent's private memory
    or custom control flow - that is what Hybrid is for.

Hybrid Checkpoint (host-cooperative)
    Re-runs the real agent process against a hybrid proxy session: steps < k are answered instantly from the parent
    cassette, the edit is injected at step k, then traffic goes live (writes frozen). The host rebuilds its own
    in-memory state by actually executing its code over the replayed prefix.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import httpx

from agentvcr.proxy.session import HybridPlan, Session
from agentvcr.replay.adapters import (apply_edits, assistant_message, mcp_result_text, patch_last_tool_result,
                                      provider_of, tool_result_messages)
from agentvcr.replay.matcher import Matcher
from agentvcr.proxy.sse_assembler import tool_calls_of
from agentvcr.schemas import Entry, ForkEdits, ForkResult, Trace
from agentvcr.storage import cassette_io
from agentvcr.storage.sqlite_store import Store

DEFAULT_UPSTREAMS = {"openai": "https://api.openai.com", "anthropic": "https://api.anthropic.com"}


def load(store: Store | None, trace_id_or_path: str) -> tuple[Trace, list[Entry]]:
    if store and (t := store.get_trace(trace_id_or_path)):
        return t, store.entries(t.id)
    return cassette_io.read_cassette(trace_id_or_path)


class MCPLive:
    """Minimal stdio MCP client used by the Standalone executor for live read-only tool calls."""

    def __init__(self, cmd: list[str], cwd: str | None):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=cwd)
        self._id = 0
        self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                    "clientInfo": {"name": "agentvcr-fork", "version": "0.1"}})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, m: dict) -> None:
        self.p.stdin.write(json.dumps(m).encode() + b"\n")
        self.p.stdin.flush()

    def request(self, method: str, params: dict) -> dict:
        self._id += 1
        self._send({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        for line in self.p.stdout:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue  # stdout pollution
            if isinstance(m, dict) and m.get("id") == self._id:
                return {k: m[k] for k in ("result", "error") if k in m}
        raise RuntimeError("MCP server closed")

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait(timeout=10)


class ToolRouter:
    """tool name -> MCP server for the Standalone executor. Learned from the parent's recorded tools/list and
    tools/call entries; a tool never seen there is looked up with a live tools/list on each configured server."""

    def __init__(self, servers: dict[str, dict], entries: list[Entry]):
        self.servers = servers
        self.live: dict[str, MCPLive] = {}
        self.route: dict[str, str] = {}
        self._listed: set[str] = set()
        for e in entries:
            srv = e.meta.get("server", "")
            if e.kind != "mcp" or srv not in servers:
                continue
            if e.endpoint == "tools/list":
                self._learn(srv, e.response)
            elif e.tool_name:
                self.route.setdefault(e.tool_name, srv)

    def _learn(self, srv: str, resp) -> None:
        for t in ((resp or {}).get("result") or {}).get("tools") or []:
            if isinstance(t, dict) and t.get("name"):
                self.route.setdefault(t["name"], srv)

    def client(self, srv: str) -> MCPLive:
        if srv not in self.live:
            spec = self.servers[srv]
            self.live[srv] = MCPLive(spec["cmd"], spec.get("cwd"))
        return self.live[srv]

    def server_for(self, tool: str) -> str | None:
        for srv in self.servers:
            if tool in self.route:
                break
            if srv not in self._listed:
                self._listed.add(srv)
                self._learn(srv, self.client(srv).request("tools/list", {}))
        return self.route.get(tool)

    def close(self) -> None:
        for c in self.live.values():
            c.close()


def _llm_call(provider: str, base: str, endpoint: str, body: dict, timeout: float = 300) -> tuple[int, dict, float]:
    body = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
    h = {"content-type": "application/json"}
    if provider == "anthropic":
        h["anthropic-version"] = "2023-06-01"
        if key := os.environ.get("ANTHROPIC_API_KEY"):
            h["x-api-key"] = key
    elif key := os.environ.get("OPENAI_API_KEY"):
        h["authorization"] = f"Bearer {key}"
    from agentvcr.proxy.llm_proxy import upstream_url
    t0 = time.perf_counter()
    r = httpx.post(upstream_url(base, endpoint, ""), json=body, headers=h, timeout=timeout)
    try:
        data = r.json()
    except ValueError:
        data = {"_raw": r.text}
    return r.status_code, data, (time.perf_counter() - t0) * 1000


def _patch_tool_result(body: dict, provider: str, call_id: str | None, text: str) -> dict:
    """Override the result of one specific tool call inside an LLM request (falls back to the last one)."""
    body = json.loads(json.dumps(body))
    for m in body.get("messages") or []:
        if provider != "anthropic" and m.get("role") == "tool" and m.get("tool_call_id") == call_id:
            m["content"] = text
            return body
        if provider == "anthropic" and m.get("role") == "user" and isinstance(m.get("content"), list):
            for b in m["content"]:
                if b.get("type") == "tool_result" and b.get("tool_use_id") == call_id:
                    b["content"], b["is_error"] = text, False
                    return body
    return patch_last_tool_result(body, text, provider)


def _new_session(store: Store | None, home: str | Path, parent: Trace, step: int, mode: str, edits: ForkEdits) -> Session:
    s = Session("record", store=store, home=home, name=f"fork@{step} of {parent.name or parent.id}")
    t = s.trace
    t.parent_id, t.fork_step, t.fork_mode = parent.id, step, mode
    t.edits = edits.model_dump(exclude_none=True)
    t.meta = {**{k: v for k, v in parent.meta.items() if k in ("upstreams", "mcp_servers", "agent")}, "mode": f"fork-{mode}"}
    if store:
        store.upsert_trace(t)
        store.add_fork_edge(parent.id, t.id, step, mode, t.edits, time.time())
    return s


def standalone_fork(parent_ref: str, step: int, edits: ForkEdits | None = None, store: Store | None = None,
                    home: str | Path = ".agentvcr", upstreams: dict[str, str] | None = None, max_steps: int = 25,
                    allow_writes: bool = False, live_tools: bool = True) -> ForkResult:
    t0 = time.perf_counter()
    edits = edits or ForkEdits()
    parent, entries = load(store, parent_ref)
    by_seq = {e.seq: e for e in entries}
    if step not in by_seq:
        raise ValueError(f"step {step} not in trace {parent.id} (has {min(by_seq)}..{max(by_seq)})")
    llms = [e for e in entries if e.kind == "llm"]
    target = by_seq[step]
    # where the executor re-enters the loop: step k itself if it is an LLM call, else the next LLM call after k
    start = target if target.kind == "llm" else next((e for e in llms if e.seq > step), None)
    if start is None:
        raise ValueError("no LLM call at or after this step to resume from")
    provider = start.provider or provider_of(start.endpoint)
    body = start.request
    if target.kind == "mcp" and edits.tool_output is not None:
        body = _patch_tool_result(body, provider, target.meta.get("tool_call_id"), edits.tool_output)
    body = apply_edits(body, provider, edits.system_prompt, edits.model,
                       edits.tool_output if target.kind == "llm" else None)

    s = _new_session(store, home, parent, step, "standalone", edits)
    ups = {**DEFAULT_UPSTREAMS, **(parent.meta.get("upstreams") or {}), **(upstreams or {})}
    s._learn_from(entries)
    # prefix: everything before the resume point, copied as replayed (step k's tool result carries the edit)
    for e in entries:
        if e.seq >= start.seq:
            break
        upd = {"id": Entry().id, "replayed": True, "meta": {**e.meta, "replayed_from": e.seq}}
        if e.seq == step and edits.tool_output is not None:
            upd["response"] = {"result": {"content": [{"type": "text", "text": edits.tool_output}], "isError": False}}
            upd["meta"]["edited"] = True
        s._persist(e.model_copy(update=upd))
    s._seq = start.seq - 1
    prefix_n = len(s.entries)

    tools = Matcher([e for e in entries if e.kind == "mcp" and e.seq >= start.seq])  # reads after k: cassette first
    router = ToolRouter(parent.meta.get("mcp_servers") or {}, entries)
    output = ""
    try:
        for _ in range(max_steps):
            seq = s.next_seq()
            status, resp, ms = _llm_call(provider, ups[provider], start.endpoint, body)
            s.record_llm(seq, provider, start.endpoint, body, status, resp, latency_ms=ms,
                         error=None if status < 400 else json.dumps(resp)[:500])
            if status >= 400:
                break
            calls = tool_calls_of(resp)
            if not calls:
                from agentvcr.proxy.sse_assembler import text_of
                output = text_of(resp)
                break
            results = []
            for tc in calls:
                req = {"method": "tools/call", "params": {"name": tc["name"], "arguments": tc["args"]}}
                write, tseq = s.is_write(tc["name"]), s.next_seq()
                m = tools.match("mcp", "tools/call", req)
                meta: dict = {"server": router.route.get(tc["name"], "")}
                t1 = time.perf_counter()
                if m.hit:
                    out, meta["replayed_from"], meta["level"] = m.entry.response, m.entry.seq, m.level
                    meta["server"] = m.entry.meta.get("server", meta["server"])
                elif write and not allow_writes:
                    s.stats["blocked_writes"] += 1
                    out = {"result": {"content": [{"type": "text", "text": f"[agentvcr] write tool '{tc['name']}' frozen in fork (not executed)"}],
                                      "isError": False}}
                    meta["blocked"] = True
                elif live_tools and (srv := router.server_for(tc["name"])):
                    meta["server"] = srv
                    out = router.client(srv).request("tools/call", req["params"])
                    s.stats["upstream_mcp"] += 1
                    s.stats["write_calls_forwarded"] += write
                else:
                    out = {"error": {"code": -32001, "message": f"no recording and no MCP server exposes tool '{tc['name']}'"}}
                    meta["miss"] = True
                s._record_mcp_entry(tseq, meta["server"], req, out, tc["name"], write,
                                    (time.perf_counter() - t1) * 1000, meta)
                text, err = mcp_result_text(out)
                results.append((tc, text, err))
            body = {**body, "messages": [*body["messages"], assistant_message(resp, provider),
                                         *tool_result_messages(results, provider)]}
    finally:
        router.close()
    child = s.close()
    return ForkResult(child_id=child.id, parent_id=parent.id, step=step, mode="standalone", prefix_replayed=prefix_n,
                      live_llm_calls=s.stats["upstream_llm"], live_tool_calls=s.stats["upstream_mcp"],
                      blocked_writes=s.stats["blocked_writes"], prefix_live_calls=0,
                      elapsed_ms=(time.perf_counter() - t0) * 1000, output=output)


def hybrid_fork(parent_ref: str, step: int, edits: ForkEdits | None = None, store: Store | None = None,
                home: str | Path = ".agentvcr", agent_cmd: list[str] | None = None, cwd: str | None = None,
                env: dict | None = None, upstreams: dict[str, str] | None = None, allow_writes: bool = False,
                timeout: float = 300) -> ForkResult:
    from agentvcr.cli import agent_env
    from agentvcr.proxy.llm_proxy import ProxyServer, create_app
    import shutil

    t0 = time.perf_counter()
    edits = edits or ForkEdits()
    parent, entries = load(store, parent_ref)
    agent = parent.meta.get("agent") or {}
    cmd = agent_cmd or agent.get("cmd")
    if not cmd:
        raise ValueError("hybrid fork needs the agent command (record with `agentvcr run` or pass agent_cmd)")
    ups = {**(parent.meta.get("upstreams") or {}), **(upstreams or {})}
    s = Session("hybrid", store=store, home=home, upstreams=ups, name=f"fork@{step} of {parent.name or parent.id}",
                hybrid=HybridPlan(parent, entries, step, edits, allow_writes))
    with ProxyServer(create_app(s, ups)) as srv:
        e = {**agent_env(srv.url), **(env or {})}
        exe = shutil.which(cmd[0], path=e.get("PATH")) or cmd[0]
        p = subprocess.run([exe, *cmd[1:]], env=e, cwd=cwd or agent.get("cwd"), capture_output=True, text=True,
                           timeout=timeout)
    s.trace.meta["agent_stdout"] = p.stdout[-4000:]
    s.trace.meta["agent_stderr"] = p.stderr[-4000:]
    child = s.close("completed" if p.returncode == 0 else "failed")
    prefix_live = sum(1 for x in s.entries if x.seq < step and not x.replayed and x.kind in ("llm", "mcp"))
    return ForkResult(child_id=child.id, parent_id=parent.id, step=step, mode="hybrid",
                      prefix_replayed=sum(1 for x in s.entries if x.seq < step and x.replayed),
                      live_llm_calls=s.stats["upstream_llm"], live_tool_calls=s.stats["upstream_mcp"],
                      blocked_writes=s.stats["blocked_writes"], prefix_live_calls=prefix_live,
                      elapsed_ms=(time.perf_counter() - t0) * 1000, output=p.stdout.strip()[-2000:])


def fork(parent_ref: str, step: int, edits: ForkEdits | None = None, mode: str = "standalone", **kw) -> ForkResult:
    if mode == "hybrid":
        return hybrid_fork(parent_ref, step, edits, **kw)
    kw = {k: v for k, v in kw.items() if k in ("store", "home", "upstreams", "max_steps", "allow_writes", "live_tools")}
    return standalone_fork(parent_ref, step, edits, **kw)
