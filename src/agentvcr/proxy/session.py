"""The proxy "brain": one recording/replay session shared by the LLM proxy and all MCP proxies.

Modes
  record       forward everything live, record every step
  passthrough  forward everything live, record (alias kept for clarity in benchmarks)
  replay       serve everything from the source cassette; never touch upstream; writes hard-blocked
  hybrid       Hybrid Checkpoint fork: steps < k replayed from the parent cassette, step k gets the user's
               edit injected, steps > k go live (write tools frozen unless allow_writes)
Every session records its own run as a new trace (SQLite + cassette), so replays and forks are inspectable.
"""
from __future__ import annotations

import queue
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentvcr.proxy.redactor import Redactor
from agentvcr.proxy.sse_assembler import normalize_usage, tool_calls_of
from agentvcr.replay.adapters import apply_edits, mcp_result_text
from agentvcr.replay.matcher import LEVELS, Matcher, canonicalize
from agentvcr.schemas import Entry, ForkEdits, Trace
from agentvcr.storage import cassette_io
from agentvcr.storage.sqlite_store import Store

_WRITE_VERB = re.compile(
    r"^(send|write|create|delete|remove|update|insert|post|put|patch|exec|execute|run|transfer|pay|charge|deploy|"
    r"push|commit|merge|move|rename|upload|set|save|db_(insert|update|delete|write)|drop|truncate|kill|book|order)"
    r"([_\-.A-Z]|$)", re.I)


def looks_like_write(tool: str) -> bool:
    return bool(_WRITE_VERB.match(tool or ""))


@dataclass
class HybridPlan:
    parent: Trace
    entries: list[Entry]
    step: int
    edits: ForkEdits
    allow_writes: bool = False


@dataclass
class Decision:
    action: str  # live | replay | miss | reply
    body: Any = None
    entry: Entry | None = None
    info: dict = field(default_factory=dict)


class Session:
    def __init__(self, mode: str = "record", cassette: str | Path | None = None, store: Store | None = None,
                 home: str | Path = ".agentvcr", name: str = "", redactor: Redactor | None = None,
                 levels: tuple[str, ...] = LEVELS, threshold: float = 0.8, write_tools: list[str] | None = None,
                 hybrid: HybridPlan | None = None, upstreams: dict[str, str] | None = None):
        assert mode in ("record", "passthrough", "replay", "hybrid"), mode
        self.mode = mode
        self.home = Path(home)
        self.store = store
        self.redactor = redactor or Redactor()
        self.hybrid = hybrid
        self.upstreams = upstreams or {}
        self.write_tools = set(write_tools or [])
        self.tool_hints: dict[str, bool] = {}  # tool -> is_write, learned from MCP tools/list annotations
        self.stats: dict[str, int] = {k: 0 for k in (
            "upstream_llm", "upstream_mcp", "replayed_llm", "replayed_mcp", "blocked_writes", "misses",
            "prefix_misses", "write_calls_forwarded", "alerts", "edited")}
        self._seq = 0
        self._pending_calls: list[dict] = []
        self.entries: list[Entry] = []
        self.matcher: Matcher | None = None
        self.source: Trace | None = None

        if mode == "replay":
            if not cassette:
                raise ValueError("replay mode needs a cassette")
            self.source, src = cassette_io.read_cassette(cassette)
            self.matcher = Matcher(src, levels, threshold)
            self._learn_from(src)
        elif mode == "hybrid":
            assert hybrid is not None
            self.source = hybrid.parent
            self.matcher = Matcher([e for e in hybrid.entries if e.seq < hybrid.step], levels, threshold)
            self._learn_from(hybrid.entries)

        self.trace = Trace(name=name or (f"{mode} of {self.source.name or self.source.id}" if self.source else "recording"),
                           meta={"mode": mode, "upstreams": self.upstreams})
        if self.source:
            self.trace.meta["source_trace"] = self.source.id
        if hybrid:
            self.trace.parent_id, self.trace.fork_step, self.trace.fork_mode = hybrid.parent.id, hybrid.step, "hybrid"
            self.trace.edits = hybrid.edits.model_dump(exclude_none=True)
        self.cassette_path = Path(cassette) if mode in ("record", "passthrough") and cassette else \
            self.home / "cassettes" / f"{self.trace.id}.vcr.jsonl"
        self.trace.cassette_path = str(self.cassette_path)
        cassette_io.start_cassette(self.cassette_path, self.trace)
        if store:
            store.upsert_trace(self.trace)
            if hybrid:
                store.add_fork_edge(hybrid.parent.id, self.trace.id, hybrid.step, "hybrid", self.trace.edits or {}, time.time())

        self._q: queue.Queue = queue.Queue()
        self._writer = threading.Thread(target=self._write_loop, daemon=True, name="agentvcr-writer")
        self._writer.start()

    # ------------------------------------------------------------------ persistence
    def _write_loop(self) -> None:
        while True:
            e = self._q.get()
            try:
                if e is None:
                    return
                cassette_io.append_entry(self.cassette_path, e)
                if self.store:
                    self.store.add_entry(e)
            finally:
                self._q.task_done()

    def _persist(self, e: Entry) -> Entry:
        """Pre-persistence redaction happens here, before the entry is queued for disk."""
        r = self.redactor
        e = e.model_copy(update={"trace_id": self.trace.id, "request": r.value(e.request), "response": r.value(e.response),
                                 "sse": r.value(e.sse), "error": r.value(e.error), "meta": r.value(e.meta)})
        self.entries.append(e)
        self._q.put(e)
        return e

    def flush(self) -> None:
        self._q.join()

    def close(self, status: str = "completed") -> Trace:
        self.flush()
        self._q.put(None)
        self._writer.join(timeout=10)
        self.trace.status = status
        self.trace.meta["stats"] = dict(self.stats)
        cassette_io.write_cassette(self.cassette_path, self.trace, self.entries)  # final deterministic, sorted rewrite
        if self.store:
            self.store.upsert_trace(self.trace)
        return self.trace

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    # ------------------------------------------------------------------ write-tool policy
    def _learn_from(self, entries: list[Entry]) -> None:
        for e in entries:
            if e.kind == "mcp" and e.endpoint == "tools/list":
                self._learn_tools(e.response)

    def _learn_tools(self, response: Any) -> None:
        for t in ((response or {}).get("result") or {}).get("tools") or []:
            ann = t.get("annotations") or {}
            if ann.get("destructiveHint") or ann.get("readOnlyHint") is False:
                self.tool_hints[t["name"]] = True
            elif ann.get("readOnlyHint"):
                self.tool_hints[t["name"]] = False

    def is_write(self, tool: str | None) -> bool:
        if not tool:
            return False
        if tool in self.write_tools:
            return True
        return self.tool_hints.get(tool, looks_like_write(tool))

    def _phase(self, seq: int) -> str:
        """For hybrid: prefix | edit | live."""
        if self.mode != "hybrid":
            return self.mode
        k = self.hybrid.step
        return "prefix" if seq < k else ("edit" if seq == k else "live")

    # ------------------------------------------------------------------ LLM
    def llm_decide(self, seq: int, provider: str, endpoint: str, body: Any) -> Decision:
        if self.mode in ("record", "passthrough"):
            return Decision("live", body)
        red = self.redactor.value(body)
        phase = self._phase(seq)
        if self.mode == "replay" or phase == "prefix":
            m = self.matcher.match("llm", endpoint, red)
            if m.hit:
                return Decision("replay", entry=m.entry, info={"level": m.level, "score": m.score})
            if self.mode == "replay":
                self.stats["misses"] += 1
                return Decision("miss", info={"closest_seq": m.closest_seq, "score": m.score, "diff": m.diff})
            self.stats["prefix_misses"] += 1
        ed = self.hybrid.edits
        if isinstance(body, dict) and (ed.system_prompt is not None or ed.model or (phase == "edit" and ed.tool_output)):
            body = apply_edits(body, provider, ed.system_prompt, ed.model, ed.tool_output if phase == "edit" else None)
            self.stats["edited"] += phase == "edit"
        return Decision("live", body)

    def record_llm(self, seq: int, provider: str, endpoint: str, request: Any, status: int, response: Any,
                   stream: bool = False, sse: list[str] | None = None, latency_ms: float = 0.0,
                   ttft_ms: float | None = None, replayed_from: Entry | None = None, error: str | None = None,
                   headers: dict | None = None) -> Entry:
        if replayed_from is not None:
            self.stats["replayed_llm"] += 1
            e = replayed_from.model_copy(update={"id": Entry().id, "seq": seq, "replayed": True, "ts": time.time(),
                                                 "latency_ms": latency_ms, "ttft_ms": None,
                                                 "meta": {**replayed_from.meta, "replayed_from": replayed_from.seq}})
        else:
            self.stats["upstream_llm"] += 1
            e = Entry(seq=seq, kind="llm", provider=provider, endpoint=endpoint, request=request if isinstance(request, dict) else {"_raw": request},
                      response=response, status=status, stream=stream, sse=sse, latency_ms=latency_ms, ttft_ms=ttft_ms,
                      usage=normalize_usage(response), error=error,
                      meta={"headers": self.redactor.headers(headers or {})})
            if self._phase(seq) == "edit":
                e.meta["edited"] = True
        for tc in tool_calls_of(e.response):
            self._pending_calls.append({"seq": seq, "id": tc["id"], "name": tc["name"], "args": canonicalize(tc["args"], False)})
        return self._persist(e)

    # ------------------------------------------------------------------ MCP
    def mcp_decide(self, server: str, msg: dict) -> dict:
        """Called by MCP proxies for every client->server request. Returns
        {"action": "forward", "seq"} or {"action": "reply", "seq", "message": <JSON-RPC response>}."""
        seq = self.next_seq()
        method, params = msg.get("method"), msg.get("params") or {}
        req = {"method": method, "params": params}
        tool = params.get("name") if method == "tools/call" else None
        write = self.is_write(tool)
        phase = self._phase(seq)

        def reply(resp: dict, **meta) -> dict:
            self._record_mcp_entry(seq, server, req, resp, tool, write, 0.0, meta)
            return {"action": "reply", "seq": seq, "message": {"jsonrpc": "2.0", "id": msg.get("id"), **resp}}

        def blocked(why: str) -> dict:
            self.stats["blocked_writes"] += 1
            return reply({"result": {"content": [{"type": "text", "text": f"[agentvcr] write tool '{tool}' blocked: {why}"}],
                                     "isError": True}}, blocked=True)

        if self.mode in ("record", "passthrough"):
            return {"action": "forward", "seq": seq}
        if phase == "edit" and tool and self.hybrid.edits.tool_output is not None:
            self.stats["edited"] += 1
            return reply({"result": {"content": [{"type": "text", "text": self.hybrid.edits.tool_output}], "isError": False}},
                         edited=True)
        if self.mode == "replay" or phase == "prefix":
            m = self.matcher.match("mcp", method, self.redactor.value(req))
            if m.hit:
                self.stats["replayed_mcp"] += 1
                self._learn_tools(m.entry.response) if method == "tools/list" else None
                return reply(m.entry.response, replayed_from=m.entry.seq, level=m.level)
            if write:
                return blocked("offline replay never executes write tools")
            if self.mode == "replay":
                self.stats["misses"] += 1
                return reply({"error": {"code": -32000, "message": f"agentvcr cassette miss for {method} {tool or ''}",
                                        "data": {"closest_seq": m.closest_seq, "diff": m.diff}}}, miss=True)
            self.stats["prefix_misses"] += 1
        if write and not self.hybrid.allow_writes:
            return blocked("write tools are frozen in hybrid fork (use --allow-writes)")
        return {"action": "forward", "seq": seq}

    def mcp_record(self, seq: int, server: str, msg: dict, response: dict, latency_ms: float) -> Entry:
        method, params = msg.get("method"), msg.get("params") or {}
        tool = params.get("name") if method == "tools/call" else None
        self.stats["upstream_mcp"] += 1
        if self.is_write(tool):
            self.stats["write_calls_forwarded"] += 1
        resp = {k: response[k] for k in ("result", "error") if k in response}
        if method == "tools/list":
            self._learn_tools(resp)
        return self._record_mcp_entry(seq, server, {"method": method, "params": params}, resp, tool,
                                      self.is_write(tool), latency_ms, {})

    def _record_mcp_entry(self, seq, server, req, resp, tool, write, latency_ms, meta) -> Entry:
        if meta.get("replayed_from") is not None or meta.get("blocked") or meta.get("miss"):
            replayed = True
        else:
            replayed = bool(meta.get("edited"))
        text, is_err = mcp_result_text(resp)
        e = Entry(seq=seq, kind="mcp", provider="mcp", endpoint=req["method"], request=req, response=resp,
                  tool_name=tool, is_write=write, latency_ms=latency_ms, replayed=replayed,
                  error=text[:500] if is_err else None, meta={"server": server, **meta})
        if tool:  # causal link to the LLM tool_call that asked for it
            args = canonicalize(req["params"].get("arguments") or {}, False)
            for i, p in enumerate(self._pending_calls):
                if p["name"] == tool and p["args"] == args:
                    e.meta.update(tool_call_id=p["id"], caused_by=p["seq"])
                    self._pending_calls.pop(i)
                    break
        return self._persist(e)

    def alert(self, code: str, text: str, server: str = "") -> Entry:
        self.stats["alerts"] += 1
        return self._persist(Entry(seq=self.next_seq(), kind="alert", provider="mcp", endpoint=code,
                                   response={"text": text[:2000]}, error=code, meta={"server": server}))

    def info(self) -> dict:
        return {"mode": self.mode, "trace_id": self.trace.id, "cassette": str(self.cassette_path),
                "stats": self.stats, "hybrid_step": self.hybrid.step if self.hybrid else None}
