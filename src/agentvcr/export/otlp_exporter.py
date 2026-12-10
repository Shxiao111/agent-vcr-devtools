"""Export a trace as OTLP/JSON spans following the OpenTelemetry GenAI semantic conventions (gen_ai.*).

One root `invoke_agent` span; each LLM step -> `chat {model}` span, each MCP tools/call -> `execute_tool {name}` span.
POST the result to any OTLP/HTTP collector (`/v1/traces`, e.g. Jaeger, Langfuse, Phoenix) or keep the JSON file.
"""
from __future__ import annotations

import hashlib
from typing import Any

import httpx

from agentvcr.proxy.sse_assembler import tool_calls_of
from agentvcr.schemas import Entry, Trace


def _id(s: str, n: int) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def _attr(k: str, v: Any) -> dict:
    if isinstance(v, bool):
        val = {"boolValue": v}
    elif isinstance(v, int):
        val = {"intValue": str(v)}
    elif isinstance(v, float):
        val = {"doubleValue": v}
    elif isinstance(v, list):
        val = {"arrayValue": {"values": [{"stringValue": str(x)} for x in v]}}
    else:
        val = {"stringValue": str(v)}
    return {"key": k, "value": val}


def _ns(t: float) -> str:
    return str(int(t * 1e9))


def entry_span(e: Entry, trace_id: str, root: str) -> dict:
    start = e.ts
    end = e.ts + (e.latency_ms or 0) / 1000
    a: dict[str, Any] = {"agentvcr.seq": e.seq, "agentvcr.replayed": e.replayed}
    if e.kind == "llm":
        model = (e.request or {}).get("model", "")
        resp = e.response if isinstance(e.response, dict) else {}
        fin = [c.get("finish_reason") for c in resp.get("choices") or [] if c.get("finish_reason")] + \
              ([resp["stop_reason"]] if resp.get("stop_reason") else [])
        name = f"chat {model}"
        a |= {"gen_ai.operation.name": "chat", "gen_ai.provider.name": e.provider, "gen_ai.system": e.provider,
              "gen_ai.request.model": model, "gen_ai.response.model": resp.get("model", model),
              "gen_ai.request.stream": e.stream, "gen_ai.response.finish_reasons": fin}
        if resp.get("id"):
            a["gen_ai.response.id"] = resp["id"]
        for k in ("max_tokens", "temperature", "top_p"):
            if (e.request or {}).get(k) is not None:
                a[f"gen_ai.request.{k}"] = e.request[k]
        if e.usage:
            a |= {"gen_ai.usage.input_tokens": e.usage.get("input_tokens", 0), "gen_ai.usage.output_tokens": e.usage.get("output_tokens", 0)}
        if e.ttft_ms is not None:
            a["gen_ai.server.time_to_first_token"] = e.ttft_ms / 1000
        calls = [t["name"] for t in tool_calls_of(resp)]
        if calls:
            a["agentvcr.tool_calls"] = calls
    elif e.kind == "mcp":
        name = f"execute_tool {e.tool_name}" if e.tool_name else e.endpoint
        a |= {"gen_ai.operation.name": "execute_tool" if e.tool_name else e.endpoint, "rpc.system": "jsonrpc",
              "rpc.method": e.endpoint, "mcp.server": e.meta.get("server", "")}
        if e.tool_name:
            a |= {"gen_ai.tool.name": e.tool_name, "gen_ai.tool.type": "function", "agentvcr.is_write": e.is_write}
        if e.meta.get("tool_call_id"):
            a["gen_ai.tool.call.id"] = e.meta["tool_call_id"]
    else:
        name = f"{e.kind} {e.endpoint}"[:120]
    err = e.error or (e.status >= 400 and f"http_{e.status}")
    if err:
        a["error.type"] = str(err)
    return {"traceId": trace_id, "spanId": _id(e.id, 16), "parentSpanId": root, "name": name,
            "kind": 3 if e.kind == "llm" else 1,  # CLIENT for model calls, INTERNAL otherwise
            "startTimeUnixNano": _ns(start), "endTimeUnixNano": _ns(end),
            "attributes": [_attr(k, v) for k, v in a.items()],
            "status": {"code": 2, "message": str(err)} if err else {"code": 1}}


def to_otlp(trace: Trace, entries: list[Entry], service: str = "agentvcr") -> dict:
    tid, root = _id(trace.id, 32), _id(trace.id + "/root", 16)
    entries = sorted(entries, key=lambda e: e.seq)
    start = min([trace.created_at, *(e.ts for e in entries)])
    end = max([start, *(e.ts + (e.latency_ms or 0) / 1000 for e in entries)])
    root_span = {"traceId": tid, "spanId": root, "name": f"invoke_agent {trace.name or trace.id}"[:120], "kind": 1,
                 "startTimeUnixNano": _ns(start), "endTimeUnixNano": _ns(end),
                 "attributes": [_attr("gen_ai.operation.name", "invoke_agent"), _attr("agentvcr.trace_id", trace.id),
                                *([_attr("agentvcr.parent_trace_id", trace.parent_id),
                                   _attr("agentvcr.fork_step", trace.fork_step)] if trace.parent_id else [])],
                 "status": {"code": 2 if trace.status == "failed" else 1}}
    return {"resourceSpans": [{"resource": {"attributes": [_attr("service.name", service)]},
                               "scopeSpans": [{"scope": {"name": "agentvcr", "version": "0.1.0"},
                                               "spans": [root_span, *(entry_span(e, tid, root) for e in entries)]}]}]}


def send(payload: dict, endpoint: str, headers: dict | None = None) -> int:
    url = endpoint.rstrip("/") + ("" if endpoint.rstrip("/").endswith("/v1/traces") else "/v1/traces")
    r = httpx.post(url, json=payload, headers=headers or {}, timeout=30)
    r.raise_for_status()
    return r.status_code
