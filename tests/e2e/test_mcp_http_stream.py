"""MCP Streamable HTTP: SSE responses stream through (not buffered), GET server stream, DELETE session, batches."""
import asyncio
import json
import time

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from agentvcr.proxy.llm_proxy import ProxyServer, create_app
from agentvcr.proxy.session import Session

SEEN: list = []


def _ev(m: dict) -> bytes:
    return f"event: message\ndata: {json.dumps(m)}\n\n".encode()


async def mcp(request: Request):
    if request.method == "DELETE":
        SEEN.append(("DELETE", request.headers.get("mcp-session-id")))
        return Response(status_code=200)
    if request.method == "GET":
        async def notes():
            yield _ev({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
        return StreamingResponse(notes(), media_type="text/event-stream")
    m = await request.json()
    SEEN.append(m.get("method"))
    if "id" not in m:
        return Response(status_code=202)
    if m["method"] == "initialize":
        return JSONResponse({"jsonrpc": "2.0", "id": m["id"], "result": {"protocolVersion": "2025-06-18", "capabilities": {}}},
                            headers={"mcp-session-id": "S9"})
    assert request.headers.get("mcp-session-id") == "S9"
    if m["params"]["name"] == "slow":
        async def gen():
            yield _ev({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1, "total": 2}})
            await asyncio.sleep(0.6)
            yield _ev({"jsonrpc": "2.0", "id": m["id"], "result": {"content": [{"type": "text", "text": "done"}]}})
        return StreamingResponse(gen(), media_type="text/event-stream")
    return JSONResponse({"jsonrpc": "2.0", "id": m["id"], "result": {"content": [{"type": "text", "text": f"echo {m['params']['arguments']}"}]}})


def _init(c: httpx.Client):
    c.post("/mcp/s", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    c.post("/mcp/s", json={"jsonrpc": "2.0", "method": "notifications/initialized"})


def _call(i, tool, **args):
    return {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": tool, "arguments": args}}


def test_sse_streams_get_delete_and_batch(tmp_path):
    upstream = Starlette(routes=[Route("/mcp", mcp, methods=["GET", "POST", "DELETE"])])
    batch = [_call(5, "echo", x=1), {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}, _call(6, "echo", x=2)]
    with ProxyServer(upstream) as up:
        rec = Session("record", tmp_path / "s.vcr.jsonl", home=tmp_path)
        with ProxyServer(create_app(rec, mcp_upstreams={"s": up.url + "/mcp"})) as px:
            c = httpx.Client(base_url=px.url, trust_env=False, timeout=10)
            _init(c)
            t0, first_at = time.perf_counter(), None
            with c.stream("POST", "/mcp/s", json=_call(2, "slow")) as r:
                body = b""
                for chunk in r.iter_raw():
                    first_at = first_at or time.perf_counter() - t0
                    body += chunk
            total = time.perf_counter() - t0
            assert b"notifications/progress" in body and b'"done"' in body
            assert first_at < 0.4 < total, (first_at, total)  # progress arrived before the result was produced
            with c.stream("GET", "/mcp/s") as g:
                assert g.status_code == 200 and b"list_changed" in g.read()
            out = c.post("/mcp/s", json=batch).json()
            assert [m["id"] for m in out] == [5, 6] and out[1]["result"]["content"][0]["text"] == "echo {'x': 2}"
            assert c.delete("/mcp/s").status_code == 200
        rec.close()
    assert ("DELETE", "S9") in SEEN and "notifications/cancelled" in SEEN
    calls = [e for e in rec.entries if e.endpoint == "tools/call"]
    assert [e.response["result"]["content"][0]["text"] for e in calls] == ["done", "echo {'x': 1}", "echo {'x': 2}"]

    n = len(SEEN)
    rep = Session("replay", tmp_path / "s.vcr.jsonl", home=tmp_path)
    with ProxyServer(create_app(rep, mcp_upstreams={})) as px:  # upstream gone
        c = httpx.Client(base_url=px.url, trust_env=False, timeout=10)
        _init(c)
        assert c.post("/mcp/s", json=_call(2, "slow")).json()["result"]["content"][0]["text"] == "done"
        assert c.post("/mcp/s", json=batch).json() == out
        assert c.get("/mcp/s").status_code == 405 and c.delete("/mcp/s").status_code == 200
    rep.close()
    assert len(SEEN) == n and rep.stats["replayed_mcp"] == 4
