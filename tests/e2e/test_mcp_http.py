"""MCP Streamable HTTP reverse proxy: record against a live server, replay with it switched off."""
import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from agentvcr.proxy.llm_proxy import ProxyServer, create_app
from agentvcr.proxy.session import Session

CALLS = []


async def mcp(request: Request):
    m = await request.json()
    CALLS.append(m.get("method"))
    if "id" not in m:
        return Response(status_code=202)
    if m["method"] == "initialize":
        return JSONResponse({"jsonrpc": "2.0", "id": m["id"], "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}},
                            headers={"mcp-session-id": "S1"})
    assert request.headers.get("mcp-session-id") == "S1"
    if m["method"] == "tools/list":
        res = {"tools": [{"name": "echo", "annotations": {"readOnlyHint": True}}, {"name": "drop_table", "annotations": {"destructiveHint": True}}]}
    else:
        res = {"content": [{"type": "text", "text": f"echo {m['params']['arguments']}"}]}
    body = f"event: message\ndata: {JSONResponse({'jsonrpc': '2.0', 'id': m['id'], 'result': res}).body.decode()}\n\n"
    return Response(body, media_type="text/event-stream")


def _client_flow(url: str) -> list[dict]:
    c = httpx.Client(base_url=url, trust_env=False)
    out = [c.post("/mcp/srv", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})]
    c.post("/mcp/srv", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    out.append(c.post("/mcp/srv", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
    out.append(c.post("/mcp/srv", json={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "echo", "arguments": {"x": 1}}}))
    out.append(c.post("/mcp/srv", json={"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "drop_table", "arguments": {}}}))
    return out


def _payload(r: httpx.Response) -> dict:
    import json
    t = r.text
    return json.loads(t.split("data: ", 1)[1]) if t.startswith("event:") else r.json()


def test_mcp_http_record_replay(tmp_path):
    with ProxyServer(Starlette(routes=[Route("/mcp", mcp, methods=["POST"])])) as up:
        rec = Session("record", tmp_path / "h.vcr.jsonl", home=tmp_path)
        with ProxyServer(create_app(rec, mcp_upstreams={"srv": up.url + "/mcp"})) as px:
            live = [_payload(r) for r in _client_flow(px.url)]
        rec.close()
    assert live[2]["result"]["content"][0]["text"] == "echo {'x': 1}"
    assert [e.endpoint for e in rec.entries] == ["initialize", "tools/list", "tools/call", "tools/call"]
    assert rec.entries[3].is_write and rec.stats["write_calls_forwarded"] == 1
    n_live = len(CALLS)

    rep = Session("replay", tmp_path / "h.vcr.jsonl", home=tmp_path)
    with ProxyServer(create_app(rep, mcp_upstreams={})) as px:  # upstream gone
        replayed = [_payload(r) for r in _client_flow(px.url)]
    rep.close()
    assert len(CALLS) == n_live
    assert replayed[:3] == live[:3] or [r.get("result") for r in replayed[:3]] == [r.get("result") for r in live[:3]]
    assert rep.stats["replayed_mcp"] == 4 and rep.stats["write_calls_forwarded"] == 0
