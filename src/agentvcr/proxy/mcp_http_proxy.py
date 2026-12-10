"""MCP Streamable HTTP reverse proxy: `/mcp/{name}` -> configured upstream URL.

POST   one JSON-RPC message or a batch; every request goes through the session brain (record / replay / block writes).
       An upstream text/event-stream answer is relayed chunk by chunk (client first, then parsed for recording),
       so progress notifications reach the client live; application/json answers are relayed as-is.
GET    server->client SSE stream, relayed byte for byte while live; replay has no server, so 405 (allowed by spec).
DELETE session termination, forwarded upstream; local handshake state is dropped either way.
"""
from __future__ import annotations

import time

import httpx
import orjson
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from agentvcr.proxy.session import Session
from agentvcr.proxy.sse_assembler import SSEParser

_PASS = {"accept", "content-type", "authorization", "mcp-protocol-version", "last-event-id"}
_OUT = ("content-type", "mcp-session-id")


def _is_response(m, rid) -> bool:
    return isinstance(m, dict) and m.get("id") == rid and ("result" in m or "error" in m)


def _sse_messages(events) -> list:
    out = []
    for _, d in events:
        try:
            out.append(orjson.loads(d))
        except orjson.JSONDecodeError:
            pass
    return out


def _find_response(data: bytes, ctype: str, rid) -> dict | None:
    if "text/event-stream" in ctype:
        msgs = _sse_messages(SSEParser().feed(data + b"\n\n"))
    else:
        try:
            j = orjson.loads(data)
        except orjson.JSONDecodeError:
            return None
        msgs = j if isinstance(j, list) else [j]
    return next((m for m in msgs if _is_response(m, rid)), None)


def _upstream_error(r: httpx.Response, text: str) -> dict:
    return {"error": {"code": -32603, "message": f"upstream HTTP {r.status_code}: {text[:300]}"}}


def make_route(session: Session, upstreams: dict[str, str]) -> Route:
    state: dict[str, dict] = {}  # per server name: cached initialize + upstream session id
    client_box: list[httpx.AsyncClient] = []

    def client() -> httpx.AsyncClient:
        if not client_box:
            client_box.append(httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10),
                                                limits=httpx.Limits(max_connections=None, max_keepalive_connections=512)))
        return client_box[0]

    def up_headers(name: str, headers: dict) -> dict:
        h = {k: v for k, v in headers.items() if k.lower() in _PASS}
        h["accept-encoding"] = "identity"  # raw bytes are relayed without content-encoding headers
        if sid := state.setdefault(name, {}).get("sid"):
            h["mcp-session-id"] = sid
        return h

    async def post_up(name: str, msg, headers: dict, stream: bool = False) -> httpx.Response:
        h = up_headers(name, headers)
        h.setdefault("accept", "application/json, text/event-stream")
        h["content-type"] = "application/json"
        r = await client().send(client().build_request("POST", upstreams[name], content=orjson.dumps(msg), headers=h),
                                stream=stream)
        if r.headers.get("mcp-session-id"):
            state[name]["sid"] = r.headers["mcp-session-id"]
        return r

    async def ensure_handshake(name: str, headers: dict) -> None:
        """Upstream may never have seen initialize (it was replayed): replay it there before the first live call."""
        st = state.setdefault(name, {})
        if st.get("live") or not st.get("init"):
            return
        await post_up(name, {**st["init"], "id": "agentvcr-init"}, headers)
        await post_up(name, {"jsonrpc": "2.0", "method": "notifications/initialized"}, headers)
        st["live"] = True

    async def decide(name: str, msg: dict, headers: dict) -> dict:
        """Brain + handshake bookkeeping for one request. -> {"reply": msg} | {"forward": seq} | {"none": status}."""
        st = state.setdefault(name, {})
        if "method" not in msg or "id" not in msg:  # notification or client response: forward if we can
            if name in upstreams and session.mode != "replay" and (st.get("live") or msg.get("method") != "notifications/initialized"):
                await post_up(name, msg, headers)
            return {"none": 202}
        if msg["method"] == "initialize":
            st["init"] = msg
        d = session.mcp_decide(name, msg)
        if d["action"] == "reply":
            return {"reply": d["message"]}
        if name not in upstreams:
            return {"reply": {"jsonrpc": "2.0", "id": msg["id"],
                              "error": {"code": -32001, "message": f"no upstream for MCP server '{name}'"}}}
        if msg["method"] == "initialize":
            st["live"] = True
        else:
            await ensure_handshake(name, headers)
        return {"forward": d["seq"]}

    async def forward_buffered(name: str, seq: int, msg: dict, headers: dict) -> dict:
        t0 = time.perf_counter()
        r = await post_up(name, msg, headers)
        resp = _find_response(r.content, r.headers.get("content-type", ""), msg["id"]) or _upstream_error(r, r.text)
        session.mcp_record(seq, name, msg, resp, (time.perf_counter() - t0) * 1000)
        return {"jsonrpc": "2.0", "id": msg["id"], **{k: resp[k] for k in ("result", "error") if k in resp}}

    async def forward_streaming(name: str, seq: int, msg: dict, headers: dict) -> Response:
        t0 = time.perf_counter()
        up = await post_up(name, msg, headers, stream=True)
        out_h = {k: v for k, v in up.headers.items() if k.lower() in _OUT}
        if "text/event-stream" not in up.headers.get("content-type", ""):
            data = await up.aread()
            await up.aclose()
            resp = _find_response(data, up.headers.get("content-type", ""), msg["id"]) or \
                _upstream_error(up, data.decode("utf-8", "replace"))
            session.mcp_record(seq, name, msg, resp, (time.perf_counter() - t0) * 1000)
            return Response(data, up.status_code, out_h)

        async def tee():
            parser, found = SSEParser(), None
            try:
                async for chunk in up.aiter_raw():
                    yield chunk  # client first (progress notifications stay live), then look at it
                    if found is None:
                        found = next((m for m in _sse_messages(parser.feed(chunk)) if _is_response(m, msg["id"])), None)
            finally:
                await up.aclose()
                session.mcp_record(seq, name, msg, found or _upstream_error(up, "stream ended without a JSON-RPC response"),
                                   (time.perf_counter() - t0) * 1000)

        return StreamingResponse(tee(), up.status_code, out_h)

    async def relay_get(name: str, request: Request) -> Response:
        if name not in upstreams or session.mode == "replay":
            return Response(status_code=405)
        # shortcut: GET-stream traffic (server notifications/requests) is relayed but not recorded; record it once
        # replaying server-initiated messages matters.
        h = up_headers(name, dict(request.headers))
        up = await client().send(client().build_request("GET", upstreams[name], headers=h), stream=True)

        async def body():
            try:
                async for chunk in up.aiter_raw():
                    yield chunk
            finally:
                await up.aclose()

        return StreamingResponse(body(), up.status_code, {k: v for k, v in up.headers.items() if k.lower() in _OUT})

    async def delete(name: str, request: Request) -> Response:
        st = state.pop(name, {})
        if name not in upstreams or session.mode == "replay" or not st.get("sid"):
            return Response(status_code=200)
        h = up_headers(name, dict(request.headers))
        h["mcp-session-id"] = st["sid"]
        r = await client().request("DELETE", upstreams[name], headers=h)
        return Response(r.content, r.status_code, {k: v for k, v in r.headers.items() if k.lower() in _OUT})

    async def handle(request: Request) -> Response:
        name = request.path_params["name"]
        if request.method == "GET":
            return await relay_get(name, request)
        if request.method == "DELETE":
            return await delete(name, request)
        try:
            msg = orjson.loads(await request.body())
        except orjson.JSONDecodeError:
            return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}, 400)
        headers = dict(request.headers)
        if isinstance(msg, list):  # JSON-RPC batch (MCP 2025-03-26): members one by one, answers as an array
            if not msg or not all(isinstance(m, dict) for m in msg):
                return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}, 400)
            out = []
            for m in msg:
                d = await decide(name, m, headers)
                if "reply" in d:
                    out.append(d["reply"])
                elif "forward" in d:
                    out.append(await forward_buffered(name, d["forward"], m, headers))
            sid = state.get(name, {}).get("sid")
            return JSONResponse(out, headers={"mcp-session-id": sid} if sid else None) if out else Response(status_code=202)
        if not isinstance(msg, dict):
            return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}, 400)
        d = await decide(name, msg, headers)
        if "none" in d:
            return Response(status_code=d["none"])
        if "reply" in d:
            return JSONResponse(d["reply"])
        return await forward_streaming(name, d["forward"], msg, headers)

    return Route("/mcp/{name}", handle, methods=["GET", "POST", "DELETE"])
