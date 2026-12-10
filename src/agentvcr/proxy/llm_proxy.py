"""OpenAI / Anthropic HTTP+SSE transparent proxy with a zero-copy tee.

Every upstream chunk is yielded to the client *first*, unchanged; the SSE assembler sees the same bytes object
afterwards, so recording never delays TTFT. Persistence happens on the session's background writer thread.
Also hosts the control plane used by MCP proxies (`/_vcr/*`) and the MCP Streamable-HTTP reverse proxy (`/mcp/{name}`).
"""
from __future__ import annotations

import threading
import time
from typing import Any
from urllib.parse import urlsplit

import httpx
import orjson
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from agentvcr.proxy.session import Session
from agentvcr.proxy.sse_assembler import StreamAssembler
from agentvcr.replay.adapters import provider_of

HOP = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade",
       "proxy-authorization", "proxy-connection", "accept-encoding", "content-encoding"}
DEFAULT_UPSTREAMS = {"openai": "https://api.openai.com", "anthropic": "https://api.anthropic.com"}


def fwd_headers(h) -> dict[str, str]:
    out = {k: v for k, v in h.items() if k.lower() not in HOP}
    out["accept-encoding"] = "identity"  # keep SSE bytes uncompressed so the tee can parse them
    return out


def resp_headers(h) -> dict[str, str]:
    return {k: v for k, v in h.items() if k.lower() not in HOP}


def upstream_url(base: str, path: str, query: str) -> str:
    base = base.rstrip("/")
    if urlsplit(base).path.endswith("/v1") and path.startswith("/v1/"):
        path = path[3:]  # base already carries /v1
    return base + path + (f"?{query}" if query else "")


# httpx's default keep-alive cap (20) is below typical agent fan-out: every burst above it closes and re-dials
# upstream sockets, which was +18 ms TTFT p50 at 30 concurrent streams. Never throttle or churn the agent's traffic.
POOL = httpx.Limits(max_connections=None, max_keepalive_connections=512)


def _client(app: Starlette) -> httpx.AsyncClient:
    if getattr(app.state, "client", None) is None:  # created lazily inside the serving loop
        app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10), limits=POOL)
    return app.state.client


def _is_llm(method: str, body: Any) -> bool:
    return method == "POST" and isinstance(body, dict) and ("messages" in body or "input" in body)


def _sse_replay(blocks: list[str]):
    async def gen():
        for b in blocks:
            yield b.encode()
    return gen()


def create_app(session: Session, upstreams: dict[str, str] | None = None,
               mcp_upstreams: dict[str, str] | None = None) -> Starlette:
    ups = {**DEFAULT_UPSTREAMS, **(upstreams or {})}
    session.upstreams = session.trace.meta["upstreams"] = ups  # forks must reach the same upstreams as the recording

    async def llm(request: Request) -> Response:
        path, raw = request.url.path, await request.body()
        try:
            body = orjson.loads(raw) if raw else None
        except orjson.JSONDecodeError:
            body = None
        provider = provider_of(path, body)
        url = upstream_url(ups[provider], path, request.url.query)
        client = _client(request.app)
        if not _is_llm(request.method, body):  # e.g. GET /v1/models: plain passthrough, not a step
            if session.mode == "replay":
                return JSONResponse({"error": {"message": "agentvcr replay: non-LLM endpoint not recorded"}}, 404)
            r = await client.request(request.method, url, headers=fwd_headers(request.headers), content=raw)
            return Response(r.content, r.status_code, resp_headers(r.headers))

        seq = session.next_seq()
        d = session.llm_decide(seq, provider, path, body)
        t0 = time.perf_counter()
        if d.action == "miss":
            return JSONResponse({"error": {"type": "agentvcr_cassette_miss", "message":
                                           f"no recorded response matches this request (closest seq {d.info['closest_seq']})",
                                           **d.info}}, 409, headers={"x-agentvcr": "miss"})
        if d.action == "replay":
            e = d.entry
            session.record_llm(seq, provider, path, body, e.status, e.response, replayed_from=e)
            hdr = {"x-agentvcr": f"replay;level={d.info['level']};seq={e.seq}"}
            if e.stream and e.sse:
                return StreamingResponse(_sse_replay(e.sse), e.status, hdr, media_type="text/event-stream")
            return JSONResponse(e.response, e.status, hdr)

        sent = d.body
        content = raw if sent is body else orjson.dumps(sent)
        up = await client.send(client.build_request(request.method, url, headers=fwd_headers(request.headers),
                                                    content=content), stream=True)
        if "text/event-stream" not in up.headers.get("content-type", ""):
            data = await up.aread()
            await up.aclose()
            try:
                parsed = orjson.loads(data)
            except orjson.JSONDecodeError:
                parsed = data.decode("utf-8", "replace")
            session.record_llm(seq, provider, path, sent, up.status_code, parsed,
                               latency_ms=(time.perf_counter() - t0) * 1000, headers=dict(up.headers),
                               error=None if up.status_code < 400 else str(parsed)[:500])
            return Response(data, up.status_code, resp_headers(up.headers))

        asm = StreamAssembler(provider, path)

        async def tee():
            first = None
            try:
                async for chunk in up.aiter_raw():
                    if first is None:
                        first = time.perf_counter()
                    yield chunk  # client gets the bytes before we look at them
                    try:
                        asm.feed(chunk)
                    except Exception as ex:  # recording must never break the live stream
                        asm.errors.append(repr(ex))
            finally:
                await up.aclose()
                session.record_llm(seq, provider, path, sent, up.status_code, asm.result(), stream=True,
                                   sse=asm.raw_events, latency_ms=(time.perf_counter() - t0) * 1000,
                                   ttft_ms=(first - t0) * 1000 if first else None, headers=dict(up.headers),
                                   error="; ".join(asm.errors)[:500] or None)

        return StreamingResponse(tee(), up.status_code, resp_headers(up.headers))

    async def info(_: Request) -> Response:
        return JSONResponse(session.info())

    async def flush(_: Request) -> Response:
        session.flush()
        return JSONResponse(session.info())

    async def mcp_decide(request: Request) -> Response:
        j = await request.json()
        if j.get("launch"):  # lets a Standalone fork relaunch this server for live read-only calls
            session.trace.meta.setdefault("mcp_servers", {})[j.get("server", "")] = j["launch"]
        return JSONResponse(session.mcp_decide(j.get("server", ""), j["msg"]))

    async def mcp_record(request: Request) -> Response:
        j = await request.json()
        e = session.mcp_record(j["seq"], j.get("server", ""), j["msg"], j["response"], j.get("latency_ms", 0.0))
        return JSONResponse({"id": e.id, "seq": e.seq})

    async def alert(request: Request) -> Response:
        j = await request.json()
        e = session.alert(j["code"], j.get("text", ""), j.get("server", ""))
        return JSONResponse({"id": e.id, "seq": e.seq})

    from agentvcr.proxy.mcp_http_proxy import make_route  # local import: mcp_http_proxy imports helpers from here

    routes = [
        Route("/_vcr/session", info), Route("/_vcr/stats", info), Route("/_vcr/flush", flush, methods=["POST"]),
        Route("/_vcr/mcp/decide", mcp_decide, methods=["POST"]), Route("/_vcr/mcp/record", mcp_record, methods=["POST"]),
        Route("/_vcr/alert", alert, methods=["POST"]),
        make_route(session, mcp_upstreams or {}),
        Route("/{path:path}", llm, methods=["GET", "POST", "PUT", "DELETE", "PATCH"]),
    ]
    app = Starlette(routes=routes)
    app.state.session = session
    app.state.client = None
    return app


class ProxyServer:
    """uvicorn in a background thread (port 0 = pick a free port). Used by `agentvcr run`, fork and tests."""

    def __init__(self, app, host: str = "127.0.0.1", port: int = 0):
        import uvicorn
        self.server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning", lifespan="off",
                                                    access_log=False))
        self.host = host
        self._t = threading.Thread(target=self.server.run, daemon=True, name="agentvcr-proxy")

    def start(self) -> "ProxyServer":
        self._t.start()
        deadline = time.time() + 10
        while not self.server.started:
            if time.time() > deadline or not self._t.is_alive():
                raise RuntimeError("agentvcr proxy failed to start")
            time.sleep(0.01)
        return self

    @property
    def port(self) -> int:
        return self.server.servers[0].sockets[0].getsockname()[1]

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def stop(self) -> None:
        self.server.should_exit = True
        self._t.join(timeout=10)

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()
