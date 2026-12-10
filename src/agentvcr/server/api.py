"""Local DevTools backend: JSON API over the SQLite store + the packaged React UI as static files."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agentvcr.proxy.sse_assembler import text_of, tool_calls_of
from agentvcr.replay.adapters import get_system, mcp_result_text
from agentvcr.replay.matcher import canonicalize, json_diff
from agentvcr.schemas import Entry, ForkEdits
from agentvcr.storage import cassette_io
from agentvcr.storage.sqlite_store import Store

STATIC = Path(__file__).parent / "static"


class ForkReq(BaseModel):
    step: int
    mode: str = "standalone"
    edits: ForkEdits = ForkEdits()
    allow_writes: bool = False
    agent_cmd: list[str] | None = None


class ImportReq(BaseModel):
    path: str


def summarize(e: Entry) -> dict[str, Any]:
    """One-line view of a step for the timeline and the branch diff."""
    if e.kind == "llm":
        calls = tool_calls_of(e.response)
        text = text_of(e.response)
        title = ", ".join(f"{c['name']}()" for c in calls) if calls else (text[:80] or "(empty)")
        return {"title": title, "text": text, "tool_calls": calls}
    if e.kind == "mcp":
        text, err = mcp_result_text(e.response)
        title = f"{e.tool_name}({', '.join(f'{k}={v!r}' for k, v in ((e.request.get('params') or {}).get('arguments') or {}).items())[:80]})" \
            if e.tool_name else e.endpoint
        return {"title": title, "text": text, "is_error": err}
    return {"title": e.endpoint, "text": (e.response or {}).get("text", "") if isinstance(e.response, dict) else str(e.response)}


def create_app(home: str | Path | None = None) -> FastAPI:
    home = Path(home or os.environ.get("AGENTVCR_HOME", ".agentvcr"))
    store = Store(home / "agentvcr.db")
    app = FastAPI(title="agentvcr DevTools", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.store = store

    def trace_or_404(tid: str):
        t = store.get_trace(tid)
        if not t:
            raise HTTPException(404, f"trace {tid} not found")
        return t

    @app.get("/api/health")
    def health():
        return {"ok": True, "home": str(home)}

    @app.get("/api/traces")
    def traces():
        return store.list_traces()

    @app.get("/api/traces/{tid}")
    def trace(tid: str):
        t = trace_or_404(tid)
        entries = store.entries(tid)
        diag = store.get_diagnosis(tid)
        return {"trace": t, "children": store.children(tid),
                "steps": [{**e.model_dump(), "summary": summarize(e),
                           "system": get_system(e.request) if e.kind == "llm" and isinstance(e.request, dict) else None}
                          for e in entries],
                "diagnosis": diag}

    @app.delete("/api/traces/{tid}")
    def delete(tid: str):
        trace_or_404(tid)
        store.delete_trace(tid)
        return {"deleted": tid}

    @app.post("/api/traces/{tid}/fork")
    def fork_(tid: str, req: ForkReq):
        from agentvcr.replay.fork_engine import fork
        trace_or_404(tid)
        try:
            kw = dict(store=store, home=home, allow_writes=req.allow_writes)
            if req.mode == "hybrid" and req.agent_cmd:
                kw["agent_cmd"] = req.agent_cmd
            return fork(tid, req.step, req.edits, mode=req.mode, **kw)
        except ValueError as ex:
            raise HTTPException(400, str(ex))

    @app.post("/api/traces/{tid}/diagnose")
    def diagnose_(tid: str, l2: bool = False):
        from agentvcr.diagnose import diagnose
        trace_or_404(tid)
        r = diagnose(store.get_trace(tid), store.entries(tid), use_l2=l2)
        import time
        store.save_diagnosis(r, time.time())
        return r

    @app.get("/api/diff")
    def diff(a: str, b: str):
        """Step-aligned structural diff between two branches (by seq)."""
        ea = {e.seq: e for e in store.entries(trace_or_404(a).id)}
        eb = {e.seq: e for e in store.entries(trace_or_404(b).id)}
        rows = []
        for seq in sorted(set(ea) | set(eb)):
            x, y = ea.get(seq), eb.get(seq)
            row: dict[str, Any] = {"seq": seq, "a": x and {"kind": x.kind, "replayed": x.replayed, **summarize(x)},
                                   "b": y and {"kind": y.kind, "replayed": y.replayed, **summarize(y)}}
            if x and y:
                llm = x.kind == "llm"
                d = json_diff(canonicalize({"request": x.request, "response": x.response}, llm),
                              canonicalize({"request": y.request, "response": y.response}, llm), limit=30)
                # random ids / timestamps differ on every live call: "changed" means the step's meaning changed
                row["changed"] = (row["a"]["title"], row["a"]["text"]) != (row["b"]["title"], row["b"]["text"])                     or canonicalize(x.request, llm) != canonicalize(y.request, llm)
                row["diff"] = d
            else:
                row["changed"], row["diff"] = True, []
            rows.append(row)
        return {"a": a, "b": b, "rows": rows, "first_divergence": next((r["seq"] for r in rows if r["changed"]), None)}

    @app.get("/api/search")
    def search(q: str):
        return store.search(q)

    @app.post("/api/import")
    def import_(req: ImportReq):
        try:
            t, entries = cassette_io.read_cassette(req.path)
        except (OSError, cassette_io.CassetteError) as ex:
            raise HTTPException(400, str(ex))
        t.cassette_path = req.path
        store.import_trace(t, entries)
        return {"id": t.id, "steps": len(entries)}

    if (STATIC / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=STATIC / "assets", check_dir=False), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            f = (STATIC / path).resolve()
            if path and f.is_file() and STATIC.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(STATIC / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def no_ui():
            return {"message": "UI not built: cd web && npm install && npm run build"}

    return app
