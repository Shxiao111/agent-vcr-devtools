"""Tiny MCP server over stdio (JSON-RPC 2.0, newline-delimited) with read and write tools.

Write tools leave observable side effects in $DEMO_STATE_DIR (default ./.state):
  db_insert  -> db.jsonl      send_email -> outbox.jsonl
so tests can prove replay causes 0 side effects.
--noisy prints log lines to stdout (a common MCP bug) to exercise STDIO_POLLUTION detection.
--tools a,b exposes only those tools (lets tests split the toolset across several MCP servers).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
WORKSPACE = Path(os.environ.get("DEMO_WORKSPACE", HERE / "workspace"))
STATE = Path(os.environ.get("DEMO_STATE_DIR", HERE / ".state"))
NOISY = "--noisy" in sys.argv
ONLY = set(sys.argv[sys.argv.index("--tools") + 1].split(",")) if "--tools" in sys.argv else None

TOOLS = [
    {"name": "list_files", "description": "List files in a workspace directory",
     "inputSchema": {"type": "object", "properties": {"dir": {"type": "string"}}, "required": ["dir"]},
     "annotations": {"readOnlyHint": True}},
    {"name": "read_file", "description": "Read a workspace file",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
     "annotations": {"readOnlyHint": True}},
    {"name": "search", "description": "Search all workspace files for a keyword",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
     "annotations": {"readOnlyHint": True}},
    {"name": "db_insert", "description": "Insert a row (JSON object) into a table",
     "inputSchema": {"type": "object", "properties": {"table": {"type": "string"}, "row": {"type": "object"}},
                     "required": ["table", "row"], "additionalProperties": False},
     "annotations": {"destructiveHint": True}},
    {"name": "send_email", "description": "Send an email",
     "inputSchema": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"},
                                                      "body": {"type": "string"}}, "required": ["to", "subject", "body"]},
     "annotations": {"destructiveHint": True}},
]


def _safe(p: str) -> Path:
    full = (WORKSPACE / p).resolve()
    if WORKSPACE.resolve() not in full.parents and full != WORKSPACE.resolve():
        raise ValueError("path escapes workspace")
    return full


def _append(name: str, obj: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def call_tool(name: str, args: dict) -> tuple[str, bool]:
    if name == "list_files":
        return "\n".join(sorted(x.name for x in _safe(args.get("dir", ".")).iterdir())), False
    if name == "read_file":
        f = _safe(args["path"])
        return (f.read_text(encoding="utf-8"), False) if f.exists() else (f"file not found: {args['path']}", True)
    if name == "search":
        q = args["query"].lower()
        hits = [f"{f.name}:{i + 1}: {line}" for f in sorted(WORKSPACE.iterdir()) if f.is_file()
                for i, line in enumerate(f.read_text(encoding="utf-8").splitlines()) if q in line.lower()]
        return "\n".join(hits) or "no matches", False
    if name == "db_insert":
        if not isinstance(args.get("row"), dict):
            return "ValidationError: 'row' must be a JSON object", True
        _append("db.jsonl", {"table": args["table"], "row": args["row"]})
        return f"inserted 1 row into {args['table']}", False
    if name == "send_email":
        _append("outbox.jsonl", args)
        return f"email sent to {args['to']}", False
    raise KeyError(name)


def handle(msg: dict) -> dict | None:
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return None  # notification
    if method == "initialize":
        result = {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "demo-mcp", "version": "0.1.0"}}
    elif method == "tools/list":
        result = {"tools": [t for t in TOOLS if ONLY is None or t["name"] in ONLY]}
    elif method == "tools/call":
        p = msg.get("params", {})
        try:
            if ONLY is not None and p.get("name") not in ONLY:
                raise KeyError(p.get("name"))
            text, is_err = call_tool(p.get("name"), p.get("arguments") or {})
        except KeyError:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"Unknown tool: {p.get('name')}"}}
        except Exception as e:  # tool bug -> MCP tool error result
            text, is_err = f"{type(e).__name__}: {e}", True
        result = {"content": [{"type": "text", "text": text}], "isError": is_err}
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main() -> None:
    out = sys.stdout.buffer
    if NOISY:
        out.write(b"[demo-mcp] starting up, loading config...\n")
        out.flush()
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if NOISY and msg.get("method") == "tools/call":
            out.write(f"DEBUG: calling {msg['params'].get('name')}\n".encode())
        resp = handle(msg)
        if resp is not None:
            out.write(json.dumps(resp).encode() + b"\n")
        out.flush()


if __name__ == "__main__":
    main()
