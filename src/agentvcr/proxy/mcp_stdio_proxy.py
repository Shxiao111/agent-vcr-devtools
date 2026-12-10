"""MCP stdio MITM: sits between the agent (our stdin/stdout) and the real server subprocess.

    agentvcr mcp-stdio [--proxy URL] [--name NAME] -- <real server command...>

* every client request goes through the proxy brain (`/_vcr/mcp/decide`): reply from cassette / block a write /
  forward to the real server; responses are paired by JSON-RPC id and recorded via `/_vcr/mcp/record`.
* the real server is spawned lazily, only when something must actually go live (offline replay spawns nothing);
  if the client's handshake was replayed, the cached initialize is replayed to the server first.
* any server stdout line that is not a JSON-RPC object is reported as a STDIO_POLLUTION alert and NOT forwarded,
  so a chatty server cannot crash the client's JSON parser.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import httpx


class StdioMITM:
    def __init__(self, cmd: list[str], proxy: str, name: str):
        self.cmd, self.name = cmd, name
        self.http = httpx.Client(base_url=proxy, timeout=60, trust_env=False)
        self.out_lock = threading.Lock()
        self.child: subprocess.Popen | None = None
        self.pending: dict[str, tuple[int, dict, float]] = {}
        self.init_msg: dict | None = None
        self.handshake_done = threading.Event()
        self.reader: threading.Thread | None = None

    # ---- io helpers
    def to_client(self, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode() + b"\n"
        with self.out_lock:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()

    def to_server(self, obj: dict) -> None:
        self.child.stdin.write(json.dumps(obj, ensure_ascii=False).encode() + b"\n")
        self.child.stdin.flush()

    def post(self, path: str, payload: dict) -> dict | None:
        try:
            r = self.http.post(path, json=payload)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as ex:
            print(f"[agentvcr mcp-stdio] proxy unreachable ({ex}); passing through unrecorded", file=sys.stderr)
            return None

    # ---- server side
    def ensure_child(self, replay_handshake: bool) -> None:
        if self.child:
            return
        self.child = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None)
        self.reader = threading.Thread(target=self.read_server, daemon=True)
        self.reader.start()
        if replay_handshake and self.init_msg:
            self.to_server({**self.init_msg, "id": "agentvcr-init"})
            self.handshake_done.wait(30)
            self.to_server({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def read_server(self) -> None:
        for raw in self.child.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
                ok = isinstance(msg, dict) and msg.get("jsonrpc") == "2.0"
            except json.JSONDecodeError:
                ok = False
            if not ok:
                print(f"[agentvcr] STDIO_POLLUTION from '{self.name}': {line[:200]}", file=sys.stderr)
                self.post("/_vcr/alert", {"code": "STDIO_POLLUTION", "text": line, "server": self.name})
                continue
            if msg.get("id") == "agentvcr-init" and "method" not in msg:
                self.handshake_done.set()
                continue
            key = json.dumps(msg.get("id"))
            if "method" not in msg and key in self.pending:
                seq, req, t0 = self.pending.pop(key)
                if seq is not None:
                    self.post("/_vcr/mcp/record", {"seq": seq, "server": self.name, "msg": req, "response": msg,
                                                   "latency_ms": (time.perf_counter() - t0) * 1000})
            self.to_client(msg)
        # server gone: answer what's in flight and exit, else the client blocks forever on a pipe we keep open
        rc = self.child.wait()
        for _, req, _ in list(self.pending.values()):
            self.to_client({"jsonrpc": "2.0", "id": req["id"],
                            "error": {"code": -32000, "message": f"MCP server '{self.name}' exited (rc={rc})"}})
        sys.stderr.flush()
        os._exit(rc)

    # ---- client side
    def run(self) -> int:
        for raw in sys.stdin.buffer:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                print(f"[agentvcr mcp-stdio] dropping non-JSON client line: {line[:200]}", file=sys.stderr)
                continue
            if not isinstance(msg, dict):
                continue
            if "method" in msg and "id" in msg:  # request
                if msg["method"] == "initialize":
                    self.init_msg = msg
                d = self.post("/_vcr/mcp/decide", {"server": self.name, "msg": msg,
                                                   "launch": {"cmd": self.cmd, "cwd": os.getcwd()} if msg["method"] == "initialize" else None})
                if d and d["action"] == "reply":
                    self.to_client(d["message"])
                    continue
                is_init = msg["method"] == "initialize"
                self.ensure_child(replay_handshake=not is_init)
                self.pending[json.dumps(msg["id"])] = (d["seq"] if d else None, msg, time.perf_counter())
                self.to_server(msg)
            elif self.child:  # notification / response to a server request
                self.to_server(msg)
            # else: notification before any live server (e.g. replayed handshake) - nothing to deliver it to
        if self.child:
            self.child.stdin.close()
            try:
                self.child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.child.kill()
            self.reader.join(timeout=5)
            return self.child.returncode or 0
        return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(prog="agentvcr mcp-stdio")
    p.add_argument("--proxy", default=os.environ.get("AGENTVCR_PROXY", "http://127.0.0.1:8787"))
    p.add_argument("--name", default=None)
    p.add_argument("rest", nargs="*")
    a = p.parse_args(argv)
    cmd = cmd or a.rest
    if not cmd:
        p.error("missing server command after --")
    return run(cmd, a.proxy, a.name or os.path.basename(cmd[-1]).split(".")[0])


def run(cmd: list[str], proxy: str, name: str) -> int:
    return StdioMITM(cmd, proxy, name).run()


if __name__ == "__main__":
    sys.exit(main())
