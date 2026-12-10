"""Multi-step demo agent: official OpenAI / Anthropic SDK + an MCP stdio server.

The agent knows nothing about agentvcr. To record/replay it you only change:
  OPENAI_BASE_URL / ANTHROPIC_BASE_URL  -> the agentvcr proxy
  MCP_SERVER_CMD                        -> prefixed with `agentvcr mcp-stdio --proxy <url> --`
Env:
  AGENT_PROVIDER openai|anthropic (default openai)   AGENT_MODEL (default mock-agent)
  AGENT_SYSTEM   system prompt                       AGENT_STREAM 1|0 (default 1)
  MCP_SERVER_CMD JSON array or shell string (default: python mcp_server.py)
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).parent
DEFAULT_SYSTEM = "You are a diligent ops assistant. Summarize the team notes, record a summary row and email the team."
TASK = "Prepare today's summary from the workspace notes and todo list, store it and email it to the team."


class MCPClient:
    def __init__(self, cmd: list[str]):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=HERE)
        self._id = 0
        self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                    "clientInfo": {"name": "demo-agent", "version": "0.1"}})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, msg: dict) -> None:
        self.p.stdin.write(json.dumps(msg).encode() + b"\n")
        self.p.stdin.flush()

    def request(self, method: str, params: dict) -> dict:
        self._id += 1
        self._send({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("MCP server closed the pipe")
            msg = json.loads(line)  # a polluted stdout would crash a naive client like this one
            if msg.get("id") == self._id:
                if "error" in msg:
                    return {"content": [{"type": "text", "text": msg["error"]["message"]}], "isError": True}
                return msg["result"]

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait(timeout=10)


def _text(result: dict) -> str:
    return "\n".join(c.get("text", "") for c in result.get("content", []))


def run_openai(mcp: MCPClient, tools: list[dict], model: str, system: str, stream: bool) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "sk-demo-NOT-A-REAL-KEY-0123456789abcdef"))
    otools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                "parameters": t["inputSchema"]}} for t in tools]
    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": TASK}]
    user = f"demo-{uuid.uuid4()}"  # dynamic field on purpose: breaks naive hash matching
    for _ in range(20):
        if stream:
            content, calls = "", {}
            for ch in client.chat.completions.create(model=model, messages=messages, tools=otools, stream=True, user=user,
                                                     stream_options={"include_usage": True}):
                if not ch.choices:
                    continue
                d = ch.choices[0].delta
                content += d.content or ""
                for tc in d.tool_calls or []:
                    c = calls.setdefault(tc.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    c["id"] = tc.id or c["id"]
                    if tc.function:
                        c["function"]["name"] += tc.function.name or ""
                        c["function"]["arguments"] += tc.function.arguments or ""
            tool_calls = [calls[i] for i in sorted(calls)]
        else:
            m = client.chat.completions.create(model=model, messages=messages, tools=otools, user=user).choices[0].message
            content = m.content or ""
            tool_calls = [tc.model_dump() for tc in m.tool_calls or []]
        if not tool_calls:
            return content
        messages.append({"role": "assistant", "content": content or None, "tool_calls": tool_calls})
        for tc in tool_calls:
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            res = mcp.request("tools/call", {"name": tc["function"]["name"], "arguments": args})
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": _text(res)})
    return "(step limit reached)"


def run_anthropic(mcp: MCPClient, tools: list[dict], model: str, system: str, stream: bool) -> str:
    from anthropic import Anthropic

    client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", "sk-ant-demo-NOT-A-REAL-KEY-0123456789"))
    atools = [{"name": t["name"], "description": t.get("description", ""), "input_schema": t["inputSchema"]} for t in tools]
    messages: list[dict] = [{"role": "user", "content": TASK}]
    meta = {"user_id": f"demo-{uuid.uuid4()}"}
    for _ in range(20):
        kw = dict(model=model, max_tokens=1024, system=system, messages=messages, tools=atools, metadata=meta)
        if stream:
            with client.messages.stream(**kw) as s:
                msg = s.get_final_message()
        else:
            msg = client.messages.create(**kw)
        blocks = [b.model_dump(exclude_none=True) for b in msg.content]
        uses = [b for b in blocks if b["type"] == "tool_use"]
        if not uses:
            return "".join(b.get("text", "") for b in blocks)
        messages.append({"role": "assistant", "content": blocks})
        results = []
        for u in uses:
            res = mcp.request("tools/call", {"name": u["name"], "arguments": u["input"]})
            results.append({"type": "tool_result", "tool_use_id": u["id"], "content": _text(res),
                            "is_error": bool(res.get("isError"))})
        messages.append({"role": "user", "content": results})
    return "(step limit reached)"


def main() -> None:
    raw = os.environ.get("MCP_SERVER_CMD")
    if not raw:
        cmd = [sys.executable, str(HERE / "mcp_server.py")]
    else:
        cmd = json.loads(raw) if raw.lstrip().startswith("[") else shlex.split(raw)
    mcp = MCPClient(cmd)
    tools = mcp.request("tools/list", {})["tools"]
    provider = os.environ.get("AGENT_PROVIDER", "openai")
    model = os.environ.get("AGENT_MODEL", "mock-agent")
    system = os.environ.get("AGENT_SYSTEM", DEFAULT_SYSTEM)
    stream = os.environ.get("AGENT_STREAM", "1") == "1"
    run = run_anthropic if provider == "anthropic" else run_openai
    try:
        answer = run(mcp, tools, model, system, stream)
    finally:
        mcp.close()
    print(answer)


if __name__ == "__main__":
    main()
