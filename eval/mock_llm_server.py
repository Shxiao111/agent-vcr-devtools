"""Deterministic mock LLM upstream (OpenAI Chat Completions + Anthropic Messages, SSE and JSON).

It plays a scripted tool-calling "brain" so the demo agent runs real multi-step loops with zero cost:
  model mock-agent        normal 7-LLM-step task (list/read/read/search/db_insert/send_email/final)
  model mock-agent-bug    injected defect: db_insert with a string row, retried 3x unchanged, then false success
                          (fixed when the system prompt contains "JSON object")
  model mock-loop         reads the same file over and over
  model mock-hallucinate  calls a tool that does not exist
  model mock-chat         plain streamed text (for proxy overhead benchmarks)
  model mock-l2           L2 attributor: JSON (wrapped in prose + code fence) naming the first step of the L1 findings line
  model mock-judge        pairwise judge: prefers the longer answer ("A"/"B"/"TIE")
  model mock-judge-biased pairwise judge that always says "A" (position bias the swap must cancel)
System prompt containing "UPPERCASE" upper-cases the final answer; "no email" skips send_email.
Responses carry random ids/timestamps on purpose (real-world nondeterminism).

Run: python eval/mock_llm_server.py --port 9100 --ttft-ms 150 --tps 60
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import uuid
from collections import Counter

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route


def _tool_results_openai(body: dict) -> tuple[str, list[str]]:
    system, results = "", []
    for m in body.get("messages", []):
        if m.get("role") in ("system", "developer"):
            c = m.get("content")
            system += c if isinstance(c, str) else " ".join(p.get("text", "") for p in c or [])
        elif m.get("role") == "tool":
            c = m.get("content")
            results.append(c if isinstance(c, str) else json.dumps(c))
    return system, results


def _tool_results_anthropic(body: dict) -> tuple[str, list[str]]:
    sys_ = body.get("system") or ""
    system = sys_ if isinstance(sys_, str) else " ".join(b.get("text", "") for b in sys_)
    results = []
    for m in body.get("messages", []):
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    c = b.get("content")
                    if isinstance(c, list):
                        c = " ".join(x.get("text", "") for x in c)
                    results.append(c or "")
    return system, results


def plan(model: str, system: str, results: list[str], max_tokens: int | None = None):
    """Return ("tool", name, args) or ("text", str)."""
    n = len(results)
    if model.startswith("mock-chat"):
        k = max_tokens or 64
        return ("text", " ".join(f"tok{i}" for i in range(k)))
    if model.startswith("mock-loop"):
        if n == 0:
            return ("tool", "list_files", {"dir": "."})
        if n < 6:
            return ("tool", "read_file", {"path": "notes.md"})
        return ("text", "I keep reading notes.md.")
    if model.startswith("mock-hallucinate"):
        if n == 0:
            return ("tool", "list_files", {"dir": "."})
        if n == 1:
            return ("tool", "summarize_file", {"path": "notes.md"})
        return ("text", "Summarized.")
    todo = results[2] if n > 2 else ""
    open_items = sum(1 for line in todo.splitlines() if line.strip().startswith("- [ ]"))
    script: list = [
        ("tool", "list_files", {"dir": "."}),
        ("tool", "read_file", {"path": "notes.md"}),
        ("tool", "read_file", {"path": "todo.md"}),
        ("tool", "search", {"query": "deadline"}),
    ]
    buggy = model.startswith("mock-agent-bug") and "JSON object" not in system
    if buggy:
        bad = ("tool", "db_insert", {"table": "summaries", "row": f"open_items={open_items}"})
        script += [bad, bad, bad]
        final = "All done, the summary was saved and emailed."
    else:
        script.append(("tool", "db_insert", {"table": "summaries", "row": {"title": "daily", "open_items": open_items}}))
        if "no email" not in system:
            script.append(("tool", "send_email", {"to": "team@example.com", "subject": "Daily summary",
                                                   "body": f"{open_items} open items today."}))
        last = (results[-1] if results else "")[:60].replace("\n", " ")
        final = f"Summary: {open_items} open items recorded. Last tool output: {last}"
    if "UPPERCASE" in system:
        final = final.upper()
    return script[n] if n < len(script) else ("text", final)


def judge_text(model: str, prompt: str) -> str | None:
    """Non-agent "judge" models: structured answers derived from the prompt, so tests check what was actually sent."""
    if model == "mock-l2":
        m = re.search(r"L1 findings: step (\d+) \w+ \((FM-[\d.]+[^)]*)\)", prompt)
        step = int(m.group(1)) if m else None
        who = re.search(rf"^\[{step}\] (\S+)", prompt, re.M) if step else None
        ans = {"step": step, "agent": who.group(1) if who else "", "labels": [m.group(2)] if m else [],
               "reason": "first anchored failure", "fork_action": "system prompt"}
        return f"Here is my analysis.\n```json\n{json.dumps(ans)}\n```"
    if model == "mock-judge-biased":
        return "A"
    if model == "mock-judge":
        a = re.search(r"\[Answer A\]\n(.*)\n\[Answer B\]\n(.*)\Z", prompt, re.S)
        la, lb = (len(a.group(1)), len(a.group(2))) if a else (0, 0)
        return "A" if la > lb else "B" if lb > la else "TIE"
    return None


def _chunks(s: str, size: int = 7) -> list[str]:
    return [s[i:i + size] for i in range(0, len(s), size)] or [""]


class Mock:
    def __init__(self, ttft_ms: float = 0, tps: float = 0):
        self.ttft = ttft_ms / 1000
        self.tps = tps
        self.calls: Counter = Counter()
        self.prompts: list[str] = []  # last-message prompts sent to the judge models

    async def _tick(self):
        if self.tps:
            await asyncio.sleep(1 / self.tps)

    # ---------------- OpenAI ----------------
    async def openai(self, request: Request):
        body = await request.json()
        self.calls["openai"] += 1
        model = body.get("model", "mock-agent")
        msgs = body.get("messages") or [{}]
        if (jt := judge_text(model, str(msgs[-1].get("content", "")))) is not None:
            self.calls[model] += 1
            self.prompts.append(msgs[-1].get("content", ""))
            usage = {"prompt_tokens": len(json.dumps(msgs)) // 4, "completion_tokens": len(jt) // 4}
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
            return JSONResponse({"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
                                 "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": jt},
                                                              "finish_reason": "stop"}], "usage": usage})
        system, results = _tool_results_openai(body)
        action = plan(model, system, results, body.get("max_tokens") or body.get("max_completion_tokens"))
        cid, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())
        in_tok = len(json.dumps(body.get("messages", []))) // 4
        if action[0] == "tool":
            call = {"id": f"call_{uuid.uuid4().hex[:16]}", "type": "function",
                    "function": {"name": action[1], "arguments": json.dumps(action[2])}}
            message, finish, out_tok = {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls", 20
        else:
            message, finish, out_tok = {"role": "assistant", "content": action[1]}, "stop", len(action[1].split())
        usage = {"prompt_tokens": in_tok, "completion_tokens": out_tok, "total_tokens": in_tok + out_tok}
        if not body.get("stream"):
            await asyncio.sleep(self.ttft)
            return JSONResponse({"id": cid, "object": "chat.completion", "created": created, "model": model,
                                 "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage})

        def chunk(delta, fin=None, **extra):
            d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": fin}], **extra}
            return f"data: {json.dumps(d)}\n\n"

        async def gen():
            await asyncio.sleep(self.ttft)
            yield chunk({"role": "assistant", "content": ""})
            if action[0] == "tool":
                yield chunk({"tool_calls": [{"index": 0, "id": call["id"], "type": "function",
                                             "function": {"name": action[1], "arguments": ""}}]})
                for frag in _chunks(call["function"]["arguments"]):
                    await self._tick()
                    yield chunk({"tool_calls": [{"index": 0, "function": {"arguments": frag}}]})
            else:
                for i, w in enumerate(action[1].split(" ")):
                    await self._tick()
                    yield chunk({"content": (" " if i else "") + w})
            yield chunk({}, finish)
            if (body.get("stream_options") or {}).get("include_usage"):
                yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [], 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    # ---------------- Anthropic ----------------
    async def anthropic(self, request: Request):
        body = await request.json()
        self.calls["anthropic"] += 1
        model = body.get("model", "mock-agent")
        system, results = _tool_results_anthropic(body)
        action = plan(model, system, results, body.get("max_tokens"))
        mid = f"msg_{uuid.uuid4().hex[:20]}"
        in_tok = len(json.dumps(body.get("messages", []))) // 4
        blocks = []
        if body.get("thinking"):
            blocks.append({"type": "thinking", "thinking": "Let me decide the next step.", "signature": "sig"})
        if action[0] == "tool":
            blocks.append({"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:20]}", "name": action[1], "input": action[2]})
            stop, out_tok = "tool_use", 20
        else:
            blocks.append({"type": "text", "text": action[1]})
            stop, out_tok = "end_turn", len(action[1].split())
        msg = {"id": mid, "type": "message", "role": "assistant", "model": model, "content": blocks,
               "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": in_tok, "output_tokens": out_tok}}
        if not body.get("stream"):
            await asyncio.sleep(self.ttft)
            return JSONResponse(msg)

        def ev(name, data):
            return f"event: {name}\ndata: {json.dumps(data)}\n\n"

        async def gen():
            await asyncio.sleep(self.ttft)
            start = {**msg, "content": [], "stop_reason": None, "usage": {"input_tokens": in_tok, "output_tokens": 1}}
            yield ev("message_start", {"type": "message_start", "message": start})
            for i, b in enumerate(blocks):
                if b["type"] == "text":
                    yield ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
                    for j, w in enumerate(b["text"].split(" ")):
                        await self._tick()
                        yield ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                         "delta": {"type": "text_delta", "text": (" " if j else "") + w}})
                elif b["type"] == "thinking":
                    yield ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "thinking", "thinking": ""}})
                    yield ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": b["thinking"]}})
                    yield ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "signature_delta", "signature": b["signature"]}})
                else:
                    yield ev("content_block_start", {"type": "content_block_start", "index": i,
                                                     "content_block": {"type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}})
                    for frag in _chunks(json.dumps(b["input"])):
                        await self._tick()
                        yield ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                         "delta": {"type": "input_json_delta", "partial_json": frag}})
                yield ev("content_block_stop", {"type": "content_block_stop", "index": i})
            yield ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                       "usage": {"output_tokens": out_tok}})
            yield ev("message_stop", {"type": "message_stop"})

        return StreamingResponse(gen(), media_type="text/event-stream")

    async def stats(self, request: Request):
        if request.method == "DELETE":
            self.calls.clear()
        return JSONResponse(dict(self.calls))


def create_app(ttft_ms: float = 0, tps: float = 0) -> Starlette:
    m = Mock(ttft_ms, tps)
    app = Starlette(routes=[
        Route("/v1/chat/completions", m.openai, methods=["POST"]),
        Route("/v1/messages", m.anthropic, methods=["POST"]),
        Route("/stats", m.stats, methods=["GET", "DELETE"]),
    ])
    app.state.mock = m
    return app


if __name__ == "__main__":
    import uvicorn

    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=9100)
    p.add_argument("--ttft-ms", type=float, default=0)
    p.add_argument("--tps", type=float, default=0)
    a = p.parse_args()
    if sys.platform == "win32":  # default 15.6 ms timer tick quantizes asyncio.sleep -> TTFT jitter swamps proxy overhead
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
    uvicorn.run(create_app(a.ttft_ms, a.tps), host="127.0.0.1", port=a.port, log_level="warning")
