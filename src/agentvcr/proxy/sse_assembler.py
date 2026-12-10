"""Incremental SSE parsing + reassembly of streamed LLM responses into the non-stream-equivalent body.

The proxy forwards bytes untouched; this state machine runs on the side (O(chunk) per feed) and handles:
  * events split across arbitrary TCP chunk boundaries (even mid-line / mid-UTF-8 char)
  * OpenAI Chat `delta.content`, `delta.reasoning_content`, fragmented `delta.tool_calls[index].function.arguments`
  * Anthropic `text_delta`, `thinking_delta`/`signature_delta`, fragmented `input_json_delta.partial_json`
  * OpenAI Responses API (takes the final `response.completed` object)
"""
from __future__ import annotations

import json
from typing import Any


class SSEParser:
    """Bytes in, complete events out. Keeps the raw event block for byte-faithful replay."""

    def __init__(self) -> None:
        self._buf = b""
        self.raw_events: list[str] = []

    def feed(self, chunk: bytes) -> list[tuple[str | None, str]]:
        self._buf = (self._buf + chunk).replace(b"\r\n", b"\n")  # also joins a CRLF split across chunks
        events = []
        while b"\n\n" in self._buf:
            block, self._buf = self._buf.split(b"\n\n", 1)
            text = block.decode("utf-8", errors="replace")
            if not text.strip():
                continue
            self.raw_events.append(text + "\n\n")
            name, data = None, []
            for line in text.split("\n"):
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    data.append(line[5:].lstrip(" ") if line[5:6] == " " else line[5:])
            if data:
                events.append((name, "\n".join(data)))
        return events


class StreamAssembler:
    def __init__(self, provider: str, endpoint: str = "") -> None:
        self.provider = provider
        self.kind = "responses" if endpoint.endswith("/responses") else provider
        self.parser = SSEParser()
        self.errors: list[str] = []
        # openai chat state
        self._base: dict[str, Any] = {}
        self._choices: dict[int, dict[str, Any]] = {}
        self._usage: dict | None = None
        # anthropic state
        self._msg: dict[str, Any] = {}
        self._blocks: dict[int, dict[str, Any]] = {}
        # responses state
        self._final: dict | None = None
        self._text = ""

    @property
    def raw_events(self) -> list[str]:
        return self.parser.raw_events

    def feed(self, chunk: bytes) -> None:
        for name, data in self.parser.feed(chunk):
            if data.strip() == "[DONE]":
                continue
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                self.errors.append(data[:200])
                continue
            if self.kind == "anthropic":
                self._anthropic(obj)
            elif self.kind == "responses":
                self._responses(name, obj)
            else:
                self._openai(obj)

    # ---------- OpenAI Chat ----------
    def _openai(self, obj: dict) -> None:
        if not self._base:
            self._base = {k: obj.get(k) for k in ("id", "created", "model", "system_fingerprint") if k in obj}
        if obj.get("usage"):
            self._usage = obj["usage"]
        for ch in obj.get("choices") or []:
            st = self._choices.setdefault(ch.get("index", 0), {"role": "assistant", "content": "", "reasoning": "",
                                                               "tools": {}, "finish_reason": None})
            d = ch.get("delta") or {}
            st["content"] += d.get("content") or ""
            st["reasoning"] += d.get("reasoning_content") or d.get("reasoning") or ""
            for tc in d.get("tool_calls") or []:
                t = st["tools"].setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                                "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    t["id"] = tc["id"]
                fn = tc.get("function") or {}
                t["function"]["name"] += fn.get("name") or ""
                t["function"]["arguments"] += fn.get("arguments") or ""
            if ch.get("finish_reason"):
                st["finish_reason"] = ch["finish_reason"]

    # ---------- Anthropic ----------
    def _anthropic(self, obj: dict) -> None:
        t = obj.get("type")
        if t == "message_start":
            self._msg = dict(obj.get("message") or {})
        elif t == "content_block_start":
            b = dict(obj.get("content_block") or {})
            if b.get("type") == "tool_use":
                b["_json"] = ""
            self._blocks[obj.get("index", len(self._blocks))] = b
        elif t == "content_block_delta":
            b = self._blocks.setdefault(obj.get("index", 0), {"type": "text", "text": ""})
            d = obj.get("delta") or {}
            dt = d.get("type")
            if dt == "text_delta":
                b["text"] = b.get("text", "") + d.get("text", "")
            elif dt == "input_json_delta":
                b["_json"] = b.get("_json", "") + d.get("partial_json", "")
            elif dt == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
            elif dt == "signature_delta":
                b["signature"] = b.get("signature", "") + d.get("signature", "")
        elif t == "message_delta":
            self._msg.update(obj.get("delta") or {})
            if obj.get("usage"):
                self._msg["usage"] = {**(self._msg.get("usage") or {}), **obj["usage"]}
        elif t == "error":
            self.errors.append(json.dumps(obj.get("error")))

    # ---------- OpenAI Responses ----------
    def _responses(self, name: str | None, obj: dict) -> None:
        t = obj.get("type") or name or ""
        if t in ("response.completed", "response.failed", "response.incomplete"):
            self._final = obj.get("response")
        elif t == "response.output_text.delta":
            self._text += obj.get("delta", "")

    def result(self) -> dict[str, Any]:
        if self.kind == "anthropic":
            content = []
            for i in sorted(self._blocks):
                b = dict(self._blocks[i])
                if b.get("type") == "tool_use":
                    raw = b.pop("_json", "")
                    try:
                        b["input"] = json.loads(raw) if raw else b.get("input", {})
                    except json.JSONDecodeError:
                        b["input"], b["_invalid_json"] = raw, True
                content.append(b)
            return {**self._msg, "content": content}
        if self.kind == "responses":
            return self._final or {"object": "response", "output_text": self._text, "_incomplete": True}
        choices = []
        for i in sorted(self._choices):
            st = self._choices[i]
            msg: dict[str, Any] = {"role": "assistant", "content": st["content"] or None}
            if st["reasoning"]:
                msg["reasoning_content"] = st["reasoning"]
            if st["tools"]:
                msg["tool_calls"] = [st["tools"][k] for k in sorted(st["tools"])]
            choices.append({"index": i, "message": msg, "finish_reason": st["finish_reason"]})
        out = {**self._base, "object": "chat.completion", "choices": choices}
        if self._usage:
            out["usage"] = self._usage
        return out


def normalize_usage(body: Any) -> dict[str, int] | None:
    u = body.get("usage") if isinstance(body, dict) else None
    if not u:
        return None
    return {"input_tokens": int(u.get("prompt_tokens", u.get("input_tokens", 0)) or 0),
            "output_tokens": int(u.get("completion_tokens", u.get("output_tokens", 0)) or 0)}


def tool_calls_of(body: Any) -> list[dict[str, Any]]:
    """Provider-neutral [{id, name, args(dict|str)}] from a (assembled) LLM response body."""
    out: list[dict[str, Any]] = []
    if not isinstance(body, dict):
        return out
    for ch in body.get("choices") or []:
        for tc in (ch.get("message") or {}).get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw = fn.get("arguments") or ""
            try:
                args = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                args = raw
            out.append({"id": tc.get("id"), "name": fn.get("name"), "args": args})
    for b in body.get("content") or [] if isinstance(body.get("content"), list) else []:
        if isinstance(b, dict) and b.get("type") == "tool_use":
            out.append({"id": b.get("id"), "name": b.get("name"), "args": b.get("input")})
    for item in body.get("output") or []:  # Responses API
        if isinstance(item, dict) and item.get("type") == "function_call":
            try:
                args = json.loads(item.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = item.get("arguments")
            out.append({"id": item.get("call_id"), "name": item.get("name"), "args": args})
    return out


def text_of(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    parts = [(ch.get("message") or {}).get("content") or "" for ch in body.get("choices") or []]
    if isinstance(body.get("content"), list):
        parts += [b.get("text", "") for b in body["content"] if isinstance(b, dict) and b.get("type") == "text"]
    if body.get("output_text"):
        parts.append(body["output_text"])
    return "".join(p for p in parts if isinstance(p, str))
