"""Provider-specific request/response surgery shared by the proxy (hybrid edits) and the fork executor."""
from __future__ import annotations

import copy
import json
from typing import Any

from agentvcr.proxy.sse_assembler import tool_calls_of


def provider_of(endpoint: str, body: Any = None) -> str:
    if endpoint.rstrip("/").endswith("/messages"):
        return "anthropic"
    return "openai"


def get_system(body: dict) -> str:
    if "system" in body:
        s = body["system"]
        return s if isinstance(s, str) else " ".join(b.get("text", "") for b in s or [])
    if "instructions" in body:
        return body.get("instructions") or ""
    for m in body.get("messages") or []:
        if m.get("role") in ("system", "developer"):
            c = m.get("content")
            return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c or [])
    return ""


def set_system(body: dict, text: str, provider: str) -> dict:
    body = copy.deepcopy(body)
    if provider == "anthropic":
        body["system"] = text
    elif "input" in body and "messages" not in body:  # Responses API
        body["instructions"] = text
    else:
        msgs = body.setdefault("messages", [])
        for m in msgs:
            if m.get("role") in ("system", "developer"):
                m["content"] = text
                break
        else:
            msgs.insert(0, {"role": "system", "content": text})
    return body


def patch_last_tool_result(body: dict, text: str, provider: str) -> dict:
    body = copy.deepcopy(body)
    for m in reversed(body.get("messages") or []):
        if provider == "anthropic" and m.get("role") == "user" and isinstance(m.get("content"), list):
            blocks = [b for b in m["content"] if b.get("type") == "tool_result"]
            if blocks:
                blocks[-1]["content"] = text
                blocks[-1].pop("is_error", None)
                return body
        if provider != "anthropic" and m.get("role") == "tool":
            m["content"] = text
            return body
    raise ValueError("no tool result before this step to edit")


def apply_edits(body: dict, provider: str, system_prompt: str | None = None, model: str | None = None,
                tool_output: str | None = None) -> dict:
    if system_prompt is not None:
        body = set_system(body, system_prompt, provider)
    if model:
        body = {**body, "model": model}
    if tool_output is not None:
        body = patch_last_tool_result(body, tool_output, provider)
    return body


def assistant_message(resp: dict, provider: str) -> dict:
    if provider == "anthropic":
        content = [{k: v for k, v in b.items() if not k.startswith("_")} for b in resp.get("content") or []]
        return {"role": "assistant", "content": content}
    msg = dict(((resp.get("choices") or [{}])[0]).get("message") or {"role": "assistant", "content": ""})
    msg = {k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")}
    return msg


def tool_result_messages(results: list[tuple[dict, str, bool]], provider: str) -> list[dict]:
    """results: [(tool_call {id,name,args}, text, is_error)] -> messages to append."""
    if provider == "anthropic":
        return [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": tc["id"], "content": text,
                                              "is_error": err} for tc, text, err in results]}]
    return [{"role": "tool", "tool_call_id": tc["id"], "content": text} for tc, text, _ in results]


def mcp_result_text(response: Any) -> tuple[str, bool]:
    """MCP JSON-RPC {"result": ...} / {"error": ...} -> (text, is_error)."""
    if not isinstance(response, dict):
        return str(response), True
    if "error" in response:
        return (response["error"] or {}).get("message", json.dumps(response["error"])), True
    res = response.get("result") or {}
    text = "\n".join(c.get("text", "") for c in res.get("content") or [] if isinstance(c, dict))
    return text, bool(res.get("isError"))


__all__ = ["provider_of", "get_system", "set_system", "patch_last_tool_result", "apply_edits",
           "assistant_message", "tool_result_messages", "mcp_result_text", "tool_calls_of"]
