"""L2: compress the trace around L1 anchors, then ask an LLM judge for MAST labels + the root-cause step.

Config (OpenAI-compatible endpoint, any provider): AGENTVCR_L2_BASE_URL, AGENTVCR_L2_API_KEY, AGENTVCR_L2_MODEL.
Without them, a deterministic heuristic answers (tokens=0) so the UI/CLI never hard-fail.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from agentvcr.diagnose.l1_rules import MAST, root_candidates
from agentvcr.proxy.sse_assembler import text_of, tool_calls_of
from agentvcr.replay.adapters import mcp_result_text
from agentvcr.schemas import Entry, Finding, Trace

LABELS = [*sorted(set(MAST.values())), "FM-1.2 Disobey role specification", "FM-1.4 Loss of conversation history",
          "FM-2.1 Conversation reset", "FM-2.2 Fail to ask for clarification", "FM-2.3 Task derailment",
          "FM-2.4 Information withholding", "FM-2.5 Ignored other agent's input", "FM-3.3 Incorrect verification"]


def tokens(text: str) -> int:
    return len(text) // 4  # shortcut: chars/4 estimate, use the provider's usage when a real call is made


def _line(e: Entry) -> tuple[str, str]:
    """(header, body) for one step, provider-neutral."""
    if e.kind == "llm":
        tcs = tool_calls_of(e.response)
        body = "; ".join(f"call {t['name']}({json.dumps(t['args'], ensure_ascii=False)})" for t in tcs) or text_of(e.response)
        return f"[{e.seq}] LLM", body
    if e.kind == "mcp":
        txt, err = mcp_result_text(e.response)
        args = json.dumps((e.request.get("params") or {}).get("arguments", {}), ensure_ascii=False)
        return f"[{e.seq}] TOOL {e.tool_name or e.endpoint}{'(write)' if e.is_write else ''} {args}", ("ERROR " if err else "") + txt
    if e.kind == "message":
        r = e.response
        return f"[{e.seq}] {e.endpoint}", str(r.get("content", "") if isinstance(r, dict) else r)
    return f"[{e.seq}] {e.kind.upper()} {e.endpoint}", json.dumps(e.response, ensure_ascii=False)[:200]


def compress(entries: list[Entry], findings: list[Finding], near: int = 1, wide: int = 600, narrow: int = 100,
             budget_chars: int = 24000) -> str:
    """Fold every step to one line; anchors (L1 hits) and their neighbours keep more text. Shrinks until it fits."""
    anchors = {s for f in findings for s in (f.step, f.root_step) if s is not None}
    first_err = next((e.seq for e in entries if e.error or (e.kind == "mcp" and mcp_result_text(e.response)[1])), None)
    if first_err:
        anchors.add(first_err)
    while True:
        out = []
        for e in entries:
            head, body = _line(e)
            body = re.sub(r"\s+", " ", body).strip()
            lim = wide if any(abs(e.seq - a) <= near for a in anchors) else narrow
            out.append(f"{head}: {body[:lim]}{'…' if len(body) > lim else ''}")
        if anchors:
            out.append("L1 findings: " + "; ".join(f"step {f.step} {f.code} ({f.mast}): {f.message}" for f in findings[:12]))
        text = "\n".join(out)
        if len(text) <= budget_chars or narrow <= 20:
            return text
        wide, narrow = wide // 2, narrow // 2


def raw_prompt(entries: list[Entry]) -> str:
    """Baseline 1: the whole raw trace JSON, no compression."""
    return "\n".join(json.dumps({"step": e.seq, "kind": e.kind, "who": e.endpoint, "request": e.request,
                                 "response": e.response}, ensure_ascii=False, default=str) for e in entries)


PROMPT = """You debug failed LLM-agent runs. Find the EARLIEST step whose action made the task fail (the root cause, not
the symptom), the agent responsible, and the failure modes from this list:
{labels}
Answer only JSON: {{"step": <int>, "agent": "<name>", "labels": ["FM-x.y ..."], "reason": "<1-2 sentences>",
"fork_action": "<what to change at that step: system prompt / tool output / model>"}}

Task: {task}
Trace (one line per step, [n] = step number):
{trace}"""


def _parse(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def llm_config() -> dict | None:
    base, key, model = (os.environ.get(f"AGENTVCR_L2_{k}") for k in ("BASE_URL", "API_KEY", "MODEL"))
    return {"base": base.rstrip("/"), "key": key, "model": model} if base and key and model else None


def ask(prompt: str, cfg: dict, timeout: float = 120) -> tuple[dict, int]:
    r = httpx.post(f"{cfg['base']}/chat/completions", timeout=timeout,
                   headers={"authorization": f"Bearer {cfg['key']}"},
                   json={"model": cfg["model"], "temperature": 0, "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    body = r.json()
    u = body.get("usage") or {}
    return _parse(text_of(body)), int(u.get("prompt_tokens", 0)) + int(u.get("completion_tokens", 0)) or tokens(prompt)


def heuristic(entries: list[Entry], findings: list[Finding]) -> dict[str, Any]:
    cands = root_candidates(findings)
    step = cands[0] if cands else (entries[-1].seq if entries else None)
    f = next((x for x in findings if (x.root_step or x.step) == step), None)
    agent = next((e.endpoint for e in entries if e.seq == step and e.kind == "message"), "")
    return {"step": step, "agent": agent, "labels": [f.mast] if f else [], "candidates": cands,
            "reason": f.message if f else "no L1 anchor; defaulting to the last step", "fork_action": "", "source": "heuristic"}


def attribute(trace: Trace, entries: list[Entry], findings: list[Finding], raw: bool = False) -> dict[str, Any]:
    trace_text = raw_prompt(entries) if raw else compress(entries, findings)
    prompt = PROMPT.format(labels="\n".join(LABELS), task=str(trace.meta.get("task") or trace.meta.get("question") or trace.name)[:1000], trace=trace_text)
    cfg = llm_config()
    if not cfg:
        return {**heuristic(entries, findings), "tokens": 0, "prompt_tokens_est": tokens(prompt)}
    try:
        ans, used = ask(prompt, cfg)
    except (httpx.HTTPError, ValueError) as e:
        return {**heuristic(entries, findings), "tokens": 0, "prompt_tokens_est": tokens(prompt), "error": str(e)[:300]}
    step = ans.get("step")
    return {"step": step if isinstance(step, int) else None, "agent": ans.get("agent", ""), "labels": ans.get("labels") or [],
            "reason": ans.get("reason", ""), "fork_action": ans.get("fork_action", ""), "source": cfg["model"],
            "tokens": used, "prompt_tokens_est": tokens(prompt)}
