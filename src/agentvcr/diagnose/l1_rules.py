"""L1 deterministic diagnosis: 8 high-frequency failure classes, 0 tokens, milliseconds.

Each rule returns Findings with `step` (where it shows) and `root_step` (where to fork: usually the LLM decision
that caused it). Labels follow MAST (Cemri et al., NeurIPS 2025 D&B) failure modes; system-level faults that MAST
does not cover use AgentDebug-style `SYS-*` labels.
"""
from __future__ import annotations

import re
import statistics
from collections import defaultdict
from typing import Any

from agentvcr.proxy.sse_assembler import text_of, tool_calls_of
from agentvcr.replay.adapters import mcp_result_text
from agentvcr.replay.matcher import canonicalize
from agentvcr.schemas import Entry, Finding

MAST = {
    "REPEATED_CALL_LOOP": "FM-1.3 Step repetition",
    "SCHEMA_VIOLATION": "FM-1.1 Disobey task specification",
    "UNHANDLED_TOOL_ERROR": "FM-3.2 No or incomplete verification",
    "EMPTY_OR_TRUNCATED": "FM-3.1 Premature termination",
    "STDIO_POLLUTION": "SYS-tooling Environment / protocol fault",
    "TOKEN_SPIKE": "SYS-resource Context blow-up",
    "MAX_STEPS_EXCEEDED": "FM-1.5 Unaware of termination conditions",
    "HALLUCINATED_TOOL": "FM-2.6 Reasoning-action mismatch",
}
RULES = list(MAST)
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}
_SUCCESS_CLAIM = re.compile(r"\b(done|success|successfully|completed|recorded|saved|sent|finished)\b", re.I)
_ERROR_ACK = re.compile(r"\b(error|fail|failed|unable|could not|couldn't|cannot|problem|issue)\b", re.I)


def _f(code: str, step: int, msg: str, root: int | None = None, severity: str = "error", **ev) -> Finding:
    return Finding(code=code, severity=severity, step=step, root_step=root if root is not None else step,
                   message=msg, mast=MAST[code], evidence=ev)


def _tools(entries: list[Entry]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for e in entries:
        if e.kind == "mcp" and e.endpoint == "tools/list" and isinstance(e.response, dict):
            for t in (e.response.get("result") or {}).get("tools") or []:
                out[t["name"]] = t.get("inputSchema") or {}
        if e.kind == "llm" and isinstance(e.request, dict):  # tools declared to the LLM
            for t in e.request.get("tools") or []:
                fn = t.get("function") or t
                if fn.get("name"):
                    out.setdefault(fn["name"], fn.get("parameters") or fn.get("input_schema") or {})
    return out


def schema_errors(args: Any, schema: dict, path: str = "") -> list[str]:
    """Tiny JSON-Schema subset: type / required / properties / items / enum. Enough for tool inputSchema."""
    errs: list[str] = []
    t = schema.get("type")
    if t in _TYPES and not (isinstance(args, _TYPES[t]) and not (t in ("integer", "number") and isinstance(args, bool))):
        return [f"{path or '$'}: expected {t}, got {type(args).__name__}"]
    if "enum" in schema and args not in schema["enum"]:
        errs.append(f"{path or '$'}: {args!r} not in {schema['enum']}")
    if isinstance(args, dict):
        errs += [f"{path}.{k}: required" for k in schema.get("required") or [] if k not in args]
        for k, sub in (schema.get("properties") or {}).items():
            if k in args and isinstance(sub, dict):
                errs += schema_errors(args[k], sub, f"{path}.{k}")
    if isinstance(args, list) and isinstance(schema.get("items"), dict):
        for i, v in enumerate(args):
            errs += schema_errors(v, schema["items"], f"{path}[{i}]")
    return errs


def _cause(e: Entry, by_seq: dict[int, Entry]) -> int:
    c = e.meta.get("caused_by")
    if isinstance(c, int) and c in by_seq:
        return c
    prev = [s for s in by_seq if s < e.seq and by_seq[s].kind == "llm"]
    return max(prev) if prev else e.seq


def l1_live(entries: list[Entry], max_steps: int = 25, loop_n: int = 3, spike_ratio: float = 3.0,
            spike_min: int = 2000) -> list[Finding]:
    by_seq = {e.seq: e for e in entries}
    llm = [e for e in entries if e.kind == "llm"]
    calls = [e for e in entries if e.kind == "mcp" and e.endpoint == "tools/call"]
    tools = _tools(entries)
    out: list[Finding] = []

    # 1. REPEATED_CALL_LOOP: same tool + same canonical args >= loop_n times
    seen: dict[str, list[Entry]] = defaultdict(list)
    for e in calls:
        key = f"{e.tool_name}:{canonicalize((e.request.get('params') or {}).get('arguments'), False)}"
        seen[key].append(e)
        if len(seen[key]) == loop_n:
            first = seen[key][0]
            out.append(_f("REPEATED_CALL_LOOP", e.seq, f"{e.tool_name} called {loop_n}x with identical arguments "
                          f"(steps {', '.join(str(x.seq) for x in seen[key])})", _cause(first, by_seq),
                          steps=[x.seq for x in seen[key]]))

    # 2. SCHEMA_VIOLATION (tool args vs inputSchema; unparsable JSON args) + 8. HALLUCINATED_TOOL
    for e in llm:
        for tc in tool_calls_of(e.response):
            if tools and tc["name"] not in tools:
                out.append(_f("HALLUCINATED_TOOL", e.seq, f"LLM called unknown tool '{tc['name']}' (known: {', '.join(sorted(tools))})",
                              tool=tc["name"]))
                continue
            if isinstance(tc["args"], str):
                out.append(_f("SCHEMA_VIOLATION", e.seq, f"{tc['name']}: arguments are not valid JSON", raw=tc["args"][:200]))
            elif tc["name"] in tools and (errs := schema_errors(tc["args"] or {}, tools[tc["name"]])):
                out.append(_f("SCHEMA_VIOLATION", e.seq, f"{tc['name']}: {'; '.join(errs[:3])}", errors=errs))
        if isinstance(e.response, dict) and any(b.get("_invalid_json") for b in e.response.get("content") or [] if isinstance(b, dict)):
            out.append(_f("SCHEMA_VIOLATION", e.seq, "streamed tool_use input_json_delta did not form valid JSON"))
    for e in calls:  # server-side confirmation of a hallucinated tool
        err = (e.response or {}).get("error") if isinstance(e.response, dict) else None
        if err and err.get("code") in (-32601, -32602) and "unknown tool" in str(err.get("message", "")).lower() \
                and not any(f.code == "HALLUCINATED_TOOL" for f in out):
            out.append(_f("HALLUCINATED_TOOL", e.seq, f"server rejected unknown tool '{e.tool_name}'", _cause(e, by_seq)))

    # 3. UNHANDLED_TOOL_ERROR: tool errors that are retried unchanged or followed by a success claim
    # blocked = write frozen by agentvcr itself (fork / offline replay), not an agent failure
    errored = [e for e in calls if not e.meta.get("blocked") and (e.error or mcp_result_text(e.response)[1])]
    if errored:
        final = next((x for x in reversed(llm) if not tool_calls_of(x.response)), None)
        ftext = text_of(final.response) if final else ""
        first = errored[0]
        if final and final.seq > first.seq and _SUCCESS_CLAIM.search(ftext) and not _ERROR_ACK.search(ftext):
            out.append(_f("UNHANDLED_TOOL_ERROR", final.seq, f"{len(errored)} tool error(s) (first: {first.tool_name} @ step {first.seq}: "
                          f"{(first.error or mcp_result_text(first.response)[0])[:120]}) but the final answer claims success",
                          _cause(first, by_seq), errors=[x.seq for x in errored]))
        else:
            for e in errored:
                nxt = next((c for c in calls if c.seq > e.seq), None)
                if nxt and nxt.tool_name == e.tool_name and nxt.request == e.request:
                    out.append(_f("UNHANDLED_TOOL_ERROR", nxt.seq, f"{e.tool_name} failed and was retried unchanged",
                                  _cause(e, by_seq), severity="warning"))
                    break

    # 4. EMPTY_OR_TRUNCATED
    for e in llm:
        r = e.response if isinstance(e.response, dict) else {}
        fin = [c.get("finish_reason") for c in r.get("choices") or []] + [r.get("stop_reason")]
        if e.status >= 400 or "error" in r:
            out.append(_f("EMPTY_OR_TRUNCATED", e.seq, f"LLM call failed (HTTP {e.status})", severity="warning"))
        elif "length" in fin or "max_tokens" in fin:
            out.append(_f("EMPTY_OR_TRUNCATED", e.seq, "LLM output truncated by the token limit"))
        elif not text_of(r).strip() and not tool_calls_of(r):
            out.append(_f("EMPTY_OR_TRUNCATED", e.seq, "LLM returned neither text nor tool calls"))

    # 5. STDIO_POLLUTION
    pol = [e for e in entries if e.kind == "alert" and e.endpoint == "STDIO_POLLUTION"]
    if pol:
        out.append(_f("STDIO_POLLUTION", pol[0].seq, f"MCP server '{pol[0].meta.get('server', '')}' wrote {len(pol)} non-JSON-RPC "
                      f"line(s) to stdout, e.g. {str((pol[0].response or {}).get('text', ''))[:80]!r}", severity="warning",
                      count=len(pol)))

    # 6. TOKEN_SPIKE
    hist: list[int] = []
    for e in llm:
        n = (e.usage or {}).get("input_tokens", 0)
        if len(hist) >= 2 and n >= spike_min and n > spike_ratio * statistics.median(hist):
            out.append(_f("TOKEN_SPIKE", e.seq, f"input tokens jumped to {n} ({n / max(statistics.median(hist), 1):.1f}x the median)",
                          max((x.seq for x in entries if x.seq < e.seq), default=e.seq), severity="warning", tokens=n))
        if n:
            hist.append(n)

    # 7. MAX_STEPS_EXCEEDED
    if len(llm) >= max_steps or (llm and tool_calls_of(llm[-1].response) and llm[-1].seq == max(by_seq)):
        out.append(_f("MAX_STEPS_EXCEEDED", llm[-1].seq, f"run ended after {len(llm)} LLM steps without a final answer",
                      llm[0].seq, severity="warning"))
    return out


# ---------------------------------------------------------------- message-only traces (public datasets)
_ERR_TXT = re.compile(r"Traceback \(most recent call last\)|\bError:|\bexception\b|exitcode: 1|\bfailed\b|not found|"
                      r"unable to|cannot (?:find|access|locate)|no results|does not exist|invalid", re.I)
_STOP_TXT = re.compile(r"max(?:imum)? (?:number of )?(?:rounds|turns|steps|iterations)|step limit|round limit|"
                       r"terminat(?:e|ed) due to|exceeded", re.I)
_WORD = re.compile(r"\w+")


def _sim(a: str, b: str) -> float:
    x, y = set(_WORD.findall(a.lower())), set(_WORD.findall(b.lower()))
    return len(x & y) / len(x | y) if x and y else 0.0


def l1_messages(entries: list[Entry]) -> list[Finding]:
    msgs = [(e.seq, e.endpoint or "", str((e.response or {}).get("content", "") if isinstance(e.response, dict) else e.response))
            for e in entries if e.kind == "message"]
    out: list[Finding] = []
    for i, (seq, who, txt) in enumerate(msgs):  # repetition: same speaker, near-identical content
        if len(txt) < 40:
            if not txt.strip():
                out.append(_f("EMPTY_OR_TRUNCATED", seq, f"{who}: empty message", severity="warning"))
            continue
        reps = [s for s, w, t in msgs[:i] if w == who and _sim(t, txt) >= 0.9]
        if len(reps) == 2:
            out.append(_f("REPEATED_CALL_LOOP", seq, f"{who} repeated near-identical content 3x", reps[0], steps=[*reps, seq]))
        if _ERR_TXT.search(txt):
            out.append(_f("UNHANDLED_TOOL_ERROR", seq, f"{who}: error/failed result: {_ERR_TXT.search(txt).group(0)!r}",
                          severity="warning", agent=who))
        if _STOP_TXT.search(txt):
            out.append(_f("MAX_STEPS_EXCEEDED", seq, f"{who}: hit a round/step limit", severity="warning"))
    return out


def run_l1(entries: list[Entry], **kw) -> list[Finding]:
    live = any(e.kind in ("llm", "mcp") for e in entries)
    return l1_live(entries, **kw) if live else l1_messages(entries)


def root_candidates(findings: list[Finding], k: int = 3) -> list[int]:
    """Rank fork points: errors before warnings, earliest first (MAST: early failures cascade)."""
    ranked = sorted(findings, key=lambda f: (f.severity != "error", f.root_step if f.root_step is not None else f.step))
    out: list[int] = []
    for f in ranked:
        s = f.root_step if f.root_step is not None else f.step
        if s not in out:
            out.append(s)
    for n in ((out[0] - 1, out[0] + 1) if out else ()):  # cause sits at or next to the first symptom: fill spare slots
        if len(out) < k and n >= 1 and n not in out:
            out.append(n)
    return out[:k]
