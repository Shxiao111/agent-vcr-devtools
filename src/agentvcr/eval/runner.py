"""Offline regression runner: run each task k times through the recording proxy, check final-state assertions,
diagnose, and compute pass@k / pass^k. Optional A/B pairwise LLM judge with position swap (de-biased).

Suite (JSON):
{"agent": ["{python}", "agent.py"], "cwd": "{here}", "env": {"AGENT_MODEL": "mock-agent"}, "k": 3,
 "tasks": [{"name": "daily", "env": {...}, "assert": [{"output_contains": "Summary"}, {"tool_ok": "db_insert"},
            {"file_contains": ["{state}/db.jsonl", "open_items"]}, {"no_l1_errors": true}, {"max_llm_steps": 10}]}]}
Env values may be lists (passed as a JSON argv string). Placeholders: {python} this interpreter, {here} the suite's folder, {state} a fresh per-trial folder.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from math import comb
from pathlib import Path
from typing import Any

from agentvcr.diagnose import diagnose
from agentvcr.replay.adapters import mcp_result_text
from agentvcr.schemas import Entry
from agentvcr.storage.sqlite_store import Store


def pass_at_k(n: int, c: int, k: int) -> float:
    """P(at least one of k samples passes) — unbiased estimator (Chen et al. 2021)."""
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """P(all k samples pass) — reliability (tau-bench pass^k)."""
    return comb(c, k) / comb(n, k) if n >= k else 0.0


def check(a: dict, output: str, entries: list[Entry], report) -> str | None:
    """One assertion -> None if it holds, else a short failure message."""
    calls = [e for e in entries if e.kind == "mcp" and e.endpoint == "tools/call"]
    llm = [e for e in entries if e.kind == "llm"]
    (key, val), = a.items()
    if key == "output_contains":
        return None if val in output else f"output lacks {val!r}"
    if key == "output_not_contains":
        return None if val not in output else f"output contains {val!r}"
    if key == "tool_ok":
        ok = [e for e in calls if e.tool_name == val and not e.error and not mcp_result_text(e.response)[1]]
        return None if ok else f"no successful {val} call"
    if key == "no_tool_errors":
        bad = [e.seq for e in calls if e.error or mcp_result_text(e.response)[1]]
        return None if not bad else f"tool errors at steps {bad}"
    if key == "file_contains":
        p, text = Path(val[0]), val[1]
        return None if p.exists() and text in p.read_text(encoding="utf-8") else f"{p.name} lacks {text!r}"
    if key == "max_llm_steps":
        return None if len(llm) <= val else f"{len(llm)} LLM steps > {val}"
    if key == "no_l1_errors":
        errs = sorted({f.code for f in report.findings if f.severity == "error"})
        return None if not errs else f"L1 errors: {', '.join(errs)}"
    raise ValueError(f"unknown assertion {key!r}")


def _fmt(v: Any, ctx: dict) -> Any:
    if isinstance(v, str):
        return v.format(**ctx)
    if isinstance(v, list):
        return [_fmt(x, ctx) for x in v]
    if isinstance(v, dict):
        return {k: _fmt(x, ctx) for k, x in v.items()}
    return v


def run_trial(cmd: list[str], cwd: str, env: dict, store: Store, home: Path, name: str, upstreams: dict | None = None,
              timeout: float = 300) -> tuple[Any, list[Entry], str, int]:
    from agentvcr.cli import agent_env
    from agentvcr.proxy.llm_proxy import ProxyServer, create_app
    from agentvcr.proxy.session import Session
    s = Session("record", store=store, home=home, name=name, upstreams=upstreams)
    s.trace.meta["agent"] = {"cmd": cmd, "cwd": cwd}
    with ProxyServer(create_app(s, upstreams)) as srv:
        e = {**agent_env(srv.url), **env}
        exe = shutil.which(cmd[0], path=e.get("PATH")) or cmd[0]
        try:
            p = subprocess.run([exe, *cmd[1:]], cwd=cwd, env=e, capture_output=True, text=True, timeout=timeout,
                               encoding="utf-8", errors="replace")
            out, rc = p.stdout.strip(), p.returncode
        except subprocess.TimeoutExpired:
            out, rc = "", -1
    s.trace.meta["output"] = out[-4000:]
    s.close("completed" if rc == 0 else "failed")
    return s.trace, store.entries(s.trace.id), out, rc


def run_suite(suite_path: str | Path, k: int | None = None, label: str = "", store: Store | None = None,
              home: Path | None = None, overrides: dict | None = None, upstreams: dict | None = None) -> dict:
    suite_path = Path(suite_path).resolve()
    try:
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{suite_path}: invalid suite JSON: {e}") from e
    tasks = suite.get("tasks") if isinstance(suite, dict) else None
    if not isinstance(tasks, list) or not all(isinstance(t, dict) and t.get("name") for t in tasks):
        raise ValueError(f'{suite_path}: suite needs "tasks": [{{"name": ..., "assert": [...]}}, ...]')
    home = Path(home or os.environ.get("AGENTVCR_HOME", ".agentvcr"))
    store = store or Store(home / "agentvcr.db")
    k = k or suite.get("k", 3)
    label = label or suite_path.stem
    out: dict[str, Any] = {"label": label, "suite": str(suite_path), "k": k, "created": time.time(), "tasks": []}
    for task in suite["tasks"]:
        trials = []
        for i in range(k):
            state = home / "eval" / label / task["name"] / str(i)
            shutil.rmtree(state, ignore_errors=True)
            state.mkdir(parents=True)
            ctx = {"python": sys.executable, "here": str(suite_path.parent), "state": str(state)}
            env = _fmt({**suite.get("env", {}), **task.get("env", {}), **(overrides or {})}, ctx)
            env = {n: json.dumps(v) if isinstance(v, list) else str(v) for n, v in env.items()}  # list -> JSON argv
            cmd, cwd = _fmt(task.get("agent", suite["agent"]), ctx), _fmt(suite.get("cwd", "{here}"), ctx)
            t0 = time.perf_counter()
            trace, entries, output, rc = run_trial(cmd, cwd, env, store, home, f"eval {label}/{task['name']}#{i}", upstreams)
            rep = diagnose(trace, entries)
            store.save_diagnosis(rep, time.time())
            fails = [m for a in _fmt(task.get("assert", []), ctx) if (m := check(a, output, entries, rep))]
            if rc != 0:
                fails.insert(0, f"agent exit code {rc}")
            llm = [e for e in entries if e.kind == "llm"]
            trials.append({"trace_id": trace.id, "passed": not fails, "failures": fails, "output": output[-1000:],
                           "tokens": sum(sum((e.usage or {}).values()) for e in llm), "llm_steps": len(llm),
                           "tool_calls": sum(e.kind == "mcp" and e.endpoint == "tools/call" for e in entries),
                           "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                           "findings": [f.code for f in rep.findings], "root_cause_step": rep.root_cause_step})
        c = sum(t["passed"] for t in trials)
        out["tasks"].append({"name": task["name"], "n": k, "c": c, "pass@k": pass_at_k(k, c, k), "pass^k": pass_hat_k(k, c, k),
                             "pass@1": c / k, "tokens": sum(t["tokens"] for t in trials),
                             "latency_ms": round(sum(t["latency_ms"] for t in trials) / k, 1), "trials": trials})
    ts = out["tasks"]
    out["summary"] = {"tasks": len(ts), "pass@k": sum(t["pass@k"] for t in ts) / max(len(ts), 1),
                      "pass^k": sum(t["pass^k"] for t in ts) / max(len(ts), 1), "tokens": sum(t["tokens"] for t in ts)}
    return out


# ------------------------------------------------------------------ pairwise judge (A/B position swap)
JUDGE = """Task: {task}
Which answer completes the task better? Reply with exactly "A", "B" or "TIE".
[Answer A]
{a}
[Answer B]
{b}"""


def pairwise_judge(task: str, out1: str, out2: str) -> dict:
    """Ask twice with positions swapped; only a consistent preference counts (removes position bias)."""
    import httpx
    from agentvcr.diagnose.l2_attributor import llm_config
    from agentvcr.proxy.sse_assembler import text_of
    cfg = llm_config()
    if not cfg:
        return {"winner": None, "reason": "no AGENTVCR_L2_* judge configured", "tokens": 0}
    votes, used = [], 0
    for a, b in ((out1, out2), (out2, out1)):
        r = httpx.post(f"{cfg['base']}/chat/completions", headers={"authorization": f"Bearer {cfg['key']}"}, timeout=120,
                       json={"model": cfg["model"], "temperature": 0,
                             "messages": [{"role": "user", "content": JUDGE.format(task=task, a=a, b=b)}]})
        r.raise_for_status()
        body = r.json()
        used += (body.get("usage") or {}).get("total_tokens", 0)
        votes.append(text_of(body).strip().upper()[:3])
    first = {"A": "v1", "B": "v2"}.get(votes[0][:1], "tie")
    second = {"A": "v2", "B": "v1"}.get(votes[1][:1], "tie")
    return {"winner": first if first == second else "tie", "votes": votes, "tokens": used}
