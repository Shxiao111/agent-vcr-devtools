"""Five self-validation experiments. Every number written to eval/results/ is measured on this machine.

  exp1 perf      proxy TTFT overhead (concurrency 1/10/30), proxy RSS, MCP stdio round-trip overhead, `agentvcr ui` cold start
  exp2 matcher   30 perturbed replay scenarios (3 recorded runs x 10 perturbations): strict vs canonical vs 3-level+cursor,
                 hit rate / prompt-edit hit rate / false hits / write side-effect leak rate
  exp3 diagnose  99 public failure traces (MAST + Who&When): L1 rules vs baselines; L2 / raw-LLM only if AGENTVCR_L2_* is set
  exp4 mttr      10 injected-defect tasks x 5 fix iterations to pass^3=100%: full re-runs vs diagnose + time-travel fork
  exp5 sweep     fuzzy matcher (threshold, MSG_FLOOR) grid with the number/negation guard off and on: recall on exp2's P1-P9 and
                 benign rewordings vs false hits on hard negatives (eval/matcher_pairs.json + edited recordings); offline, ~1 min

Run: uv run python eval/run_benchmarks.py [exp1 exp2 exp3 exp4 exp5] [--quick]
"""
from __future__ import annotations

import asyncio
import copy
import json
import os
import random
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
RES = EVAL / "results"
DEMO = ROOT / "examples" / "demo_mcp_agent"
PY = sys.executable
sys.path.insert(0, str(EVAL))
os.environ["NO_PROXY"] = ",".join(filter(None, [os.environ.get("NO_PROXY"), "127.0.0.1,localhost"]))
FAKE = {"OPENAI_API_KEY": "sk-demo-NOT-A-REAL-KEY-0123456789abcdef", "ANTHROPIC_API_KEY": "sk-ant-demo-NOT-A-REAL-KEY-0123456789"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout: float = 20) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            if httpx.get(url, timeout=1, trust_env=False).status_code < 500:
                return time.perf_counter() - t0
        except httpx.HTTPError:
            pass
        time.sleep(0.01)
    raise TimeoutError(url)


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def save(name: str, data: dict, md: str) -> None:
    d = RES / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    (d / "summary.md").write_text(md, encoding="utf-8")
    print(md)


def agentvcr_cmd() -> list[str]:
    exe = Path(PY).with_name("agentvcr.exe" if os.name == "nt" else "agentvcr")
    return [str(exe)] if exe.exists() else [PY, "-m", "agentvcr.cli"]


def rss_mb(pid: int, children: bool = True) -> float:
    import psutil
    p = psutil.Process(pid)
    procs = [p, *(p.children(recursive=True) if children else [])]
    return sum(x.memory_info().rss for x in procs) / 2**20


def demo_env(url: str, state: Path, **extra) -> dict:
    from agentvcr.cli import agent_env
    mcp = [PY, "-m", "agentvcr.proxy.mcp_stdio_proxy", "--name", "demo", "--", PY, str(DEMO / "mcp_server.py")]
    return {**agent_env(url), **FAKE, "DEMO_STATE_DIR": str(state), "MCP_SERVER_CMD": json.dumps(mcp), **extra}


# =============================================================================================== exp1
async def _stream_batch(base: str, n: int, conc: int, max_tokens: int) -> tuple[list[float], list[float]]:
    ttft, total = [], []
    sem = asyncio.Semaphore(conc)
    body = {"model": "mock-chat", "stream": True, "max_tokens": max_tokens, "messages": [{"role": "user", "content": "hi"}]}
    async with httpx.AsyncClient(timeout=120, trust_env=False, limits=httpx.Limits(max_connections=conc + 5)) as c:
        async def one():
            async with sem:
                t0 = time.perf_counter()
                first = None
                async with c.stream("POST", f"{base}/v1/chat/completions", json=body,
                                    headers={"authorization": "Bearer sk-bench-NOT-REAL"}) as r:
                    async for chunk in r.aiter_raw():
                        if first is None and chunk:
                            first = time.perf_counter() - t0
                ttft.append(first * 1000)
                total.append((time.perf_counter() - t0) * 1000)
        await asyncio.gather(*(one() for _ in range(n)))
    return ttft, total


def _mcp_rtt(cmd: list[str], n: int, env: dict) -> list[float]:
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, cwd=str(DEMO))

    def rpc(i, method, params):
        p.stdin.write((json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params}) + "\n").encode())
        p.stdin.flush()
        while True:
            m = json.loads(p.stdout.readline())
            if m.get("id") == i:
                return m
    rpc(0, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "bench", "version": "0"}})
    p.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
    rpc(1, "tools/list", {})
    out = []
    for i in range(n):
        t0 = time.perf_counter()
        rpc(10 + i, "tools/call", {"name": "read_file", "arguments": {"path": "notes.md"}})
        out.append((time.perf_counter() - t0) * 1000)
    p.stdin.close()
    p.wait(10)
    return out


def exp1(quick: bool) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="vcr_exp1_"))
    mport, pport = free_port(), free_port()
    env = {**os.environ, "AGENTVCR_HOME": str(tmp / "home")}
    mock = subprocess.Popen([PY, str(EVAL / "mock_llm_server.py"), "--port", str(mport), "--ttft-ms", "150", "--tps", "60"], env=env)
    proxy = subprocess.Popen([*agentvcr_cmd(), "proxy", "--record", str(tmp / "bench.vcr.jsonl"), "--port", str(pport),
                              "--openai-upstream", f"http://127.0.0.1:{mport}"], env=env, stderr=subprocess.DEVNULL)
    direct, proxied = f"http://127.0.0.1:{mport}", f"http://127.0.0.1:{pport}"
    rows, data = [], {"config": {"mock_ttft_ms": 150, "mock_tps": 60, "max_tokens": 32}, "levels": {}}
    try:
        wait_http(direct + "/stats")
        wait_http(proxied + "/_vcr/session")
        data["proxy_rss_idle_mb"] = round(rss_mb(proxy.pid), 1)
        asyncio.run(_stream_batch(direct, 3, 3, 4))  # warm-up both paths
        asyncio.run(_stream_batch(proxied, 3, 3, 4))
        peak = 0.0
        for conc in (1, 10, 30):
            n = (10 if quick else 30) if conc == 1 else conc * (2 if quick else 4)
            d_ttft, d_tot = asyncio.run(_stream_batch(direct, n, conc, 32))
            p_ttft, p_tot = asyncio.run(_stream_batch(proxied, n, conc, 32))
            peak = max(peak, rss_mb(proxy.pid))
            lv = {"n": n, "direct_ttft_p50": statistics.median(d_ttft), "proxy_ttft_p50": statistics.median(p_ttft),
                  "direct_ttft_p95": pct(d_ttft, 95), "proxy_ttft_p95": pct(p_ttft, 95),
                  "direct_total_p50": statistics.median(d_tot), "proxy_total_p50": statistics.median(p_tot)}
            lv["overhead_ttft_p50_ms"] = lv["proxy_ttft_p50"] - lv["direct_ttft_p50"]
            lv["overhead_ttft_p95_ms"] = lv["proxy_ttft_p95"] - lv["direct_ttft_p95"]
            data["levels"][conc] = {k: round(v, 2) if isinstance(v, float) else v for k, v in lv.items()}
            rows.append(f"| {conc} | {n} | {lv['direct_ttft_p50']:.1f} / {lv['direct_ttft_p95']:.1f} | "
                        f"{lv['proxy_ttft_p50']:.1f} / {lv['proxy_ttft_p95']:.1f} | **{lv['overhead_ttft_p50_ms']:+.1f}** / "
                        f"{lv['overhead_ttft_p95_ms']:+.1f} | {lv['direct_total_p50']:.0f} → {lv['proxy_total_p50']:.0f} |")
        data["proxy_rss_peak_mb"] = round(peak, 1)
        # MCP stdio: direct server vs wrapped by StdioMITM (record mode, every call goes through the proxy brain)
        n = 50 if quick else 200
        mcp_env = {**env, "DEMO_STATE_DIR": str(tmp / "st"), "AGENTVCR_PROXY": proxied}
        d = _mcp_rtt([PY, str(DEMO / "mcp_server.py")], n, mcp_env)
        w = _mcp_rtt([PY, "-m", "agentvcr.proxy.mcp_stdio_proxy", "--name", "demo", "--", PY, str(DEMO / "mcp_server.py")], n, mcp_env)
        data["mcp_stdio"] = {"n": n, "direct_p50": round(statistics.median(d), 2), "proxy_p50": round(statistics.median(w), 2),
                             "direct_p95": round(pct(d, 95), 2), "proxy_p95": round(pct(w, 95), 2)}
    finally:
        proxy.terminate()
        mock.terminate()
        proxy.wait(10)
        mock.wait(10)
    # cold start: process spawn -> /api/health 200 -> index.html served
    starts, rss = [], []
    for i in range(3):
        port = free_port()
        h = tmp / f"ui{i}"
        t0 = time.perf_counter()
        ui = subprocess.Popen([*agentvcr_cmd(), "ui", "--no-open", "--port", str(port)], env={**env, "AGENTVCR_HOME": str(h)},
                              stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        try:
            wait_http(f"http://127.0.0.1:{port}/api/health")
            assert "<div id=\"root\">" in httpx.get(f"http://127.0.0.1:{port}/", trust_env=False).text
            starts.append(time.perf_counter() - t0)
            httpx.get(f"http://127.0.0.1:{port}/api/traces", trust_env=False)
            rss.append(rss_mb(ui.pid))
        finally:
            ui.terminate()
            ui.wait(10)
    data["ui_cold_start_s"] = [round(x, 3) for x in starts]
    data["ui_cold_start_p50_s"] = round(statistics.median(starts), 3)
    data["ui_rss_mb"] = round(max(rss), 1)
    shutil.rmtree(tmp, ignore_errors=True)
    m = data["mcp_stdio"]
    md = "\n".join([
        "# exp1 — proxy overhead & footprint", "",
        f"Mock upstream: TTFT 150 ms, 60 tok/s, 32 tokens/stream (OpenAI SSE). Proxy = `agentvcr proxy --record` subprocess "
        f"(full record path: tee + reassembly + redaction + SQLite/JSONL writer).", "",
        "| concurrency | requests | direct TTFT p50 / p95 (ms) | proxy TTFT p50 / p95 (ms) | added TTFT p50 / p95 (ms) | total p50 (ms) |",
        "|---|---|---|---|---|---|", *rows, "",
        f"- MCP stdio round-trip (`tools/call read_file`, n={m['n']}): direct p50 {m['direct_p50']} ms / p95 {m['direct_p95']} ms → "
        f"via StdioMITM p50 {m['proxy_p50']} ms / p95 {m['proxy_p95']} ms",
        f"- Proxy RSS (process tree): idle {data['proxy_rss_idle_mb']} MB, peak under load {data['proxy_rss_peak_mb']} MB",
        f"- `agentvcr ui` cold start → API + SPA served: p50 {data['ui_cold_start_p50_s']} s (runs: {data['ui_cold_start_s']}), RSS {data['ui_rss_mb']} MB",
        "- Method: the mock sets 1 ms timer resolution on Windows (the default 15.6 ms tick quantized `asyncio.sleep`, so batch medians jumped by a whole tick). The proxy's upstream pool keeps up to 512 idle connections; with httpx's default cap of 20, every burst above it re-dialed sockets (previous run: +20.8 ms p50 at c=30).",
        "- Langfuse v3 Docker stack: **not run** (no Docker stack on this machine); no number is claimed for it."])
    save("exp1_perf", data, md)
    return data


# =============================================================================================== exp2
def record_demo(home: Path, mock_url: str, **env) -> tuple:
    from agentvcr.proxy.llm_proxy import ProxyServer, create_app
    from agentvcr.proxy.session import Session
    from agentvcr.storage.sqlite_store import Store
    store = Store(home / "agentvcr.db")
    s = Session("record", store=store, home=home, name=" ".join(f"{k}={v}" for k, v in env.items()))
    ups = {"openai": mock_url, "anthropic": mock_url}
    with ProxyServer(create_app(s, ups)) as srv:
        e = demo_env(srv.url, home / f"state_{s.trace.id}", **env)
        s.trace.meta["agent"] = {"cmd": [PY, str(DEMO / "agent.py")], "cwd": str(DEMO)}
        p = subprocess.run([PY, str(DEMO / "agent.py")], env=e, capture_output=True, text=True, timeout=180, cwd=str(DEMO))
    s.trace.meta["output"] = p.stdout.strip()
    s.close("completed" if p.returncode == 0 else "failed")
    return s, store


_IDS = re.compile(r"\b(call|toolu)_[A-Za-z0-9]+")


def _walk(o, fn):
    if isinstance(o, dict):
        return {k: _walk(v, fn) for k, v in o.items()}
    if isinstance(o, list):
        return [_walk(v, fn) for v in o]
    return fn(o)


def _reorder(o):
    if isinstance(o, dict):
        return {k: _reorder(o[k]) for k in reversed(list(o))}
    if isinstance(o, list):
        return [_reorder(v) for v in o]
    return o


def _system_edit(req: dict, fn) -> dict:
    if isinstance(req.get("system"), str):
        req["system"] = fn(req["system"])
    for m in req.get("messages") or []:
        if m.get("role") in ("system", "developer") and isinstance(m.get("content"), str):
            m["content"] = fn(m["content"])
    return req


def _args_reformat(req: dict) -> dict:
    for m in req.get("messages") or []:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                a = json.loads(fn.get("arguments") or "{}")
                fn["arguments"] = json.dumps(_reorder(a), separators=(", ", ": "), ensure_ascii=False)
            except json.JSONDecodeError:
                pass
    return req


def _tool_output_drift(req: dict) -> dict:
    """Tool results differ slightly between runs (e.g. a timestamp in a file listing)."""
    def drift(s):
        return s + " (as of 2026-12-10T09:00:00Z)" if isinstance(s, str) and len(s) > 20 else s
    for m in req.get("messages") or []:
        if m.get("role") == "tool":
            m["content"] = drift(m.get("content"))
        if isinstance(m.get("content"), list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    b["content"] = drift(b.get("content"))
    return req


def _volatile(kind: str, req: dict) -> dict:
    if kind == "llm":
        req.update(user=f"u-{uuid.uuid4()}", metadata={"request_id": str(uuid.uuid4())})
        if req.get("stream") and "messages" in req and "system" not in req:
            req["stream_options"] = {"include_usage": True}
    else:
        req.setdefault("params", {})["_meta"] = {"progressToken": uuid.uuid4().hex}
    return req


def _new_ids(req: dict) -> dict:
    fresh: dict[str, str] = {}
    return _walk(req, lambda v: _IDS.sub(lambda m: fresh.setdefault(m.group(0), f"{m.group(1)}_{uuid.uuid4().hex[:24]}"), v)
                 if isinstance(v, str) else v)


def _negative(kind: str, req: dict) -> tuple[dict, bool]:
    """A real semantic change: the replay must MISS (returns req, expect_hit)."""
    if kind == "mcp" and req.get("method") == "tools/call":
        args = req["params"].setdefault("arguments", {})
        for k in ("path", "query", "dir", "to"):
            if k in args:
                args[k] = "zz-" + str(args[k]) + "-other"
                return req, False
        if "row" in args:
            args["row"] = {"title": "weekly", "open_items": 42}
            return req, False
        return req, True
    if kind == "llm":
        def swap(s):  # a different user task -> recorded answers are no longer valid
            return "Translate the attached contract into French and list every termination clause." if isinstance(s, str) else s
        for m in req.get("messages") or []:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                m["content"] = swap(m["content"])
                return req, False
        return req, True
    return req, True


PERTURB = {
    "P1 exact": lambda k, r: (r, True),
    "P2 key-order": lambda k, r: (_reorder(r), True),
    "P3 volatile fields": lambda k, r: (_volatile(k, r), True),
    "P4 new tool-call ids": lambda k, r: (_new_ids(r) if k == "llm" else r, True),
    "P5 args re-serialized": lambda k, r: (_args_reformat(r) if k == "llm" else r, True),
    "P6 prompt micro-edit": lambda k, r: (_system_edit(r, lambda s: s + " Be concise.") if k == "llm" else r, True),
    "P7 tool-output drift": lambda k, r: (_tool_output_drift(r) if k == "llm" else r, True),
    "P8 noise combo (P2+P3+P4+P5)": lambda k, r: (_args_reformat(_new_ids(_volatile(k, _reorder(r)))) if k == "llm"
                                                   else _volatile(k, _reorder(r)), True),
    "P9 noise + prompt edit": lambda k, r: (_system_edit(_args_reformat(_new_ids(_volatile(k, _reorder(r)))), lambda s: s + " Be concise.")
                                            if k == "llm" else _volatile(k, _reorder(r)), True),
    "P10 semantic change (must miss)": _negative,
}
CONFIGS = {"strict hash": ("strict",), "canonical": ("strict", "canonical"), "3-level + cursor": ("strict", "canonical", "fuzzy")}


def record_bases(tmp: Path) -> dict:
    """The 3 demo runs exp2 and exp5 perturb, recorded against the local mock LLM."""
    from agentvcr.proxy.llm_proxy import ProxyServer
    from mock_llm_server import create_app as mock_app
    bases = {"openai-stream": {"AGENT_PROVIDER": "openai"}, "anthropic-stream": {"AGENT_PROVIDER": "anthropic"},
             "openai-bug(3x same write)": {"AGENT_PROVIDER": "openai", "AGENT_MODEL": "mock-agent-bug", "AGENT_STREAM": "0"}}
    recs = {}
    with ProxyServer(mock_app()) as mock:
        for name, env in bases.items():
            s, _ = record_demo(tmp / name.split("(")[0], mock.url, **env)
            recs[name] = s
    return recs


def matchable(s) -> list:
    return [e for e in sorted(s.entries, key=lambda e: e.seq) if e.kind in ("llm", "mcp")]


def exp2(quick: bool) -> dict:
    from agentvcr.proxy.session import Session
    from agentvcr.replay.matcher import Matcher
    tmp = Path(tempfile.mkdtemp(prefix="vcr_exp2_"))
    recs = record_bases(tmp)
    agg = {c: {"pos": 0, "hit": 0, "wrong": 0, "neg": 0, "false_hit": 0, "writes": 0, "leak": 0,
               "prompt_pos": 0, "prompt_hit": 0} for c in CONFIGS}
    per = {c: {} for c in CONFIGS}
    ours_forwarded_writes, ours_writes = 0, 0
    scenarios = 0
    for bname, s in recs.items():
        entries = matchable(s)
        for pname, fn in PERTURB.items():
            scenarios += 1
            random.seed(hash((bname, pname)) & 0xffff)
            reqs = []
            for e in entries:
                r, expect = fn(e.kind, copy.deepcopy(e.request))
                reqs.append((e, r, expect))
            for cname, levels in CONFIGS.items():
                m = Matcher(entries, levels=levels)
                ok = tot = 0
                for e, r, expect in reqs:
                    res = m.match(e.kind, e.endpoint, r)
                    a = agg[cname]
                    if expect:
                        a["pos"] += 1
                        tot += 1
                        good = res.hit and res.entry.seq == e.seq
                        a["hit"] += good
                        ok += good
                        a["wrong"] += res.hit and not good
                        if pname.startswith(("P6", "P9")) and e.kind == "llm":
                            a["prompt_pos"] += 1
                            a["prompt_hit"] += good
                    else:
                        a["neg"] += 1
                        a["false_hit"] += res.hit
                    if e.is_write:  # naive VCR policy: a cassette miss falls through to the real tool (vcrpy new_episodes)
                        a["writes"] += 1
                        a["leak"] += not res.hit
                per[cname].setdefault(pname, [0, 0])
                per[cname][pname][0] += ok
                per[cname][pname][1] += tot
            # ours, end to end through the Session brain (the code the proxy runs): count write calls forwarded upstream
            rs = Session("replay", s.cassette_path, home=tmp / "replay", name="exp2")
            for e, r, _ in reqs:
                if e.kind == "mcp":
                    d = rs.mcp_decide("demo", {"jsonrpc": "2.0", "id": e.seq, **r})
                    if e.is_write:
                        ours_writes += 1
                        ours_forwarded_writes += d["action"] == "forward"
            rs.close()
    rate = lambda a, b: a / b if b else 0.0  # noqa: E731
    data = {"scenarios": scenarios, "bases": list(recs), "perturbations": list(PERTURB),
            "configs": {c: {**a, "hit_rate": rate(a["hit"], a["pos"]), "prompt_edit_hit_rate": rate(a["prompt_hit"], a["prompt_pos"]),
                            "false_hit_rate": rate(a["false_hit"], a["neg"]), "write_leak_rate_naive_policy": rate(a["leak"], a["writes"])}
                        for c, a in agg.items()},
            "per_perturbation_hit_rate": {c: {p: rate(*v) for p, v in d.items()} for c, d in per.items()},
            "ours_session_write_calls": ours_writes, "ours_session_writes_forwarded": ours_forwarded_writes}
    shutil.rmtree(tmp, ignore_errors=True)
    head = "| perturbation | " + " | ".join(CONFIGS) + " |"
    prow = [f"| {p} | " + " | ".join(f"{data['per_perturbation_hit_rate'][c].get(p, 0):.0%}" for c in CONFIGS) + " |" for p in PERTURB]
    c = data["configs"]
    md = "\n".join([
        "# exp2 — cassette matching & side-effect isolation", "",
        f"{scenarios} scenarios = 3 recorded demo runs ({', '.join(recs)}) x 10 request perturbations applied at replay time. "
        "A hit counts only if it returns the recording of the *same* step. P10 changes semantics, so the right answer is a miss.", "",
        "| metric | " + " | ".join(CONFIGS) + " |", "|---|---|---|---|",
        "| hit rate (P1–P9 steps) | " + " | ".join(f"{c[k]['hit_rate']:.1%}" for k in CONFIGS) + " |",
        "| prompt micro-edit hit rate (P6, P9 LLM steps) | " + " | ".join(f"{c[k]['prompt_edit_hit_rate']:.1%}" for k in CONFIGS) + " |",
        "| wrong-step hits | " + " | ".join(str(c[k]['wrong']) for k in CONFIGS) + " |",
        "| false hits on semantic change (P10) | " + " | ".join(f"{c[k]['false_hit']}/{c[k]['neg']} ({c[k]['false_hit_rate']:.0%})" for k in CONFIGS) + " |",
        "| write leak if a miss falls through to the real tool | " + " | ".join(f"{c[k]['leak']}/{c[k]['writes']} ({c[k]['write_leak_rate_naive_policy']:.0%})" for k in CONFIGS) + " |",
        "", f"**agentvcr Session (what the proxy actually runs): {ours_forwarded_writes}/{ours_writes} write calls forwarded = "
        f"{rate(ours_forwarded_writes, ours_writes):.0%} leak** (misses on write tools are answered with a blocked stub).", "",
        "History: the first run of this experiment showed 19/41 (46%) false fuzzy hits on P10 (a replaced user task hidden by "
        "large shared tool schemas); the per-message similarity floor (matcher.MSG_FLOOR) was added in response, the table is the re-run.", "",
        "Per-perturbation hit rate:", "", head, "|---|---|---|---|", *prow])
    save("exp2_matcher", data, md)
    return data


# =============================================================================================== exp3
_FM_KEYS = [("stopping condition", "FM-1.5"), ("termination", "FM-1.5"), ("step repetition", "FM-1.3"),
            ("incorrect verification", "FM-3.3"), ("verification", "FM-3.2"), ("task specification", "FM-1.1"),
            ("task constraint", "FM-1.1"), ("role specification", "FM-1.2"), ("clarification", "FM-2.2"),
            ("derailment", "FM-2.3"), ("conversation reset", "FM-2.1"), ("reasoning and action", "FM-2.6"),
            ("reasoning-action", "FM-2.6"), ("ignoring suggestions", "FM-2.5"), ("ignored other", "FM-2.5"),
            ("withholding", "FM-2.4"), ("waiting for known", "FM-2.4"), ("premature", "FM-3.1"), ("history", "FM-1.4")]


def fm(label: str) -> str | None:
    """Dataset label strings come from several MAST taxonomy versions with inconsistent numbering -> map by name."""
    low = label.lower()
    return next((v for k, v in _FM_KEYS if k in low), None)


def exp3(quick: bool) -> dict:
    from agentvcr.diagnose import diagnose
    from agentvcr.diagnose.l1_rules import root_candidates
    from agentvcr.diagnose.l2_attributor import PROMPT, LABELS, attribute, compress, llm_config, raw_prompt, tokens
    from agentvcr.storage.cassette_io import read_cassette
    man = json.loads((EVAL / "data" / "manifest.json").read_text(encoding="utf-8"))
    cfg = llm_config()
    rows = []
    for item in man:
        trace, entries = read_cassette(EVAL / item["path"].replace("\\", "/"))
        t0 = time.perf_counter()
        rep = diagnose(trace, entries)
        ms = (time.perf_counter() - t0) * 1000
        cands = root_candidates(rep.findings)
        by_seq = {e.seq: e for e in entries}
        task = str(trace.meta.get("question") or trace.name)[:1000]
        raw_tok = tokens(PROMPT.format(labels="\n".join(LABELS), task=task, trace=raw_prompt(entries)))
        cmp_tok = tokens(PROMPT.format(labels="\n".join(LABELS), task=task, trace=compress(entries, rep.findings)))
        r = {"id": item["id"], "source": item["source"], "steps": len(entries), "gt_step": item["gt_step"],
             "gt_agent": item["gt_agent"], "gt_fm": sorted({x for x in map(fm, item["failure_modes"]) if x}),
             "l1_ms": round(ms, 2), "l1_codes": sorted({f.code for f in rep.findings}),
             "l1_fm": sorted({f.mast.split()[0] for f in rep.findings if f.mast.startswith("FM")}),
             "l1_top1": rep.root_cause_step, "l1_top3": cands,
             "l1_agent": by_seq[rep.root_cause_step].endpoint if rep.root_cause_step in by_seq else None,
             "raw_tokens": raw_tok, "compressed_tokens": cmp_tok}
        if cfg and not quick:
            for mode, raw in (("raw_llm", True), ("l2", False)):
                out = attribute(trace, entries, rep.findings, raw=raw)
                r[mode] = {"step": out.get("step"), "agent": out.get("agent"), "fm": sorted({x for x in map(fm, out.get("labels") or []) if x}
                                                                                            | {l.split()[0] for l in out.get("labels") or [] if l.startswith("FM")}),
                           "tokens": out.get("tokens", 0), "error": out.get("error")}
        rows.append(r)

    loc = [r for r in rows if r["gt_step"]]
    labeled = [r for r in rows if r["gt_fm"]]

    def step_metrics(pred_top1, pred_top3=None):
        top1 = sum(pred_top1(r) == r["gt_step"] for r in loc) / len(loc)
        hit3 = sum(r["gt_step"] in (pred_top3(r) if pred_top3 else [pred_top1(r)]) for r in loc) / len(loc)
        return round(top1, 3), round(hit3, 3)

    def macro_f1(pred):
        classes = sorted({c for r in labeled for c in r["gt_fm"]})
        f1s = []
        for c in classes:
            tp = sum(c in pred(r) and c in r["gt_fm"] for r in labeled)
            fp = sum(c in pred(r) and c not in r["gt_fm"] for r in labeled)
            fn = sum(c not in pred(r) and c in r["gt_fm"] for r in labeled)
            f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        return round(sum(f1s) / len(f1s), 3), classes

    rnd_top1 = round(sum(1 / r["steps"] for r in loc) / len(loc), 3)
    rnd_hit3 = round(sum(min(3, r["steps"]) / r["steps"] for r in loc) / len(loc), 3)
    methods = {
        "random step (expected)": (rnd_top1, rnd_hit3),
        "always last step": step_metrics(lambda r: r["steps"]),
        "always first non-human step": step_metrics(lambda r: 2),
        "L1 rules (0 tokens)": step_metrics(lambda r: r["l1_top1"], lambda r: r["l1_top3"]),
    }
    agent_acc = {"L1 rules": round(sum((r["l1_agent"] or "") == r["gt_agent"] for r in loc) / len(loc), 3)}
    f1 = {"L1 rules": macro_f1(lambda r: r["l1_fm"])[0], "majority label (FM-3.2) for all": macro_f1(lambda r: ["FM-3.2"])[0]}
    classes = macro_f1(lambda r: [])[1]
    if cfg and not quick:
        for mode in ("raw_llm", "l2"):
            methods[mode] = step_metrics(lambda r, m=mode: r[m]["step"])
            agent_acc[mode] = round(sum((r[mode]["agent"] or "") == r["gt_agent"] for r in loc) / len(loc), 3)
            f1[mode] = macro_f1(lambda r, m=mode: r[m]["fm"])[0]
    raw_tok = statistics.mean(r["raw_tokens"] for r in rows)
    cmp_tok = statistics.mean(r["compressed_tokens"] for r in rows)
    data = {"n_traces": len(rows), "n_step_labeled": len(loc), "n_mode_labeled": len(labeled), "classes": classes,
            "step_localization": methods, "agent_accuracy": agent_acc, "macro_f1": f1,
            "mean_prompt_tokens": {"raw_json": round(raw_tok), "l1_anchored_compressed": round(cmp_tok)},
            "token_reduction": round(1 - cmp_tok / raw_tok, 3), "l1_ms_p50": statistics.median(r["l1_ms"] for r in rows),
            "llm_runs": bool(cfg and not quick), "rows": rows}
    md = "\n".join([
        "# exp3 — failure diagnosis on public traces", "",
        f"{len(rows)} traces: Who&When ({len(loc)} with ground-truth mistake step + agent) and MAST-Data ({len(labeled)} with failure-mode labels; "
        f"label strings from several taxonomy versions were normalised by name to {len(classes)} FM classes).", "",
        "| method | Top-1 step acc | Hit@3 |", "|---|---|---|",
        *[f"| {k} | {v[0]:.1%} | {v[1]:.1%} |" for k, v in methods.items()], "",
        "| method | responsible-agent acc | MAST Macro-F1 |", "|---|---|---|",
        *[f"| {k} | {agent_acc.get(k, agent_acc.get(k.split(' (')[0], float('nan'))):.1%} | {f1.get(k, f1.get(k.split(' (')[0], float('nan'))):.3f} |"
          for k in ("L1 rules", *(("raw_llm", "l2") if data["llm_runs"] else ()))],
        f"| majority label (FM-3.2) for all | – | {f1['majority label (FM-3.2) for all']:.3f} |", "",
        f"- Diagnosis input size: raw trace JSON ≈ {round(raw_tok):,} tokens/trace vs L1-anchored compressed ≈ {round(cmp_tok):,} "
        f"(**−{data['token_reduction']:.0%}**, chars/4 estimate). L1 runs in {data['l1_ms_p50']:.2f} ms/trace (p50), 0 tokens.",
        "- " + ("Raw-JSON LLM and L2 attributor rows were measured with AGENTVCR_L2_MODEL." if data["llm_runs"] else
                "**Raw-JSON-to-LLM and L1+L2 attribution were NOT run**: no AGENTVCR_L2_* key on this machine. Set it and re-run "
                "`eval/run_benchmarks.py exp3` to fill those rows; no accuracy is claimed for them."),
        "- These public traces are message logs (no tool-call JSON), so only the text heuristics of L1 apply; the 8 structural rules "
        "target live proxy traces (see tests/e2e/test_diagnose.py).",
        "- Caveat: filling spare Hit@3 slots with the first anchor's neighbours was decided after looking at this set's offsets "
        "(not a held-out result); Top-1 is unaffected by it."])
    save("exp3_diagnose", data, md)
    return data


# =============================================================================================== exp4
WRONG = ["Be careful with tool arguments.", "Double-check your work before answering.", "Use the database tool correctly.",
         "Never claim success without verifying."]
RIGHT = "Always pass db_insert rows as a JSON object."


def _passes(output: str, report) -> bool:
    return "open items recorded" in output.lower() and not any(f.severity == "error" for f in report.findings)


def exp4(quick: bool) -> dict:
    from agentvcr.diagnose import diagnose
    from agentvcr.eval.runner import run_trial
    from agentvcr.proxy.llm_proxy import ProxyServer
    from agentvcr.replay.fork_engine import fork
    from agentvcr.schemas import ForkEdits
    from agentvcr.storage.sqlite_store import Store
    from mock_llm_server import create_app as mock_app
    tmp = Path(tempfile.mkdtemp(prefix="vcr_exp4_"))
    store = Store(tmp / "agentvcr.db")
    variants = [(p, st, extra) for extra in ("", " Answer in UPPERCASE.", " Do not send email: no email.")
                for p in ("openai", "anthropic") for st in ("1", "0")][: (3 if quick else 10)]
    k, iters = 3, 5
    tasks = []
    with ProxyServer(mock_app(ttft_ms=100, tps=100)) as mock:
        ups = {"openai": mock.url, "anthropic": mock.url}
        for ti, (prov, stream, extra) in enumerate(variants):
            base = "You are a careful assistant with file, search, database and email tools. Finish the task." + extra
            env_for = lambda sp, state: {**demo_env("x", state), "AGENT_PROVIDER": prov, "AGENT_STREAM": stream,  # noqa: E731
                                         "AGENT_MODEL": "mock-agent-bug", "AGENT_SYSTEM": sp}
            run = lambda sp, tag: run_trial([PY, str(DEMO / "agent.py")], str(DEMO),  # noqa: E731
                                            {kk: v for kk, v in env_for(sp, tmp / "st" / tag).items()
                                             if kk not in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "AGENTVCR_PROXY")},
                                            store, tmp, f"exp4 {ti} {tag}", ups)

            def tok(e):
                # OpenAI streams carry no usage unless stream_options.include_usage (the demo doesn't set it):
                # estimate with the mock's own rule (chars/4), applied identically to both arms
                if e.usage:
                    return sum(e.usage.values())
                return len(json.dumps(e.request.get("messages", []))) // 4 + len(json.dumps(e.response or "")) // 4

            def cost(entries):
                live_llm = [e for e in entries if e.kind == "llm" and not e.replayed]
                calls = [e for e in entries if e.kind == "mcp" and e.endpoint == "tools/call"]
                return {"tokens": sum(tok(e) for e in live_llm), "llm_calls": len(live_llm),
                        "tool_exec": sum(not e.replayed and not e.meta.get("blocked") and not e.meta.get("replayed_from") for e in calls),
                        "writes_exec": sum(e.is_write and not e.replayed and not e.meta.get("blocked") and not e.meta.get("replayed_from") for e in calls)}

            def add(acc, c):
                for kk, v in c.items():
                    acc[kk] = acc.get(kk, 0) + v

            parent, pentries, pout, _ = run(base, f"{ti}-parent")  # the failing run both arms start from (not counted)
            # Control: edit prompt, re-run the whole agent k times, read the result, repeat
            ctrl, t0, ctrl_pass = {}, time.perf_counter(), []
            for it in range(iters):
                sp = base + " " + (WRONG[it] if it < iters - 1 else RIGHT)
                ok = 0
                for j in range(k):
                    tr, en, out, _ = run(sp, f"{ti}-c{it}-{j}")
                    add(ctrl, cost(en))
                    ok += _passes(out, diagnose(tr, en))
                ctrl_pass.append(ok == k)
            ctrl["wall_s"] = round(time.perf_counter() - t0, 2)
            # Treatment: L1 names the root step, fork from it k times per candidate fix; one final full run x k to confirm
            treat, t0, treat_pass = {}, time.perf_counter(), []
            rep = diagnose(parent, pentries)
            step = rep.root_cause_step
            for it in range(iters):
                sp = base + " " + (WRONG[it] if it < iters - 1 else RIGHT)
                ok = 0
                for j in range(k):
                    r = fork(parent.id, step, ForkEdits(system_prompt=sp), store=store, home=tmp)
                    ce = store.entries(r.child_id)
                    add(treat, cost(ce))
                    ok += _passes(r.output, diagnose(store.get_trace(r.child_id), ce))
                treat_pass.append(ok == k)
            confirm = 0
            for j in range(k):
                tr, en, out, _ = run(base + " " + RIGHT, f"{ti}-confirm-{j}")
                add(treat, cost(en))
                confirm += _passes(out, diagnose(tr, en))
            treat["wall_s"] = round(time.perf_counter() - t0, 2)
            tasks.append({"task": f"{prov}/stream={stream}/{extra.strip() or 'default'}", "steps": len(pentries), "root_step": step,
                          "root_codes": sorted({f.code for f in rep.findings}), "control": ctrl, "control_pass_per_iter": ctrl_pass,
                          "treatment": treat, "treatment_pass_per_iter": treat_pass, "confirm_pass^k": confirm == k})
            print(f"exp4 task {ti}: control {ctrl} | treatment {treat}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    tot = lambda arm, key: sum(t[arm].get(key, 0) for t in tasks)  # noqa: E731
    keys = ("tokens", "llm_calls", "tool_exec", "writes_exec", "wall_s")
    data = {"tasks": tasks, "k": k, "iterations": iters, "totals": {arm: {kk: round(tot(arm, kk), 2) for kk in keys} for arm in ("control", "treatment")},
            "mock": {"ttft_ms": 100, "tps": 100}}
    c, t = data["totals"]["control"], data["totals"]["treatment"]
    red = lambda a, b: f"−{1 - b / a:.0%}" if a else "–"  # noqa: E731
    md = "\n".join([
        "# exp4 — debugging loop cost: full re-runs vs diagnose + time-travel fork", "",
        f"{len(tasks)} tasks (demo agent, injected defect `mock-agent-bug`: db_insert gets a string row, retried 3x, then a false success claim; "
        f"{statistics.mean(x['steps'] for x in tasks):.0f} steps each). Each task: {iters} fix iterations (4 wrong prompt fixes, then the right one), "
        f"every iteration validated with pass^{k} (k={k} trials). Treatment adds one final full live run x{k} to confirm.", "",
        "| total over all tasks | full re-run (control) | diagnose + fork (treatment) | change |", "|---|---|---|---|",
        f"| LLM tokens | {c['tokens']:,} | {t['tokens']:,} | {red(c['tokens'], t['tokens'])} |",
        f"| live LLM calls | {c['llm_calls']:,} | {t['llm_calls']:,} | {red(c['llm_calls'], t['llm_calls'])} |",
        f"| real tool executions | {c['tool_exec']:,} | {t['tool_exec']:,} | {red(c['tool_exec'], t['tool_exec'])} |",
        f"| real write side effects (db rows / emails) | {c['writes_exec']:,} | {t['writes_exec']:,} | {red(c['writes_exec'], t['writes_exec'])} |",
        f"| machine time per bug (s) | {c['wall_s'] / len(tasks):.1f} | {t['wall_s'] / len(tasks):.1f} | {red(c['wall_s'], t['wall_s'])} |", "",
        f"- Root step chosen by L1 (0 tokens): {sorted({x['root_step'] for x in tasks})}; findings {sorted({c for x in tasks for c in x['root_codes']})}.",
        f"- pass^{k} reached 100% at iteration {iters} in both arms: control {all(x['control_pass_per_iter'][-1] for x in tasks)}, "
        f"fork {all(x['treatment_pass_per_iter'][-1] for x in tasks)}, confirm run {all(x['confirm_pass^k'] for x in tasks)}.",
        "- Tokens: provider usage when present; OpenAI streams carry none (demo agent doesn't set stream_options.include_usage), so those steps use the mock's own chars/4 rule on request messages + response - same rule in both arms.",
        "- MTTR here is machine time with a mock LLM (TTFT 100 ms, 100 tok/s) and excludes human reading time; "
        "with real models the per-call latency and token prices scale both arms, the ratio is what carries over."])
    save("exp4_mttr", data, md)
    return data


# =============================================================================================== exp5
def _bump_number(kind: str, req: dict) -> tuple[dict, bool]:
    """First standalone integer in the messages / tool arguments + 1. Returns (req, expect_hit): no number, no change."""
    done = []

    def bump(v):
        if done or isinstance(v, bool) or not isinstance(v, (int, str)):
            return v
        new = v + 1 if isinstance(v, int) else re.sub(r"(?<![\w:.-])\d+(?![\w:.-]*\d)", lambda m: str(int(m[0]) + 1), v, count=1)
        if new != v:
            done.append(new)
        return new
    if kind == "llm":
        req["messages"] = _walk(req["messages"], bump)
    elif req.get("method") == "tools/call":
        req["params"]["arguments"] = _walk(req["params"].get("arguments") or {}, bump)
    return req, not done


def _negate_system(kind: str, req: dict) -> tuple[dict, bool]:
    return (_system_edit(req, lambda s: s.replace("email the team", "do not email the team")), False) if kind == "llm" else (req, True)


def exp5(quick: bool) -> dict:
    from agentvcr.replay import matcher
    from agentvcr.schemas import Entry
    thresholds = (0.8,) if quick else (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
    floors = (0.5,) if quick else (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    tmp = Path(tempfile.mkdtemp(prefix="vcr_exp5_"))
    recs = record_bases(tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    # case = (recorded entries, [(group, live entry, seq that must be replayed or None = must miss)])
    cases = []
    for s in recs.values():
        entries = matchable(s)
        for pname, fn in {**PERTURB, "number +1": _bump_number, "negation": _negate_system}.items():
            steps = []
            for e in entries:
                r, expect = fn(e.kind, copy.deepcopy(e.request))
                group = "pos_recorded" if expect else "neg_p10" if pname.startswith("P10") else "neg_recorded"
                steps.append((group, e.model_copy(update={"request": r}), e.seq if expect else None))
            if pname in PERTURB:
                cases.append((entries, steps))
            else:  # unchanged steps are P1 again: keep them for the occurrence cursor, don't count them twice
                cases.append((entries, [(g if want is None else None, e, want) for g, e, want in steps]))
    agent_req = next(e for e in matchable(recs["openai-stream"]) if e.kind == "llm").request
    group_of = {"benign": "pos_pairs", "number": "neg_number", "negation": "neg_negation", "unguarded": "neg_unguarded"}
    for p in json.loads((EVAL / "matcher_pairs.json").read_text(encoding="utf-8")):
        def bare(v):
            return Entry(seq=1, kind="llm", endpoint="/v1/chat/completions", request={"model": "m", "messages": [{"role": "user", "content": v}]})

        def in_agent(v):  # the same text as the task of a real agent request: shared system prompt + tool schemas
            msgs = [{**m, "content": v} if m["role"] == "user" else m for m in agent_req["messages"]]
            return Entry(seq=1, kind="llm", endpoint="/v1/chat/completions", request={**agent_req, "messages": msgs})

        def call(v):
            return Entry(seq=1, kind="mcp", endpoint="tools/call", tool_name="t",
                         request={"method": "tools/call", "params": {"name": "t", "arguments": v}})
        for make in (call,) if p.get("kind") == "mcp" else (bare, in_agent):
            cases.append(([make(p["recorded"])], [(group_of[p["class"]], make(p["live"]), 1 if p["class"] == "benign" else None)]))

    def run(threshold: float) -> dict[str, list[int]]:
        n: dict[str, list[int]] = {}
        for entries, steps in cases:
            m = matcher.Matcher(entries, threshold=threshold)
            for group, e, want in steps:
                res = m.match(e.kind, e.endpoint, e.request)
                if group:
                    c = n.setdefault(group, [0, 0])
                    c[0] += res.hit if want is None else res.hit and res.entry.seq == want
                    c[1] += 1
        return n
    grid, saved = [], (matcher.MSG_FLOOR, matcher.critical)
    try:
        for guard in (False, True):
            matcher.critical = saved[1] if guard else lambda req, llm: []
            for f in floors:
                matcher.MSG_FLOOR = f
                grid += [{"guard": guard, "threshold": t, "msg_floor": f, "hits": run(t)} for t in thresholds]
    finally:
        matcher.MSG_FLOOR, matcher.critical = saved
    size = {k: v[1] for k, v in grid[0]["hits"].items()}
    hard = ("neg_number", "neg_negation", "neg_recorded")

    def rate(g: dict, *groups: str) -> str:
        h, n = (sum(g["hits"][k][i] for k in groups) for i in (0, 1))
        return f"{h}/{n} ({h / n:.0%})"

    def table(guard: bool, *groups: str) -> list[str]:
        cell = {(g["threshold"], g["msg_floor"]): rate(g, *groups) for g in grid if g["guard"] == guard}
        return ["| threshold \\ MSG_FLOOR | " + " | ".join(str(f) for f in floors) + " |", "|---" * (len(floors) + 1) + "|",
                *(f"| {t} | " + " | ".join(cell[t, f] for f in floors) + " |" for t in thresholds), ""]
    off, on = (next(g for g in grid if (g["guard"], g["threshold"], g["msg_floor"]) == (v, 0.8, 0.5)) for v in (False, True))
    label = {"pos_recorded": "recall: exp2 P1–P9 steps", "pos_pairs": "recall: benign rewordings (constructed)",
             "neg_number": "false hits: number changed (constructed)", "neg_negation": "false hits: negation flipped (constructed)",
             "neg_recorded": "false hits: number +1 / negation inserted in recorded requests", "neg_p10": "false hits: exp2 P10 (task replaced)",
             "neg_unguarded": "false hits: antonym / name / number-word / time-unit swaps (**not covered by the guard**)"}
    data = {"thresholds": thresholds, "msg_floors": floors, "group_sizes": size, "grid": grid}
    md = "\n".join([
        "# exp5 — fuzzy matcher: threshold sweep and number/negation guard", "",
        "All three levels run (strict → canonical → fuzzy) through the real `Matcher`; only `threshold`, `MSG_FLOOR` and the guard "
        "(`matcher.critical`) vary. Offline: recordings come from the local mock LLM, constructed pairs from `eval/matcher_pairs.json` "
        "(each LLM pair is tried bare and as the task inside a real agent request with system prompt + tool schemas).", "",
        "## At the defaults (threshold 0.8, MSG_FLOOR 0.5)", "", "| group | guard off | guard on |", "|---|---|---|",
        *(f"| {label[k]} | {rate(off, k)} | {rate(on, k)} |" for k in label), "",
        "## False hits on hard negatives (number + negation, constructed + recorded), guard off", "", *table(False, *hard),
        "## Same, guard on", "", *table(True, *hard),
        "## Recall on benign rewordings, guard on", "", *table(True, "pos_pairs"),
        "## Recall on exp2 P1–P9 steps, guard on", "", *table(True, "pos_recorded"),
        "## False hits on exp2 P10 (task replaced), guard on", "", *table(True, "neg_p10"),
        "## False hits outside the guard (antonyms, names, number words, time units, renamed argument), guard on", "", *table(True, "neg_unguarded"),
        "Limits: the constructed pairs were written together with the guard, so 0 false hits there shows the covered patterns work, "
        "not a rate to expect on real traffic. The last table is the remaining risk: no threshold in the grid separates those from benign rewordings."])
    save("exp5_matcher_sweep", data, md)
    return data


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    quick = "--quick" in sys.argv
    for name in args or ["exp1", "exp2", "exp3", "exp4", "exp5"]:
        t0 = time.perf_counter()
        globals()[name](quick)
        print(f"== {name} done in {time.perf_counter() - t0:.1f}s\n", flush=True)
