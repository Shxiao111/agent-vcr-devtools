"""Regenerate docs/demo.svg: a 30 s looping terminal animation built from REAL agentvcr CLI output.

Flow (mock LLM upstream, temp AGENTVCR_HOME, demo agent + demo MCP server):
  record buggy run -> L1 diagnose flags the root step -> fork from it with a fixed system prompt
  -> verify zero side effects (write tools frozen, state files untouched) -> eval-diff buggy vs fixed.

    uv run python eval/make_demo.py            # writes docs/demo.svg
Nothing is hand-edited: every line after a `$` is captured stdout (long lines are clipped at COLS).
"""
from __future__ import annotations

import html
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo_mcp_agent"
OUT = ROOT / "docs" / "demo.svg"
COLS, CYCLE = 104, 30.0
FIX = "Always pass db_insert rows as a JSON object."


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sh(cmd: list[str], env: dict[str, str], cwd: Path = ROOT) -> str:
    exe = shutil.which(cmd[0], path=env["PATH"]) or cmd[0]
    p = subprocess.run([exe, *cmd[1:]], env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", timeout=300)  # run stats go to stderr; show what a terminal shows
    if p.returncode not in (0, 1):  # diagnose / eval exit 1 when they find failures: that is the demo
        raise SystemExit(f"{cmd} failed ({p.returncode}):\n{p.stdout}")
    return p.stdout.rstrip()


def side_effects(d: Path) -> int:
    """Rows written by demo write tools (same measure as tests/e2e/helpers.side_effects)."""
    return sum(len(f.read_text(encoding="utf-8").splitlines()) for f in d.glob("*.jsonl")) if d.exists() else 0


def capture() -> list[tuple[str, float, list[str]]]:
    """Run the flow; return scenes as (caption, seconds, lines)."""
    tmp = Path(tempfile.mkdtemp(prefix="vcr_demo_"))
    port = free_port()
    env = {**os.environ, "AGENTVCR_HOME": str(tmp / "home"), "PYTHONIOENCODING": "utf-8", "COLUMNS": str(COLS),
           "NO_PROXY": "127.0.0.1,localhost", "OPENAI_API_KEY": "sk-fake", "AGENT_MODEL": "mock-agent-bug",
           "DEMO_STATE_DIR": str(tmp / "state"),
           "MCP_SERVER_CMD": json.dumps([sys.executable, "-m", "agentvcr.proxy.mcp_stdio_proxy", "--name", "demo", "--",
                                         sys.executable, str(DEMO / "mcp_server.py")])}
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    mock = subprocess.Popen([sys.executable, str(ROOT / "eval" / "mock_llm_server.py"), "--port", str(port)], env=env)
    up = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                httpx.get(up, trust_env=False, timeout=0.2)  # any HTTP answer (even 404) = listening
                break
            except httpx.HTTPError:
                time.sleep(0.1)
        rec = sh(["agentvcr", "run", "--record", str(tmp / "bug.vcr.jsonl"), "--openai-upstream", up, "--",
                  sys.executable, str(DEMO / "agent.py")], env)
        tid = re.search(r"trace (t_\w+)", rec).group(1)
        rec = rec.replace(str(tmp / "bug.vcr.jsonl"), "bug.vcr.jsonl")
        diag = sh(["agentvcr", "diagnose", tid], env)
        k = re.search(r"root cause step: (\d+)", diag).group(1)
        (tmp / "fix.txt").write_text(FIX, encoding="utf-8")
        before = side_effects(tmp / "state")
        fork = sh(["agentvcr", "fork", tid, "-k", k, "--system-prompt", "@" + str(tmp / "fix.txt")], env)
        after = side_effects(tmp / "state")
        fr = json.loads(fork)
        suite = str(DEMO / "eval_suite.json")
        common = ["-k", "3", "--openai-upstream", up, "--anthropic-upstream", up]
        sh(["agentvcr", "eval", suite, *common, "--label", "buggy", "--out", str(tmp / "buggy.json")], env)
        sh(["agentvcr", "eval", suite, *common, "--label", "fixed", "--out", str(tmp / "fixed.json"), "--set", f"AGENT_SYSTEM={FIX}"], env)
        ediff = sh(["agentvcr", "eval-diff", str(tmp / "buggy.json"), str(tmp / "fixed.json")], env)
        ediff = [ln for ln in ediff.split("## v2 failing trials")[0].splitlines() if ln.strip()]  # fit one screen
    finally:
        mock.terminate()
        shutil.rmtree(tmp, ignore_errors=True)

    return [
        ("① Record — transparent proxy, agent code unchanged (AGENT_MODEL=mock-agent-bug)", 4.5,
         ["$ agentvcr run --record bug.vcr.jsonl -- python agent.py", *rec.splitlines()]),
        ("② Diagnose — 8 deterministic L1 rules, 0 tokens, root-cause step flagged", 8.0,
         [f"$ agentvcr diagnose {tid}", *diag.splitlines()]),
        (f"③ Time-Travel Fork from step {k} — prefix replayed from the cassette, edit injected, rest live", 7.0,
         [f"$ echo \"{FIX}\" > fix.txt", f"$ agentvcr fork {tid} -k {k} --system-prompt @fix.txt", *fork.splitlines()]),
        ("④ Zero side effects — prefix made 0 live calls, write tools frozen in the fork", 4.0,
         [f"# prefix: {fr['prefix_replayed']} steps answered from the cassette, prefix_live_calls = {fr['prefix_live_calls']}",
          f"# write tools reached after step {k}: blocked_writes = {fr['blocked_writes']} (frozen), "
          f"live_tool_calls = {fr['live_tool_calls']}",
          f"# side-effect rows in $DEMO_STATE_DIR: before fork {before} → after fork {after}  "
          + ("✓ zero side effects" if before == after else "✗ CHANGED"),
          "", "# fork output (fixed prompt, db_insert no longer loops):", f"#   {fr['output'][:90]}…"]),
        ("⑤ Regression diff — eval suite, pass@k / pass^k, buggy vs fixed prompt", 6.5,
         ["$ agentvcr eval suite.json -k 3 --label buggy --out buggy.json",
          "$ agentvcr eval suite.json -k 3 --label fixed --set AGENT_SYSTEM=\"$(cat fix.txt)\" --out fixed.json",
          "$ agentvcr eval-diff buggy.json fixed.json", *ediff]),
    ]


def color(line: str) -> str:
    if line.startswith("$"):
        return "#7dd3fc"
    if line.startswith("#"):
        return "#a3e635" if "✓" in line else "#94a3b8"
    if re.search(r"IMPROVED|\| fixed \|", line):
        return "#86efac"
    if re.search(r"error|REGRESSED|FAIL|✗|frozen", line):
        return "#fca5a5"
    if re.search(r"root cause|fix it|FIXED|IMPROVED|PASS|child_id", line):
        return "#fde68a"
    return "#e2e8f0"


def render(scenes: list[tuple[str, float, list[str]]]) -> str:
    fs, lh, cw, pad, top = 13, 17, 7.82, 16, 58
    rows = max(len(s[2]) for s in scenes)
    w, h = int(COLS * cw + 2 * pad), top + rows * lh + pad
    total = sum(s[1] for s in scenes)
    pct = lambda t: f"{100 * t / total:.3f}%"  # noqa: E731
    css, body, t0 = [], [], 0.0
    for i, (cap, dur, lines) in enumerate(scenes):
        t1 = t0 + dur
        kf = lambda name, a: css.append(  # noqa: E731
            f"@keyframes {name}{{0%,{pct(a)}{{opacity:0}}{pct(a + 0.01)},{pct(t1 - 0.01)}{{opacity:1}}{pct(t1)},100%{{opacity:0}}}}"
            f".{name}{{opacity:0;animation:{name} {total}s linear infinite}}")
        kf(f"c{i}", t0)
        body.append(f'<text class="c{i}" x="{pad}" y="40" fill="#c4b5fd" font-weight="bold">{html.escape(cap)}</text>')
        reveal = min(1.6, dur * 0.35)  # type the output in over the first part of the scene
        for j, ln in enumerate(lines):
            name = f"s{i}l{j}"
            kf(name, t0 + 0.25 + reveal * j / max(1, len(lines)))
            txt = ln if len(ln) <= COLS else ln[:COLS - 1] + "…"
            body.append(f'<text class="{name}" x="{pad}" y="{top + j * lh}" fill="{color(ln)}" xml:space="preserve">{html.escape(txt)}</text>')
        t0 = t1
    dots = "".join(f'<circle cx="{pad + 6 + 18 * i}" cy="14" r="5.5" fill="{c}"/>' for i, c in enumerate(("#f87171", "#fbbf24", "#4ade80")))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Consolas,Menlo,\'DejaVu Sans Mono\',monospace" font-size="{fs}">'
            f'<title>agentvcr 30-second demo: record, diagnose, fork, zero side effects, regression diff</title>'
            f'<style>{"".join(css)}</style>'
            f'<rect width="{w}" height="{h}" rx="8" fill="#0f172a"/>{dots}'
            f'<text x="{w // 2}" y="18" fill="#64748b" text-anchor="middle">agentvcr — real CLI output, regenerated by eval/make_demo.py</text>'
            f'{"".join(body)}</svg>\n')


if __name__ == "__main__":
    scenes = capture()
    assert abs(sum(s[1] for s in scenes) - CYCLE) < 0.01, "scene durations must add up to the 30 s cycle"
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(render(scenes), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB, {len(scenes)} scenes, {CYCLE:.0f} s loop)")
    for cap, _, lines in scenes:
        print("\n" + cap, *lines, sep="\n  ")
