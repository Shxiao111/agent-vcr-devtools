"""agentvcr CLI."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from agentvcr.storage import cassette_io
from agentvcr.storage.sqlite_store import Store

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Agent VCR DevTools: record, replay, fork, diagnose.")
con = Console(stderr=True)
PASSTHRU = {"allow_extra_args": True, "ignore_unknown_options": True}


def home() -> Path:
    return Path(os.environ.get("AGENTVCR_HOME", ".agentvcr"))


def store() -> Store:
    return Store(home() / "agentvcr.db")


def _upstreams(openai: str | None, anthropic: str | None) -> dict[str, str]:
    return {k: v for k, v in (("openai", openai or os.environ.get("AGENTVCR_OPENAI_UPSTREAM")),
                              ("anthropic", anthropic or os.environ.get("AGENTVCR_ANTHROPIC_UPSTREAM"))) if v}


def _mcp_upstreams(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items or []:
        name, _, url = it.partition("=")
        if not url:
            raise typer.BadParameter(f"--mcp-upstream expects name=url, got {it!r}")
        out[name] = url
    return out


def _session(record: str | None, replay: str | None, name: str, ups: dict, write_tools: list[str], **kw):
    from agentvcr.proxy.session import Session
    if record and replay:
        raise typer.BadParameter("use either --record or --replay")
    mode = "replay" if replay else "record"
    return Session(mode, replay or record, store=store(), home=home(), name=name, upstreams=ups,
                   write_tools=write_tools, **kw)


def _summary(s) -> None:
    t = s.trace
    con.print(f"[bold]trace[/] {t.id}  mode={s.mode}  steps={len(s.entries)}  cassette={s.cassette_path}")
    con.print("stats: " + "  ".join(f"{k}={v}" for k, v in s.stats.items() if v))


@app.command()
def proxy(record: str = typer.Option(None, "--record", help="Record to this .vcr.jsonl cassette"),
          replay: str = typer.Option(None, "--replay", help="Replay offline from this cassette"),
          port: int = 8787, host: str = "127.0.0.1", name: str = "",
          openai_upstream: str = typer.Option(None, help="default https://api.openai.com"),
          anthropic_upstream: str = typer.Option(None, help="default https://api.anthropic.com"),
          mcp_upstream: list[str] = typer.Option([], help="name=url of an MCP Streamable HTTP server (repeatable)"),
          write_tool: list[str] = typer.Option([], help="Extra tool names to treat as side-effecting writes")):
    """Run the transparent LLM + MCP proxy in the foreground."""
    import uvicorn
    from agentvcr.proxy.llm_proxy import create_app
    ups = _upstreams(openai_upstream, anthropic_upstream)
    s = _session(record, replay, name, ups, write_tool)
    base = f"http://{host}:{port}"
    con.print(f"[green]agentvcr {s.mode}[/] on {base}\n  OPENAI_BASE_URL={base}/v1\n  ANTHROPIC_BASE_URL={base}\n"
              f"  AGENTVCR_PROXY={base}   (MCP stdio: agentvcr mcp-stdio -- <server cmd>)")
    try:
        uvicorn.run(create_app(s, ups, _mcp_upstreams(mcp_upstream)), host=host, port=port, log_level="warning")
    finally:
        s.close()
        _summary(s)


@app.command("mcp-stdio", context_settings=PASSTHRU)
def mcp_stdio(ctx: typer.Context, proxy: str = typer.Option(None, help="proxy URL (default $AGENTVCR_PROXY)"),
              name: str = typer.Option(None, help="server name in the trace")):
    """Wrap an MCP stdio server: agentvcr mcp-stdio -- python server.py"""
    from agentvcr.proxy import mcp_stdio_proxy
    cmd = [a for a in ctx.args if a != "--"]
    if not cmd:
        raise typer.BadParameter("missing server command after --")
    raise typer.Exit(mcp_stdio_proxy.run(cmd, proxy or os.environ.get("AGENTVCR_PROXY", "http://127.0.0.1:8787"),
                                         name or Path(cmd[-1]).stem))


def agent_env(url: str) -> dict[str, str]:
    return {**os.environ, "OPENAI_BASE_URL": f"{url}/v1", "ANTHROPIC_BASE_URL": url, "AGENTVCR_PROXY": url,
            "NO_PROXY": ",".join(filter(None, [os.environ.get("NO_PROXY"), "127.0.0.1,localhost"]))}


@app.command(context_settings=PASSTHRU)
def run(ctx: typer.Context, record: str = typer.Option(None, "--record"), replay: str = typer.Option(None, "--replay"),
        name: str = "", openai_upstream: str = typer.Option(None), anthropic_upstream: str = typer.Option(None),
        write_tool: list[str] = typer.Option([])):
    """Start an in-process proxy, run the agent command through it, then stop: agentvcr run --record x.vcr.jsonl -- python agent.py"""
    from agentvcr.proxy.llm_proxy import ProxyServer, create_app
    cmd = [a for a in ctx.args if a != "--"]
    ups = _upstreams(openai_upstream, anthropic_upstream)
    s = _session(record, replay, name or " ".join(cmd)[:80], ups, write_tool)
    s.trace.meta["agent"] = {"cmd": cmd, "cwd": os.getcwd()}  # for Hybrid fork re-runs (env is not stored: secrets)
    with ProxyServer(create_app(s, ups)) as srv:
        env = agent_env(srv.url)
        exe = shutil.which(cmd[0], path=env.get("PATH"))  # Windows CreateProcess would skip PATH (e.g. the venv's python)
        rc = subprocess.call([exe or cmd[0], *cmd[1:]], env=env)
    s.close("completed" if rc == 0 else "failed")
    _summary(s)
    raise typer.Exit(rc)


@app.command()
def ui(port: int = 8800, host: str = "127.0.0.1", open_browser: bool = typer.Option(True, "--open/--no-open")):
    """Serve the DevTools UI + API (single process, no Node needed)."""
    import threading
    import uvicorn
    import webbrowser
    from agentvcr.server.api import create_app
    url = f"http://{host}:{port}"
    con.print(f"[green]agentvcr DevTools[/] {url}  (home: {home()})")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    uvicorn.run(create_app(home()), host=host, port=port, log_level="warning")


@app.command(context_settings=PASSTHRU)
def fork(ctx: typer.Context, trace: str = typer.Argument(..., help="trace id or .vcr.jsonl path"),
         step: int = typer.Option(..., "--step", "-k"), mode: str = typer.Option("standalone", help="standalone|hybrid"),
         system_prompt: str = typer.Option(None, help="new system prompt (or @file)"),
         tool_output: str = typer.Option(None, help="override the tool output at step k (or @file)"),
         model: str = typer.Option(None), allow_writes: bool = False):
    """Time-Travel Fork from step k. Hybrid re-runs the agent: agentvcr fork t_x -k 8 --mode hybrid [-- cmd]"""
    import json
    from agentvcr.replay.fork_engine import fork as do_fork
    from agentvcr.schemas import ForkEdits
    rd = lambda v: Path(v[1:]).read_text(encoding="utf-8") if v and v.startswith("@") else v  # noqa: E731
    edits = ForkEdits(system_prompt=rd(system_prompt), tool_output=rd(tool_output), model=model)
    cmd = [a for a in ctx.args if a != "--"]
    kw = {"agent_cmd": cmd} if mode == "hybrid" and cmd else {}
    r = do_fork(trace, step, edits, mode=mode, store=store(), home=home(), allow_writes=allow_writes, **kw)
    typer.echo(json.dumps(r.model_dump(), indent=2, ensure_ascii=False))


@app.command("ls")
def ls():
    """List recorded traces."""
    t = Table("id", "name", "status", "steps", "llm", "mcp", "parent", "fork@")
    for r in store().list_traces():
        t.add_row(r["id"], (r["name"] or "")[:40], r["status"], str(r["steps"]), str(r["llm_steps"]),
                  str(r["mcp_steps"]), r.get("parent_id") or "", str(r.get("fork_step") or ""))
    Console().print(t)


@app.command("import")
def import_(paths: list[Path]):
    """Import .vcr.jsonl cassettes into the local store."""
    st = store()
    for p in paths:
        trace, entries = cassette_io.read_cassette(p)
        trace.cassette_path = str(p)
        st.import_trace(trace, entries)
        con.print(f"imported {trace.id} ({len(entries)} steps) from {p}")


def _load(ref: str):
    from agentvcr.replay.fork_engine import load
    return load(store(), ref)


@app.command("diagnose")
def diagnose_(trace: str = typer.Argument(..., help="trace id or .vcr.jsonl path"),
              l2: bool = typer.Option(False, "--l2", help="also run the L2 compressed attributor (AGENTVCR_L2_* env)"),
              as_json: bool = typer.Option(False, "--json")):
    """L1 rules (0 tokens) + optional L2 root-cause attribution."""
    import json
    import time
    from agentvcr.diagnose import diagnose
    t, entries = _load(trace)
    r = diagnose(t, entries, use_l2=l2)
    if store().get_trace(t.id):
        store().save_diagnosis(r, time.time())
    if as_json:
        typer.echo(json.dumps(r.model_dump(), indent=2, ensure_ascii=False))
        return
    tab = Table("step", "root", "sev", "code", "MAST", "message")
    for f in r.findings:
        tab.add_row(str(f.step), str(f.root_step), f.severity, f.code, f.mast, f.message[:90])
    Console().print(tab)
    con.print(f"root cause step: [bold red]{r.root_cause_step}[/]  ({r.elapsed_ms:.1f} ms, {r.tokens_used} tokens)"
              + (f"\nL2: {r.l2}" if r.l2 else "")
              + (f"\nfix it: agentvcr fork {t.id} -k {r.root_cause_step} --system-prompt @fixed.txt" if r.root_cause_step else ""))


@app.command("eval")
def eval_(suite: Path, k: int = typer.Option(None, "-k", help="trials per task (default: suite k or 3)"),
          label: str = "", out: Path = typer.Option(None, help="results JSON (default <home>/eval/<label>.json)"),
          set_: list[str] = typer.Option([], "--set", help="ENV=value override for every task (repeatable)"),
          openai_upstream: str = typer.Option(None), anthropic_upstream: str = typer.Option(None)):
    """Run a regression suite k times per task and report pass@k / pass^k."""
    import json
    from agentvcr.eval.runner import run_suite
    ov = dict(x.split("=", 1) for x in set_)
    r = run_suite(suite, k=k, label=label, store=store(), home=home(), overrides=ov,
                  upstreams=_upstreams(openai_upstream, anthropic_upstream) or None)
    out = out or home() / "eval" / f"{r['label']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    tab = Table("task", "passed", "pass@k", f"pass^{r['k']}", "tokens", "findings")
    for t in r["tasks"]:
        codes = sorted({c for tr in t["trials"] for c in tr["findings"]})
        tab.add_row(t["name"], f"{t['c']}/{t['n']}", f"{t['pass@k']:.0%}", f"{t['pass^k']:.0%}", str(t["tokens"]), ", ".join(codes))
    Console().print(tab)
    con.print(f"results: {out}")
    raise typer.Exit(0 if r["summary"]["pass^k"] == 1 else 1)


@app.command("eval-diff")
def eval_diff(v1: Path, v2: Path, md: Path = typer.Option(None), html: Path = typer.Option(None),
              judge: bool = typer.Option(False, help="A/B position-swapped LLM judge on final outputs (AGENTVCR_L2_*)")):
    """Regression report v1 vs v2 (Markdown to stdout, optional --md/--html files)."""
    import json
    from agentvcr.eval import diff_report
    from agentvcr.eval.runner import pairwise_judge
    a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (v1, v2))
    j = None
    if judge:
        bt = {t["name"]: t for t in b["tasks"]}
        j = {t["name"]: pairwise_judge(t["name"], t["trials"][0]["output"], bt[t["name"]]["trials"][0]["output"])
             for t in a["tasks"] if t["name"] in bt}
    text = diff_report.markdown(a, b, j)
    if md:
        md.write_text(text, encoding="utf-8")
    if html:
        html.write_text(diff_report.to_html(a, b, j), encoding="utf-8")
    typer.echo(text)


@app.command("export-otel")
def export_otel(trace: str, out: Path = typer.Option(None, help="write OTLP/JSON here"),
                endpoint: str = typer.Option(None, help="OTLP/HTTP collector, e.g. http://localhost:4318"),
                header: list[str] = typer.Option([], help="k=v header for the collector (repeatable)")):
    """Export a trace as OpenTelemetry GenAI spans (OTLP/JSON)."""
    import json
    from agentvcr.export.otlp_exporter import send, to_otlp
    t, entries = _load(trace)
    payload = to_otlp(t, entries)
    if out:
        out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        con.print(f"wrote {out}")
    if endpoint:
        send(payload, endpoint, dict(h.split("=", 1) for h in header))
        con.print(f"sent {len(entries) + 1} spans to {endpoint}")
    if not out and not endpoint:
        typer.echo(json.dumps(payload))


def main() -> int:
    """Entry point: user-facing failures (bad trace id / -k / suite / collector) print one line, exit 2, no traceback."""
    import json
    import httpx
    try:
        app()
    except (cassette_io.CassetteError, ValueError, KeyError, OSError, json.JSONDecodeError, httpx.HTTPError) as e:
        print(f"error: {e}", file=sys.stderr)  # plain print: rich would wrap paths mid-word
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
