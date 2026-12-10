"""v1 vs v2 regression diff: pass@k / pass^k, tokens, latency, and the failure-mode migration matrix (Markdown + HTML)."""
from __future__ import annotations

import html
from collections import Counter


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _delta(a: float, b: float, pct: bool = False) -> str:
    d = b - a
    return ("+" if d > 0 else "") + (f"{d * 100:.0f}pp" if pct else f"{d:,.0f}")


def tables(v1: dict, v2: dict, judge: dict | None = None) -> list[tuple[str, list[str], list[list[str]]]]:
    t1, t2 = {t["name"]: t for t in v1["tasks"]}, {t["name"]: t for t in v2["tasks"]}
    k = v2.get("k", 3)
    rows = []
    for name in [*t1, *(n for n in t2 if n not in t1)]:
        a, b = t1.get(name), t2.get(name)
        if not (a and b):
            rows.append([name, "only in " + ("v1" if a else "v2"), "", "", "", "", ""])
            continue
        verdict = "REGRESSED" if b["pass^k"] < a["pass^k"] else "IMPROVED" if b["pass^k"] > a["pass^k"] else "same"
        rows.append([name, f"{a['c']}/{a['n']} → {b['c']}/{b['n']}", f"{_pct(a['pass@k'])} → {_pct(b['pass@k'])}",
                     f"{_pct(a['pass^k'])} → {_pct(b['pass^k'])}", f"{a['tokens']:,} → {b['tokens']:,} ({_delta(a['tokens'], b['tokens'])})",
                     f"{a['latency_ms']:.0f} → {b['latency_ms']:.0f}", verdict + (f" · judge: {judge[name]['winner']}" if judge and name in judge else "")])
    s1, s2 = v1["summary"], v2["summary"]
    overview = [[v1["label"], v2["label"], f"{_pct(s1['pass@k'])} → {_pct(s2['pass@k'])} ({_delta(s1['pass@k'], s2['pass@k'], True)})",
                 f"{_pct(s1['pass^k'])} → {_pct(s2['pass^k'])} ({_delta(s1['pass^k'], s2['pass^k'], True)})",
                 f"{s1['tokens']:,} → {s2['tokens']:,} ({_delta(s1['tokens'], s2['tokens'])})"]]
    c1 = Counter(c for t in v1["tasks"] for tr in t["trials"] for c in set(tr["findings"]))
    c2 = Counter(c for t in v2["tasks"] for tr in t["trials"] for c in set(tr["findings"]))
    mig = [[code, str(c1[code]), str(c2[code]), "fixed" if c1[code] and not c2[code] else "new" if c2[code] and not c1[code]
            else "fewer" if c2[code] < c1[code] else "more" if c2[code] > c1[code] else "unchanged"]
           for code in sorted(set(c1) | set(c2))]
    fails = [[t["name"], str(i), tr["trace_id"], "; ".join(tr["failures"])[:160]]
             for t in v2["tasks"] for i, tr in enumerate(t["trials"]) if not tr["passed"]]
    return [("Overview", ["v1", "v2", "pass@k", f"pass^{k}", "tokens"], overview),
            ("Per task", ["task", "passed", "pass@k", f"pass^{k}", "tokens", "avg latency ms", "verdict"], rows),
            ("Failure-mode migration (L1 codes, # trials)", ["code", "v1", "v2", "status"], mig),
            ("v2 failing trials", ["task", "trial", "trace (fork from here)", "failed assertions"], fails)]


def markdown(v1: dict, v2: dict, judge: dict | None = None) -> str:
    out = [f"# Regression diff: {v1['label']} → {v2['label']}", ""]
    for title, head, rows in tables(v1, v2, judge):
        out += [f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        out += ["| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in rows] or ["| (none) |" + " |" * (len(head) - 1)]
        out.append("")
    return "\n".join(out)


def to_html(v1: dict, v2: dict, judge: dict | None = None) -> str:
    e = html.escape
    parts = [f"<!doctype html><meta charset=utf-8><title>agentvcr diff</title><style>body{{font:14px system-ui;margin:2em}}"
             f"table{{border-collapse:collapse;margin-bottom:1.5em}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:left}}"
             f"th{{background:#f3f4f6}}.REGRESSED,.new{{color:#b91c1c;font-weight:600}}.IMPROVED,.fixed{{color:#15803d;font-weight:600}}"
             f"</style><h1>Regression diff: {e(v1['label'])} → {e(v2['label'])}</h1>"]
    for title, head, rows in tables(v1, v2, judge):
        parts.append(f"<h2>{e(title)}</h2><table><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>")
        for r in rows:
            parts.append("<tr>" + "".join(f"<td class='{e(c.split(' ')[0])}'>{e(c)}</td>" for c in r) + "</tr>")
        parts.append("</table>")
    return "".join(parts)
