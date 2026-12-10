"""Download public, human-annotated agent failure traces and freeze a seed=42 stratified slice
as standard agentvcr traces (`eval/data/traces/*.vcr.jsonl` + `eval/data/manifest.json`).

Sources
  MAST-Data   mcemri/MAST-Data  (MAD_human_labelled_dataset.json, failure-mode labels, 3 annotators)
  Who&When    Kevin355/Who_and_When (Hand-Crafted + Algorithm-Generated, mistake_agent / mistake_step)
  TRAIL       PatronusAI/TRAIL (gated on HF: only fetched when HF_TOKEN is set)

Each source message becomes an Entry(kind="message"); labels go to trace.meta["labels"]:
  {"source", "failure_modes": [...], "gt_step": 1-based step or None, "gt_agent"}
Usage: python eval/prepare_datasets.py [--n 100] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentvcr.schemas import Entry, Trace  # noqa: E402
from agentvcr.storage.cassette_io import write_cassette  # noqa: E402

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "traces"
HF = "https://huggingface.co"


def _client() -> httpx.Client:
    headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
    return httpx.Client(follow_redirects=True, timeout=120, headers=headers)


def fetch(c: httpx.Client, repo: str, file: str) -> Path:
    dest = RAW / repo.replace("/", "__") / file
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = c.get(f"{HF}/datasets/{repo}/resolve/main/{file.replace('&', '%26')}")
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def list_files(c: httpx.Client, repo: str) -> list[str]:
    r = c.get(f"{HF}/api/datasets/{repo}")
    r.raise_for_status()
    return [s["rfilename"] for s in r.json().get("siblings", [])]


def _msg_entries(trace_id: str, msgs: list[tuple[str, str]], provider: str) -> list[Entry]:
    return [Entry(trace_id=trace_id, seq=i + 1, kind="message", provider=provider, endpoint=role,
                  request={"role": role}, response={"content": content}, replayed=True)
            for i, (role, content) in enumerate(msgs)]


def _chunk_text(text: str, size: int = 1500) -> list[tuple[str, str]]:
    """MAST traces are raw text logs; split into steps at speaker-looking lines, then cap block size."""
    header = re.compile(r"^(\*{5,}.*|={5,}.*|\[?[A-Z][\w .\-]{1,40}\]?( \(.*?\))?:\s*$|Response from .*|.*\(to [\w\- ]+\):\s*$)")
    blocks, cur, role = [], [], "log"
    for line in text.splitlines():
        if header.match(line.strip()) and cur:
            blocks.append((role, "\n".join(cur)))
            cur, role = [], line.strip()[:60]
        cur.append(line)
        if sum(len(x) for x in cur) > size:
            blocks.append((role, "\n".join(cur)))
            cur = []
    if cur:
        blocks.append((role, "\n".join(cur)))
    return [(r, t) for r, t in blocks if t.strip()]


def load_mast(c: httpx.Client) -> list[tuple[Trace, list[Entry]]]:
    data = json.loads(fetch(c, "mcemri/MAST-Data", "MAD_human_labelled_dataset.json").read_text(encoding="utf-8"))
    out = []
    for i, x in enumerate(data):
        ann = x["annotations"]
        modes = [a["failure mode"].split("\n")[0].strip() for a in ann
                 if sum(bool(a.get(f"annotator_{k}")) for k in (1, 2, 3)) >= 2]
        t = Trace(id=f"mast_{i:03d}", name=f"MAST {x['mas_name']} #{x['trace_id']}", status="imported",
                  meta={"labels": {"source": "MAST", "failure_modes": modes, "gt_step": None, "gt_agent": None},
                        "mas": x["mas_name"], "benchmark": x.get("benchmark_name")})
        out.append((t, _msg_entries(t.id, _chunk_text(x["trace"]), "mast")))
    return out


def load_whowhen(c: httpx.Client, files: list[str]) -> list[tuple[Trace, list[Entry]]]:
    out = []
    for f in files:
        x = json.loads(fetch(c, "Kevin355/Who_and_When", f).read_text(encoding="utf-8"))
        sub = "hand" if "Hand" in f else "algo"
        tid = f"ww_{sub}_{Path(f).stem}"
        msgs = [(m.get("name") or m.get("role") or "agent", m.get("content") or "") for m in x["history"]]
        try:
            gt_step = int(x["mistake_step"]) + 1  # dataset is 0-based over history
        except (TypeError, ValueError):
            gt_step = None
        t = Trace(id=tid, name=f"Who&When {sub} {Path(f).stem}", status="imported",
                  meta={"labels": {"source": f"WhoWhen-{sub}", "failure_modes": [], "gt_step": gt_step,
                                   "gt_agent": x.get("mistake_agent"), "reason": x.get("mistake_reason")},
                        "question": x.get("question", "")[:300]})
        out.append((t, _msg_entries(tid, msgs, "whowhen")))
    return out


def load_trail(c: httpx.Client, files: list[str]) -> list[tuple[Trace, list[Entry]]]:
    out = []
    for f in files:
        x = json.loads(fetch(c, "PatronusAI/TRAIL", f).read_text(encoding="utf-8"))
        spans = x.get("trace", x).get("spans", []) if isinstance(x, dict) else []
        msgs = [(s.get("span_name", "span"), json.dumps(s.get("span_attributes", {}))[:4000]) for s in spans]
        errs = x.get("labels", {}).get("errors", []) if isinstance(x.get("labels"), dict) else []
        tid = f"trail_{Path(f).stem[:12]}"
        t = Trace(id=tid, name=f"TRAIL {Path(f).parent.name} {Path(f).stem[:8]}", status="imported",
                  meta={"labels": {"source": "TRAIL", "failure_modes": [e.get("category") for e in errs],
                                   "gt_step": None, "gt_agent": None}})
        out.append((t, _msg_entries(tid, msgs or [("raw", json.dumps(x)[:4000])], "trail")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    c = _client()

    ww = list_files(c, "Kevin355/Who_and_When")
    hand = sorted(f for f in ww if f.startswith("Who&When/Hand-Crafted/") and f.endswith(".json"))
    algo = sorted(f for f in ww if f.startswith("Who&When/Algorithm-Generated/") and f.endswith(".json"))
    trail: list[str] = []
    if os.environ.get("HF_TOKEN"):
        try:
            trail = sorted(f for f in list_files(c, "PatronusAI/TRAIL") if f.endswith(".json"))
        except httpx.HTTPError as e:
            print(f"TRAIL skipped: {e}")
    else:
        print("TRAIL skipped: gated dataset, set HF_TOKEN to include it")

    mast = load_mast(c)  # all human-labelled MAST traces (small set)
    budget = a.n - len(mast)
    strata = [s for s in (hand, algo, trail) if s]
    per = budget // len(strata)
    picks = {id(s): rng.sample(s, min(per, len(s))) for s in strata}
    traces = mast + load_whowhen(c, picks[id(hand)] + picks[id(algo)])
    if trail:
        traces += load_trail(c, picks[id(trail)])

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for t, entries in traces:
        p = write_cassette(OUT / f"{t.id}.vcr.jsonl", t, entries)
        manifest.append({"id": t.id, "path": str(p.relative_to(ROOT)), "steps": len(entries), **t.meta["labels"]})
    (ROOT / "data" / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    by = {}
    for m in manifest:
        by[m["source"]] = by.get(m["source"], 0) + 1
    print(f"frozen {len(manifest)} traces -> {OUT}  {by}")


if __name__ == "__main__":
    main()
