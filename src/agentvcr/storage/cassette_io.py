"""Git-friendly `.vcr.jsonl` cassettes.

Line 1 is a header `{"_vcr": 1, "trace": {...}}`; every following line is one Entry.
Keys are sorted (orjson OPT_SORT_KEYS) so re-writing the same data gives byte-identical files and
small, reviewable Git diffs. `*.vcr.jsonl.gz` is read/written transparently.
"""
from __future__ import annotations

import gzip
import threading
from pathlib import Path

import orjson

from agentvcr.schemas import Entry, Trace

VERSION = 1
_OPTS = orjson.OPT_SORT_KEYS | orjson.OPT_NON_STR_KEYS
_append_lock = threading.Lock()


class CassetteError(ValueError):
    pass


def _open(path: Path, mode: str):
    return gzip.open(path, mode) if path.suffix == ".gz" else open(path, mode)


def dumps(obj) -> bytes:
    return orjson.dumps(obj, option=_OPTS)


def write_cassette(path: str | Path, trace: Trace, entries: list[Entry]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _open(path, "wb") as f:
        f.write(dumps({"_vcr": VERSION, "trace": trace.model_dump()}) + b"\n")
        for e in sorted(entries, key=lambda e: e.seq):
            f.write(dumps(e.model_dump()) + b"\n")
    return path


def start_cassette(path: str | Path, trace: Trace) -> Path:
    return write_cassette(path, trace, [])


def append_entry(path: str | Path, entry: Entry) -> None:
    """Append one entry (recording). A single write() per line keeps lines atomic for one process."""
    line = dumps(entry.model_dump()) + b"\n"
    with _append_lock, _open(Path(path), "ab") as f:
        f.write(line)


def read_cassette(path: str | Path) -> tuple[Trace, list[Entry]]:
    path = Path(path)
    if not path.exists():
        raise CassetteError(f"cassette not found: {path}")
    with _open(path, "rb") as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    if not lines:
        raise CassetteError(f"empty cassette: {path}")
    try:
        head = orjson.loads(lines[0])
    except orjson.JSONDecodeError as e:
        raise CassetteError(f"{path}:1 invalid header: {e}") from e
    if head.get("_vcr") != VERSION:
        raise CassetteError(f"{path}: unsupported cassette version {head.get('_vcr')!r}")
    trace = Trace.model_validate(head["trace"])
    entries = []
    for i, ln in enumerate(lines[1:], start=2):
        try:
            entries.append(Entry.model_validate(orjson.loads(ln)))
        except Exception as e:  # corrupt line: fail loudly, a silently truncated cassette replays wrong
            raise CassetteError(f"{path}:{i} invalid entry: {e}") from e
    seqs = [e.seq for e in entries]
    if len(seqs) != len(set(seqs)):
        raise CassetteError(f"{path}: duplicate step seq")
    entries.sort(key=lambda e: e.seq)
    return trace, entries
