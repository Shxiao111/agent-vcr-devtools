"""SQLite 3 (WAL + FTS5) index: traces, spans (entries), fork DAG edges, diagnoses, full-text search."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

import orjson

from agentvcr.schemas import DiagnosisReport, Entry, Trace

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
  id TEXT PRIMARY KEY, name TEXT, created_at REAL, parent_id TEXT, fork_step INTEGER, fork_mode TEXT,
  status TEXT, cassette_path TEXT, data BLOB);
CREATE TABLE IF NOT EXISTS spans (
  id TEXT PRIMARY KEY, trace_id TEXT NOT NULL, seq INTEGER, kind TEXT, provider TEXT, endpoint TEXT,
  tool_name TEXT, is_write INTEGER, replayed INTEGER, ts REAL, latency_ms REAL, data BLOB);
CREATE INDEX IF NOT EXISTS spans_trace ON spans(trace_id, seq);
CREATE TABLE IF NOT EXISTS fork_edges (
  parent_id TEXT, child_id TEXT PRIMARY KEY, step INTEGER, mode TEXT, edits BLOB, created_at REAL);
CREATE TABLE IF NOT EXISTS diagnoses (trace_id TEXT PRIMARY KEY, data BLOB, created_at REAL);
CREATE VIRTUAL TABLE IF NOT EXISTS spans_fts USING fts5(content, trace_id UNINDEXED, seq UNINDEXED);
"""


def _fts_text(e: Entry) -> str:
    parts = [e.kind, e.endpoint, e.tool_name or "", e.error or ""]
    for v in (e.request, e.response):
        parts.append(orjson.dumps(v).decode()[:20000] if v is not None else "")
    return " ".join(parts)


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.lock = threading.Lock()
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def _exec(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self.lock:
            return self.conn.execute(sql, args).fetchall()

    # ---- traces ----
    def upsert_trace(self, t: Trace) -> None:
        self._exec("INSERT OR REPLACE INTO traces VALUES (?,?,?,?,?,?,?,?,?)",
                   (t.id, t.name, t.created_at, t.parent_id, t.fork_step, t.fork_mode, t.status,
                    t.cassette_path, orjson.dumps(t.model_dump())))

    def get_trace(self, trace_id: str) -> Trace | None:
        rows = self._exec("SELECT data FROM traces WHERE id=?", (trace_id,))
        return Trace.model_validate(orjson.loads(rows[0][0])) if rows else None

    def set_status(self, trace_id: str, status: str) -> None:
        t = self.get_trace(trace_id)
        if t:
            t.status = status
            self.upsert_trace(t)

    def list_traces(self) -> list[dict[str, Any]]:
        rows = self._exec("""
          SELECT t.data, COUNT(s.id), SUM(CASE WHEN s.kind='llm' THEN 1 ELSE 0 END),
                 SUM(CASE WHEN s.kind='mcp' THEN 1 ELSE 0 END), d.data
          FROM traces t LEFT JOIN spans s ON s.trace_id=t.id LEFT JOIN diagnoses d ON d.trace_id=t.id
          GROUP BY t.id ORDER BY t.created_at DESC""")
        out = []
        for data, n, n_llm, n_mcp, diag in rows:
            t = orjson.loads(data)
            findings = orjson.loads(diag)["findings"] if diag else None
            out.append({**t, "steps": n, "llm_steps": n_llm or 0, "mcp_steps": n_mcp or 0,
                        "findings": None if findings is None else len(findings)})
        return out

    def delete_trace(self, trace_id: str) -> None:
        with self.lock:
            for sql in ("DELETE FROM spans WHERE trace_id=?", "DELETE FROM spans_fts WHERE trace_id=?",
                        "DELETE FROM traces WHERE id=?", "DELETE FROM diagnoses WHERE trace_id=?",
                        "DELETE FROM fork_edges WHERE child_id=?"):
                self.conn.execute(sql, (trace_id,))

    # ---- spans ----
    def add_entry(self, e: Entry) -> None:
        with self.lock:
            self.conn.execute("BEGIN")
            self.conn.execute("INSERT OR REPLACE INTO spans VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                              (e.id, e.trace_id, e.seq, e.kind, e.provider, e.endpoint, e.tool_name,
                               int(e.is_write), int(e.replayed), e.ts, e.latency_ms, orjson.dumps(e.model_dump())))
            self.conn.execute("INSERT INTO spans_fts VALUES (?,?,?)", (_fts_text(e), e.trace_id, e.seq))
            self.conn.execute("COMMIT")

    def entries(self, trace_id: str) -> list[Entry]:
        rows = self._exec("SELECT data FROM spans WHERE trace_id=? ORDER BY seq", (trace_id,))
        return [Entry.model_validate(orjson.loads(r[0])) for r in rows]

    def import_trace(self, trace: Trace, entries: list[Entry]) -> None:
        self.delete_trace(trace.id)
        self.upsert_trace(trace)
        for e in entries:
            e.trace_id = trace.id
            self.add_entry(e)

    # ---- fork DAG ----
    def add_fork_edge(self, parent_id: str, child_id: str, step: int, mode: str, edits: dict, ts: float) -> None:
        self._exec("INSERT OR REPLACE INTO fork_edges VALUES (?,?,?,?,?,?)",
                   (parent_id, child_id, step, mode, orjson.dumps(edits), ts))

    def children(self, trace_id: str) -> list[dict[str, Any]]:
        rows = self._exec("SELECT child_id, step, mode, edits, created_at FROM fork_edges WHERE parent_id=? "
                          "ORDER BY created_at", (trace_id,))
        return [{"child_id": c, "step": s, "mode": m, "edits": orjson.loads(ed), "created_at": ts}
                for c, s, m, ed, ts in rows]

    # ---- diagnoses ----
    def save_diagnosis(self, r: DiagnosisReport, ts: float) -> None:
        self._exec("INSERT OR REPLACE INTO diagnoses VALUES (?,?,?)", (r.trace_id, orjson.dumps(r.model_dump()), ts))

    def get_diagnosis(self, trace_id: str) -> DiagnosisReport | None:
        rows = self._exec("SELECT data FROM diagnoses WHERE trace_id=?", (trace_id,))
        return DiagnosisReport.model_validate(orjson.loads(rows[0][0])) if rows else None

    # ---- search ----
    def search(self, q: str, limit: int = 50) -> list[dict[str, Any]]:
        quoted = " ".join('"' + tok.replace('"', '""') + '"' for tok in q.split())  # literal terms, no FTS syntax
        if not quoted:
            return []
        # STX/ETX mark hits: '[' ']' collide with JSON arrays in span text, control chars never occur there
        rows = self._exec("SELECT trace_id, seq, snippet(spans_fts, 0, char(2), char(3), '…', 12) FROM spans_fts "
                          "WHERE spans_fts MATCH ? ORDER BY rank LIMIT ?", (quoted, limit))
        return [{"trace_id": t, "seq": s, "snippet": snip} for t, s, snip in rows]
