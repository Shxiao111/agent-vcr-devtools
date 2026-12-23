"""Three-level, occurrence-aware cassette matcher.

  L1 strict     xxh3 hash of the request exactly as sent (key order included)
  L2 canonical  volatile fields stripped (user/metadata/timestamps/request ids/tool-call ids), UUIDs and
                ISO timestamps inside strings masked, keys sorted recursively
  L3 fuzzy      same endpoint (+ same tool name for MCP), token-Jaccard similarity >= threshold, and the same
                numbers and negations: `42` -> `43` or `do` -> `do not` is a miss however similar the rest is

Every recorded entry can be consumed once, in recording order (the occurrence cursor): two identical
`read_file(notes.md)` calls get the 1st and then the 2nd recording, never the 1st twice.
A miss returns the closest candidate and a precise field-level diff.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import orjson
import xxhash

from agentvcr.schemas import Entry

LEVELS = ("strict", "canonical", "fuzzy")
MSG_FLOOR = 0.5  # fuzzy LLM match: min per-message token similarity
LLM_VOLATILE_TOP = {"user", "metadata", "stream_options", "store", "service_tier", "request_id", "timestamp",
                    "prompt_cache_key", "safety_identifier"}
ID_KEYS = {"tool_call_id", "tool_use_id", "call_id"}
ANY_VOLATILE = {"timestamp", "request_id", "requestId", "nonce", "_meta", "progressToken"}
_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_TS = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?")
_CALLID = re.compile(r"\b(?:call|toolu|chatcmpl|msg|fc|resp)_[A-Za-z0-9]{6,}\b")
_TOKEN = re.compile(r"\w+")
_NOT = re.compile(r"(?<=[a-z])n['’]t\b|(?<=\bcan)not\b|(?<=\b(?:do|ca|wo))nt\b", re.A)  # don't / cannot / dont -> "... not"
# shortcut: literal digits and a fixed EN/ZH negation list only; antonyms, names, number words and most units still pass, add an
# embedding or LLM check if those matter
_CRITICAL = re.compile(
    r"(?:(?<!\w)[-−])?[$€£¥]?(?<!\w)[a-z_]*\d\w*(?:[.,:]\d\w*)*%?"  # 42  -5  $1,200.50  10:30  v2  50%
    r"(?:\s*(?:[百千万萬亿億]|(?:thousand|million|billion|[kmgt]i?b|usd|eur|gbp|jpy|cny|rmb|am|pm)\b))?"  # 100万  5 GB  9 am
    r"|\b(?:true|false)\b"
    r"|\b(?:not?|never|none|nor|neither|nothing|nobody|without)\b(?:\s+\w+)?"  # with the word it negates
    r"|(?:[不未无無没沒勿莫禁]|非(?!常)|(?<![特分类類级級个個区區识識性差鉴辨])别(?![人名的]))[\u4e00-\u9fff]{0,2}", re.A)


def _mask(s: str) -> str:
    return _CALLID.sub("<id>", _TS.sub("<ts>", _UUID.sub("<uuid>", s)))


def canonicalize(obj: Any, llm: bool = True, _top: bool = True) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ANY_VOLATILE or k in ID_KEYS or (llm and _top and k in LLM_VOLATILE_TOP):
                continue
            # `id` of a tool call / tool_use block is random per run; tool arguments keep their own `id` keys
            if llm and k == "id" and (obj.get("type") in ("function", "tool_use", "function_call") or "function" in obj):
                continue
            out[k] = canonicalize(v, llm, False)
        return dict(sorted(out.items()))
    if isinstance(obj, list):
        return [canonicalize(v, llm, False) for v in obj]
    if isinstance(obj, str):
        return _mask(obj)
    return obj


def strict_key(req: Any) -> int:
    return xxhash.xxh3_64_intdigest(orjson.dumps(req))


def canonical_key(req: Any, llm: bool = True) -> int:
    return xxhash.xxh3_64_intdigest(orjson.dumps(canonicalize(req, llm), option=orjson.OPT_SORT_KEYS))


def _leaves(obj: Any, out: list[str]) -> list[str]:
    if isinstance(obj, dict):
        for v in obj.values():
            _leaves(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _leaves(v, out)
    elif obj is not None:
        out.append(str(obj))
    return out


def _tokens(req: Any, llm: bool) -> set[str]:
    """Value tokens only: shared JSON key names would make e.g. read_file(a.md) look 80% like read_file(b.md).
    MCP tool calls compare arguments only (the tool name is already a hard gate)."""
    if not llm and isinstance(req, dict) and req.get("method") == "tools/call":
        req = (req.get("params") or {}).get("arguments") or {}
    return set(_TOKEN.findall(" ".join(_leaves(canonicalize(req, llm), [])).lower()))


def shape(req: Any) -> tuple:
    """Structural guard for fuzzy LLM matching: consecutive agent turns share most tokens, so similarity alone
    could replay step 5 for step 3. Same message count and role sequence are required."""
    msgs = req.get("messages") if isinstance(req, dict) else None
    if isinstance(msgs, list):
        return (len(msgs), tuple(m.get("role") for m in msgs if isinstance(m, dict)))
    inp = req.get("input") if isinstance(req, dict) else None
    return (len(inp),) if isinstance(inp, list) else ()


def _msg_parts(req: Any) -> list:
    """System + each message/input item, aligned by position (shape() guarantees same length)."""
    if not isinstance(req, dict):
        return []
    return [p for p in (req.get("system"), req.get("instructions"), *(req.get("messages") or req.get("input") or [])) if p]


def _msg_tokens(req: Any) -> list[set[str]]:
    return [_tokens(p, True) for p in _msg_parts(req)]


def _critical_in(obj: Any) -> list[str]:
    if isinstance(obj, dict):
        return [c for kv in obj.items() for x in kv for c in _critical_in(x)]
    if isinstance(obj, list):
        return [c for x in obj for c in _critical_in(x)]
    s = "" if obj is None else str(obj)
    if s[:1] in ("{", "["):  # JSON in a string (tool arguments / results): key order must not matter
        try:
            return _critical_in(canonicalize(json.loads(s, parse_float=str), False))
        except (ValueError, RecursionError):
            pass
    text = _NOT.sub(" not", unicodedata.normalize("NFKC", s).lower())
    return ["".join(m.split()) for m in _CRITICAL.findall(text)]


def critical(req: Any, llm: bool) -> list[str]:
    """Number and negation literals, in order. One changed digit or `not` barely moves a bag-of-words score but changes
    the meaning, so fuzzy matching requires these to be equal. Covers messages (LLM) or arguments (MCP), not tool schemas
    or sampling parameters."""
    if llm:
        return _critical_in(canonicalize(_msg_parts(req) or req))
    if isinstance(req, dict) and req.get("method") == "initialize":
        return []  # handshake: client/protocol version numbers carry no task meaning
    if isinstance(req, dict) and req.get("method") == "tools/call":
        req = (req.get("params") or {}).get("arguments") or {}
    return _critical_in(canonicalize(req, False))


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def json_diff(a: Any, b: Any, path: str = "$", out: list | None = None, limit: int = 20) -> list[dict]:
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append({"path": f"{path}.{k}", "recorded": a.get(k, "<missing>"), "live": b.get(k, "<missing>")})
            else:
                json_diff(a[k], b[k], f"{path}.{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": f"{path}.length", "recorded": len(a), "live": len(b)})
        for i, (x, y) in enumerate(zip(a, b)):
            json_diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        i = max(0, len(os.path.commonprefix([a, b])) - 80) if isinstance(a, str) and isinstance(b, str) else 0
        # long strings: show the 200 characters around the first difference
        short = lambda v: "…" * (i > 0) + v[i:i + 200] + "…" * (len(v) > i + 200) if isinstance(v, str) and len(v) > 200 else v  # noqa: E731
        out.append({"path": path, "recorded": short(a), "live": short(b)})
    return out


@dataclass
class MatchResult:
    entry: Entry | None
    level: str | None = None
    score: float = 0.0
    diff: list[dict] = field(default_factory=list)
    closest_seq: int | None = None

    @property
    def hit(self) -> bool:
        return self.entry is not None


def match_request(e: Entry) -> Any:
    """What we match on: LLM body, or {method, params} for MCP."""
    return e.request


class Matcher:
    def __init__(self, entries: list[Entry], levels: tuple[str, ...] = LEVELS, threshold: float = 0.8,
                 allow_repeat: bool = False):
        self.levels = levels
        self.threshold = threshold
        self.allow_repeat = allow_repeat
        self.entries = [e for e in sorted(entries, key=lambda e: e.seq) if e.kind in ("llm", "mcp")]
        self.consumed: set[str] = set()
        self._strict: dict[tuple, list[Entry]] = {}
        self._canon: dict[tuple, list[Entry]] = {}
        self._tok: dict[str, set[str]] = {}
        self._mtok: dict[str, list[set[str]]] = {}
        self._crit: dict[str, list[str]] = {}
        for e in self.entries:
            llm = e.kind == "llm"
            self._strict.setdefault((e.kind, e.endpoint, strict_key(e.request)), []).append(e)
            self._canon.setdefault((e.kind, e.endpoint, canonical_key(e.request, llm)), []).append(e)

    def consume(self, e: Entry) -> None:
        self.consumed.add(e.id)

    def _first_free(self, bucket: list[Entry]) -> Entry | None:
        for e in bucket:  # recording order == occurrence cursor
            if e.id not in self.consumed:
                return e
        return bucket[-1] if bucket and self.allow_repeat else None

    def _toks(self, e: Entry) -> set[str]:
        if e.id not in self._tok:
            self._tok[e.id] = _tokens(e.request, e.kind == "llm")
        return self._tok[e.id]

    def _msgs_close(self, live: list[set[str]], e: Entry) -> bool:
        """Every message must stay similar: big shared tool schemas would otherwise hide a fully replaced user task."""
        if e.id not in self._mtok:
            self._mtok[e.id] = _msg_tokens(e.request)
        rec = self._mtok[e.id]
        return len(rec) == len(live) and all(jaccard(a, b) >= MSG_FLOOR for a, b in zip(live, rec))

    def _same_critical(self, live: list[str], e: Entry) -> bool:
        if e.id not in self._crit:
            self._crit[e.id] = critical(e.request, e.kind == "llm")
        return self._crit[e.id] == live

    def match(self, kind: str, endpoint: str, request: Any, consume: bool = True) -> MatchResult:
        llm = kind == "llm"
        hit: Entry | None = None
        level, score = None, 1.0
        if "strict" in self.levels:
            hit = self._first_free(self._strict.get((kind, endpoint, strict_key(request)), []))
            level = "strict" if hit else None
        if not hit and "canonical" in self.levels:
            hit = self._first_free(self._canon.get((kind, endpoint, canonical_key(request, llm)), []))
            level = "canonical" if hit else None
        tool = request.get("params", {}).get("name") if not llm and isinstance(request, dict) else None
        cands = [e for e in self.entries if e.kind == kind and e.endpoint == endpoint
                 and (tool is None or e.tool_name == tool)]
        if llm:
            sh = shape(request)
            cands = [e for e in cands if shape(e.request) == sh]
        if not hit and "fuzzy" in self.levels and cands:
            live = _tokens(request, llm)
            live_msgs = _msg_tokens(request) if llm else []
            live_crit = critical(request, llm)
            best, best_s = None, -1.0
            for e in cands:
                if e.id in self.consumed and not self.allow_repeat:
                    continue
                if llm and not self._msgs_close(live_msgs, e):
                    continue
                s = jaccard(live, self._toks(e))
                if s > best_s and self._same_critical(live_crit, e):  # strict '>' keeps the earliest among ties (occurrence order)
                    best, best_s = e, s
            if best is not None and best_s >= self.threshold:
                hit, level, score = best, "fuzzy", best_s
        if hit:
            if consume:
                self.consume(hit)
            return MatchResult(hit, level, score)
        # miss: explain against the closest recording (consumed or not)
        pool = (cands or [e for e in self.entries if e.kind == kind and e.endpoint == endpoint]
                or [e for e in self.entries if e.kind == kind])
        if not pool:
            return MatchResult(None)
        live = _tokens(request, llm)
        closest = max(pool, key=lambda e: jaccard(live, self._toks(e)))
        return MatchResult(None, None, jaccard(live, self._toks(closest)),
                           json_diff(canonicalize(closest.request, llm), canonicalize(request, llm)), closest.seq)
