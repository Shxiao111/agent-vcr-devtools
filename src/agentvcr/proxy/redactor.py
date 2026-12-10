"""Pre-Persistence Redactor: every entry is scrubbed before it touches disk (cassette or SQLite).

Three layers: sensitive header names, sensitive dict keys, and value regexes (API keys, bearer tokens,
cloud/VCS tokens, JWTs, inline `password=...`, optional e-mail PII). Applied recursively to every string,
including raw SSE blocks, so a cassette can be committed to Git as-is.
"""
from __future__ import annotations

import re
from typing import Any

SENSITIVE_HEADERS = {
    "authorization", "proxy-authorization", "x-api-key", "api-key", "cookie", "set-cookie",
    "openai-organization", "openai-project", "x-goog-api-key", "anthropic-admin-key",
}
SENSITIVE_KEYS = {
    "api_key", "apikey", "password", "passwd", "secret", "client_secret", "access_token",
    "refresh_token", "authorization", "private_key", "token",
}

# (pattern, replacement, literal hints): a pattern can only match if one of its hints occurs in the lowercased
# string, so the common no-secret string costs one lower() + a few C-level `in` checks instead of ~10 regex scans.
_SECRET_PATTERNS: list[tuple[re.Pattern, str, tuple[str, ...]]] = [
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"), "[REDACTED_API_KEY]", ("sk-ant-",)),
    (re.compile(r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{16,}"), "[REDACTED_API_KEY]", ("sk-",)),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-~+/]{8,}=*"), "Bearer [REDACTED_TOKEN]", ("bearer",)),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]", ("akia",)),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED_GITHUB_TOKEN]", ("ghp_", "gho_", "ghu_", "ghs_", "ghr_")),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}"), "[REDACTED_SLACK_TOKEN]", ("xox",)),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "[REDACTED_API_KEY]", ("aiza",)),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"), "[REDACTED_JWT]", ("eyj",)),
    (re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token)(\\?[\"']?\s*[:=]\s*\\?[\"']?)([^\s\"'\\,;]{4,})"),
     r"\1\2[REDACTED_SECRET]", ("password", "passwd", "secret", "apikey", "api_key", "api-key",
                                "accesstoken", "access_token", "access-token")),
]
_EMAIL = (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]", ("@",))


class Redactor:
    def __init__(self, pii: bool = True, extra_patterns: list[str] | None = None, extra_keys: list[str] | None = None):
        self.patterns = list(_SECRET_PATTERNS)
        if pii:
            self.patterns.append(_EMAIL)
        for p in extra_patterns or []:
            self.patterns.append((re.compile(p), "[REDACTED]", ()))  # no hint: always scanned
        self.keys = SENSITIVE_KEYS | {k.lower() for k in extra_keys or []}

    def text(self, s: str) -> str:
        low = s.lower()
        for pat, repl, hints in self.patterns:
            if not hints or any(h in low for h in hints):
                s = pat.sub(repl, s)
        return s

    def value(self, v: Any) -> Any:
        if isinstance(v, str):
            return self.text(v)
        if isinstance(v, dict):
            return {k: ("[REDACTED]" if isinstance(k, str) and k.lower() in self.keys and isinstance(val, str)
                        else self.value(val)) for k, val in v.items()}
        if isinstance(v, list):
            return [self.value(x) for x in v]
        return v

    def headers(self, h: dict[str, str]) -> dict[str, str]:
        return {k: ("[REDACTED]" if k.lower() in SENSITIVE_HEADERS else self.text(v)) for k, v in h.items()}
