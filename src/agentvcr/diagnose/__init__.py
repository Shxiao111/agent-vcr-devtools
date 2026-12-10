"""Two-level diagnosis: L1 deterministic rules (always) + optional L2 compressed LLM attribution."""
from __future__ import annotations

import time

from agentvcr.diagnose.l1_rules import RULES, root_candidates, run_l1
from agentvcr.schemas import DiagnosisReport, Entry, Trace


def diagnose(trace: Trace, entries: list[Entry], use_l2: bool = False, **kw) -> DiagnosisReport:
    t0 = time.perf_counter()
    entries = sorted(entries, key=lambda e: e.seq)
    findings = run_l1(entries, **kw)
    cands = root_candidates(findings)
    r = DiagnosisReport(trace_id=trace.id, findings=findings, root_cause_step=cands[0] if cands else None)
    if use_l2:
        from agentvcr.diagnose.l2_attributor import attribute
        r.l2 = attribute(trace, entries, findings)
        r.tokens_used = r.l2.get("tokens", 0)
        if r.l2.get("step") is not None:
            r.root_cause_step = r.l2["step"]
    r.elapsed_ms = (time.perf_counter() - t0) * 1000
    return r


__all__ = ["diagnose", "RULES"]
