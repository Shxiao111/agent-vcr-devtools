# exp2 — cassette matching & side-effect isolation

30 scenarios = 3 recorded demo runs (openai-stream, anthropic-stream, openai-bug(3x same write)) x 10 request perturbations applied at replay time. A hit counts only if it returns the recording of the *same* step. P10 changes semantics, so the right answer is a miss.

| metric | strict hash | canonical | 3-level + cursor |
|---|---|---|---|
| hit rate (P1–P9 steps) | 41.0% | 83.0% | 100.0% |
| prompt micro-edit hit rate (P6, P9 LLM steps) | 0.0% | 0.0% | 100.0% |
| wrong-step hits | 0 | 0 | 0 |
| false hits on semantic change (P10) | 0/41 (0%) | 0/41 (0%) | 0/41 (0%) |
| write leak if a miss falls through to the real tool | 35/70 (50%) | 7/70 (10%) | 7/70 (10%) |

**agentvcr Session (what the proxy actually runs): 0/70 write calls forwarded = 0% leak** (misses on write tools are answered with a blocked stub).

History: the first run of this experiment showed 19/41 (46%) false fuzzy hits on P10 (a replaced user task hidden by large shared tool schemas); the per-message similarity floor (matcher.MSG_FLOOR) was added in response, the table is the re-run.

Per-perturbation hit rate:

| perturbation | strict hash | canonical | 3-level + cursor |
|---|---|---|---|
| P1 exact | 100% | 100% | 100% |
| P2 key-order | 0% | 100% | 100% |
| P3 volatile fields | 0% | 100% | 100% |
| P4 new tool-call ids | 60% | 100% | 100% |
| P5 args re-serialized | 89% | 89% | 100% |
| P6 prompt micro-edit | 53% | 53% | 100% |
| P7 tool-output drift | 60% | 60% | 100% |
| P8 noise combo (P2+P3+P4+P5) | 0% | 89% | 100% |
| P9 noise + prompt edit | 0% | 53% | 100% |
| P10 semantic change (must miss) | 100% | 100% | 100% |