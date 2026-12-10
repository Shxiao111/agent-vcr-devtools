# exp4 — debugging loop cost: full re-runs vs diagnose + time-travel fork

10 tasks (demo agent, injected defect `mock-agent-bug`: db_insert gets a string row, retried 3x, then a false success claim; 17 steps each). Each task: 5 fix iterations (4 wrong prompt fixes, then the right one), every iteration validated with pass^3 (k=3 trials). Treatment adds one final full live run x3 to confirm.

| total over all tasks | full re-run (control) | diagnose + fork (treatment) | change |
|---|---|---|---|
| LLM tokens | 479,709 | 401,469 | −16% |
| live LLM calls | 1,164 | 768 | −34% |
| real tool executions | 1,014 | 174 | −83% |
| real write side effects (db rows / emails) | 414 | 54 | −87% |
| machine time per bug (s) | 68.6 | 52.0 | −24% |

- Root step chosen by L1 (0 tokens): [11]; findings ['REPEATED_CALL_LOOP', 'SCHEMA_VIOLATION', 'UNHANDLED_TOOL_ERROR'].
- pass^3 reached 100% at iteration 5 in both arms: control True, fork True, confirm run True.
- Tokens: provider usage when present; OpenAI streams carry none (demo agent doesn't set stream_options.include_usage), so those steps use the mock's own chars/4 rule on request messages + response - same rule in both arms.
- MTTR here is machine time with a mock LLM (TTFT 100 ms, 100 tok/s) and excludes human reading time; with real models the per-call latency and token prices scale both arms, the ratio is what carries over.