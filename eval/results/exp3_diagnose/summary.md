# exp3 — failure diagnosis on public traces

99 traces: Who&When (80 with ground-truth mistake step + agent) and MAST-Data (18 with failure-mode labels; label strings from several taxonomy versions were normalised by name to 12 FM classes).

| method | Top-1 step acc | Hit@3 |
|---|---|---|
| random step (expected) | 7.8% | 23.4% |
| always last step | 6.2% | 6.2% |
| always first non-human step | 11.3% | 11.3% |
| L1 rules (0 tokens) | 12.5% | 27.5% |

| method | responsible-agent acc | MAST Macro-F1 |
|---|---|---|
| L1 rules | 23.7% | 0.072 |
| majority label (FM-3.2) for all | – | 0.070 |

- Diagnosis input size: raw trace JSON ≈ 15,548 tokens/trace vs L1-anchored compressed ≈ 1,715 (**−89%**, chars/4 estimate). L1 runs in 3.93 ms/trace (p50), 0 tokens.
- **Raw-JSON-to-LLM and L1+L2 attribution were NOT run**: no AGENTVCR_L2_* key on this machine. Set it and re-run `eval/run_benchmarks.py exp3` to fill those rows; no accuracy is claimed for them.
- These public traces are message logs (no tool-call JSON), so only the text heuristics of L1 apply; the 8 structural rules target live proxy traces (see tests/e2e/test_diagnose.py).
- Caveat: filling spare Hit@3 slots with the first anchor's neighbours was decided after looking at this set's offsets (not a held-out result); Top-1 is unaffected by it.