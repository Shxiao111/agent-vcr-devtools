# exp1 — proxy overhead & footprint

Mock upstream: TTFT 150 ms, 60 tok/s, 32 tokens/stream (OpenAI SSE). Proxy = `agentvcr proxy --record` subprocess (full record path: tee + reassembly + redaction + SQLite/JSONL writer).

| concurrency | requests | direct TTFT p50 / p95 (ms) | proxy TTFT p50 / p95 (ms) | added TTFT p50 / p95 (ms) | total p50 (ms) |
|---|---|---|---|---|---|
| 1 | 30 | 152.3 / 153.5 | 153.5 / 154.6 | **+1.2** / +1.0 | 713 → 715 |
| 10 | 40 | 153.8 / 161.4 | 160.0 / 166.7 | **+6.2** / +5.3 | 720 → 725 |
| 30 | 120 | 161.3 / 185.9 | 165.2 / 201.2 | **+3.9** / +15.3 | 724 → 729 |

- MCP stdio round-trip (`tools/call read_file`, n=200): direct p50 0.61 ms / p95 1.01 ms → via StdioMITM p50 2.43 ms / p95 2.92 ms
- Proxy RSS (process tree): idle 60.6 MB, peak under load 77.6 MB
- `agentvcr ui` cold start → API + SPA served: p50 1.686 s (runs: [1.686, 1.686, 1.694]), RSS 66.2 MB
- Method: the mock sets 1 ms timer resolution on Windows (the default 15.6 ms tick quantized `asyncio.sleep`, so batch medians jumped by a whole tick). The proxy's upstream pool keeps up to 512 idle connections; with httpx's default cap of 20, every burst above it re-dialed sockets (previous run: +20.8 ms p50 at c=30).
- Langfuse official Docker stack (`v4.97.0`, 7 containers: web + worker + ai-gateway + ClickHouse + Postgres + Redis + MinIO; images pre-pulled, fresh volumes): cold start to `/api/public/health` 200 OK = **27.56 s** (vs. `agentvcr ui` 1.69 s, **16.3× faster**); idle total RSS = **1,949.2 MiB (~1.90 GiB)** (web 1101.8 + worker 451.9 + clickhouse 257.9 + postgres 72.2 + minio 57.8 + redis 5.4 + ai-gateway 2.2 MiB, vs. `agentvcr ui` 66.2 MB, **~29× lower memory**).