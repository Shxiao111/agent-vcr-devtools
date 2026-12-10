"""Phase 1 DoD: the recording tee adds < 15 ms to time-to-first-token (median over repeated streams)."""
import statistics
import time

import httpx

from agentvcr.proxy.llm_proxy import ProxyServer, create_app
from agentvcr.proxy.session import Session

BODY = {"model": "mock-chat", "stream": True, "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}


def _ttft(client: httpx.Client, url: str) -> float:
    t0 = time.perf_counter()
    with client.stream("POST", url + "/v1/chat/completions", json=BODY) as r:
        it = r.iter_raw()
        next(it)
        ttft = time.perf_counter() - t0
        for _ in it:
            pass
    return ttft * 1000


def test_ttft_overhead_under_15ms(tmp_path, mock_server):
    s = Session("record", tmp_path / "t.vcr.jsonl", home=tmp_path)
    with ProxyServer(create_app(s, {"openai": mock_server.url})) as px, httpx.Client(trust_env=False) as c:
        for _ in range(3):  # warm up both paths
            _ttft(c, mock_server.url), _ttft(c, px.url)
        direct = [_ttft(c, mock_server.url) for _ in range(25)]
        proxied = [_ttft(c, px.url) for _ in range(25)]
    s.close()
    overhead = statistics.median(proxied) - statistics.median(direct)
    print(f"TTFT direct={statistics.median(direct):.2f}ms proxied={statistics.median(proxied):.2f}ms overhead={overhead:.2f}ms")
    assert overhead < 15
    assert len([e for e in s.entries if e.kind == "llm" and e.stream]) == 28
