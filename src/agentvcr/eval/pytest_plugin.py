"""pytest plugin (auto-registered via the `pytest11` entry point).

    @pytest.mark.vcr_cassette("tests/cassettes/flow.vcr.jsonl")
    def test_flow(vcr):
        subprocess.run([...], env=vcr.env)        # or use vcr.url / os.environ (already patched)
        assert vcr.stats["misses"] == 0

Mode: replay if the cassette exists, record otherwise; `--vcr-record` forces re-recording,
`mode="replay"` in the marker forbids recording (missing cassette -> fail). In replay mode the test fails on any
cassette miss or attempted write-tool side effect.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pytest


def pytest_addoption(parser):
    g = parser.getgroup("agentvcr")
    g.addoption("--vcr-record", action="store_true", help="re-record all @vcr_cassette cassettes against live upstreams")


def pytest_configure(config):
    config.addinivalue_line("markers", "vcr_cassette(path, mode='auto', upstreams=None, strict=True): run through an agentvcr proxy")


@dataclass
class VCR:
    url: str
    env: dict
    session: object
    mode: str

    @property
    def stats(self) -> dict:
        return self.session.stats


@pytest.fixture
def vcr(request, tmp_path_factory, monkeypatch):
    from agentvcr.cli import agent_env
    from agentvcr.proxy.llm_proxy import ProxyServer, create_app
    from agentvcr.proxy.session import Session

    mark = request.node.get_closest_marker("vcr_cassette")
    if mark is None:
        pytest.fail("the vcr fixture needs @pytest.mark.vcr_cassette(path)")
    path = Path(mark.args[0] if mark.args else mark.kwargs["path"])
    if not path.is_absolute():
        path = Path(request.config.rootpath) / path
    mode = mark.kwargs.get("mode", "auto")
    if request.config.getoption("--vcr-record"):
        mode = "record"
    elif mode == "auto":
        mode = "replay" if path.exists() else "record"
    if mode == "replay" and not path.exists():
        pytest.fail(f"cassette {path} not found (run with --vcr-record)")
    home = tmp_path_factory.mktemp("agentvcr")
    ups = mark.kwargs.get("upstreams") or {}
    s = Session(mode, path, home=home, name=request.node.nodeid, upstreams=ups)
    with ProxyServer(create_app(s, ups)) as srv:
        env = agent_env(srv.url)
        for k in ("OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "AGENTVCR_PROXY"):
            monkeypatch.setenv(k, env[k])
        yield VCR(srv.url, env, s, mode)
    s.close()
    if mode == "replay" and mark.kwargs.get("strict", True):
        assert s.stats["misses"] == 0, f"agentvcr: {s.stats['misses']} cassette misses (see {s.cassette_path})"
        assert s.stats["upstream_llm"] == 0 and s.stats["write_calls_forwarded"] == 0, s.stats
