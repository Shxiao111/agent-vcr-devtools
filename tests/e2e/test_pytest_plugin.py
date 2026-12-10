"""pytest plugin: @pytest.mark.vcr_cassette records on the first run and replays offline (0 upstream calls) after."""
import subprocess
import sys

from helpers import DEMO, mcp_cmd

INNER = '''
import subprocess, sys, pytest

@pytest.mark.vcr_cassette({cas!r}, upstreams={{"openai": {url!r}, "anthropic": {url!r}}})
def test_flow(vcr, tmp_path):
    env = {{**vcr.env, "DEMO_STATE_DIR": str(tmp_path), "MCP_SERVER_CMD": {mcp!r},
           "OPENAI_API_KEY": "sk-demo-NOT-A-REAL-KEY-0123456789abcdef"}}
    p = subprocess.run([sys.executable, {agent!r}], env=env, capture_output=True, text=True, timeout=120)
    assert "open items recorded" in p.stdout, p.stderr
    print("MODE", vcr.mode)
'''


def test_vcr_marker_record_then_replay(tmp_path, mock_server):
    cas = tmp_path / "flow.vcr.jsonl"
    (tmp_path / "test_inner.py").write_text(INNER.format(cas=str(cas), url=mock_server.url, mcp=mcp_cmd(),
                                                         agent=str(DEMO / "agent.py")), encoding="utf-8")
    run = lambda: subprocess.run([sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider",  # noqa: E731
                                  "--rootdir", str(tmp_path), "test_inner.py"],
                                 cwd=tmp_path, capture_output=True, text=True, timeout=300)
    first = run()
    assert first.returncode == 0 and "MODE record" in first.stdout, first.stdout + first.stderr
    assert cas.exists()
    mock_server.mock.calls.clear()
    second = run()
    assert second.returncode == 0 and "MODE replay" in second.stdout, second.stdout + second.stderr
    assert sum(mock_server.mock.calls.values()) == 0  # replay never reached the upstream
