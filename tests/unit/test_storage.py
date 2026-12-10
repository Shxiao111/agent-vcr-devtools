import gzip

import pytest

from agentvcr.schemas import DiagnosisReport, Entry, Finding, Trace
from agentvcr.storage import cassette_io
from agentvcr.storage.sqlite_store import Store


def _entries(tid):
    return [Entry(trace_id=tid, seq=s, kind="llm", endpoint="/v1/chat/completions", request={"b": 1, "a": s},
                  response={"text": f"needle{s}"}) for s in (3, 1, 2)]


@pytest.mark.parametrize("name", ["t.vcr.jsonl", "t.vcr.jsonl.gz"])
def test_cassette_roundtrip_deterministic(tmp_path, name):
    t = Trace(name="x")
    p = cassette_io.write_cassette(tmp_path / name, t, _entries(t.id))
    t2, es = cassette_io.read_cassette(p)
    assert t2.id == t.id and [e.seq for e in es] == [1, 2, 3]
    raw = gzip.open(p).read() if name.endswith(".gz") else p.read_bytes()
    assert b'{"a":1,"b":1}' in raw  # sorted keys -> git-friendly diffs
    p2 = cassette_io.write_cassette(tmp_path / ("2" + name), t2, es)
    raw2 = gzip.open(p2).read() if name.endswith(".gz") else p2.read_bytes()
    assert raw == raw2


def test_cassette_corruption_detected(tmp_path):
    t = Trace()
    p = cassette_io.write_cassette(tmp_path / "c.vcr.jsonl", t, _entries(t.id))
    p.write_bytes(p.read_bytes() + b"{not json\n")
    with pytest.raises(cassette_io.CassetteError):
        cassette_io.read_cassette(p)
    p.write_bytes(p.read_bytes().rsplit(b"\n", 2)[0] + b"\n" + p.read_bytes().splitlines()[1] + b"\n")
    with pytest.raises(cassette_io.CassetteError):
        cassette_io.read_cassette(p)  # duplicate seq


def test_cassette_blank_lines_ok_empty_and_bad_header_rejected(tmp_path):
    t = Trace()
    p = cassette_io.write_cassette(tmp_path / "b.vcr.jsonl", t, _entries(t.id))
    p.write_bytes(p.read_bytes().replace(b"\n", b"\n\r\n  \n"))  # blank / whitespace / CRLF lines are tolerated
    assert [e.seq for e in cassette_io.read_cassette(p)[1]] == [1, 2, 3]
    for body, msg in ((b"", "empty cassette"), (b"\n\n", "empty cassette"), (b"{oops\n", ":1 invalid header"),
                      (b'{"_vcr": 99, "trace": {}}\n', "unsupported cassette version")):
        p.write_bytes(body)
        with pytest.raises(cassette_io.CassetteError, match=msg):
            cassette_io.read_cassette(p)


def test_sqlite_wal_fts_and_fork_dag(tmp_path):
    st = Store(tmp_path / "a.db")
    assert st.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    t = Trace(name="parent")
    st.import_trace(t, _entries(t.id))
    child = Trace(name="child", parent_id=t.id, fork_step=2)
    st.upsert_trace(child)
    st.add_fork_edge(t.id, child.id, 2, "standalone", {"system_prompt": "x"}, 1.0)
    rows = {r["id"]: r for r in st.list_traces()}
    assert rows[t.id]["steps"] == 3 and rows[t.id]["llm_steps"] == 3
    assert st.children(t.id)[0]["child_id"] == child.id
    hits = st.search("needle2")
    assert len(hits) == 1 and hits[0]["seq"] == 2 and "\x02needle2\x03" in hits[0]["snippet"]
    st.save_diagnosis(DiagnosisReport(trace_id=t.id, findings=[Finding(code="X", severity="error", step=1, message="m")]), 1.0)
    assert st.get_diagnosis(t.id).findings[0].code == "X"
    st.delete_trace(child.id)
    assert st.get_trace(child.id) is None
