from agentvcr.proxy.redactor import Redactor

R = Redactor()


def test_secrets_in_text():
    s = ("openai sk-proj-abcdefghijklmnop0123456789 anth sk-ant-api03-ABCDEFGHIJKLMNOP aws AKIAABCDEFGHIJKLMNOP "
         "gh ghp_abcdefghijklmnopqrstuvwxyz0123 Authorization: Bearer abc.def-ghi_jkl password=hunter22 mail bob@corp.io")
    out = R.text(s)
    for leak in ("sk-proj-abc", "sk-ant-api03", "AKIAABCD", "ghp_abc", "abc.def-ghi", "hunter22", "bob@corp.io"):
        assert leak not in out, leak


def test_recursive_keys_and_headers():
    v = R.value({"api_key": "x", "nested": [{"token": "y", "ok": "fine"}], "msg": "key sk-abcdefghijklmnopqrstu"})
    assert v["api_key"] == "[REDACTED]" and v["nested"][0]["token"] == "[REDACTED]" and v["nested"][0]["ok"] == "fine"
    assert "sk-abc" not in v["msg"]
    h = R.headers({"Authorization": "Bearer sk-xxx", "X-Api-Key": "k", "Content-Type": "application/json"})
    assert h["Authorization"] == "[REDACTED]" and h["X-Api-Key"] == "[REDACTED]" and h["Content-Type"] == "application/json"


def test_json_escaped_secret_in_sse_block():
    blk = 'data: {"arguments": "{\\"password\\": \\"s3cr3tpw\\"}"}\n\n'
    assert "s3cr3tpw" not in R.text(blk)


def test_pii_optional_and_extra_patterns():
    assert "a@b.co" in Redactor(pii=False).text("a@b.co")
    assert "EMP-1234" not in Redactor(extra_patterns=[r"EMP-\d+"]).text("id EMP-1234")


def test_hint_prefilter_matches_bruteforce():
    corpus = ["plain text with nothing", "Authorization: BEARER abcdefgh12345", "AKIAABCDEFGHIJKLMNOP", "xoxb-1234567890-abc",
              "AIza" + "A" * 35, "eyJhbGciOiJI.eyJzdWIiOiIx.SflKxwRJSMeKKF", 'data: {"API-KEY": "abcd1234"}',
              "Access_Token=zzzz9999", "mail Bob@Corp.IO", "ghs_abcdefghijklmnopqrstuvwx", "sk-ant-api03-ABCDEFGHIJKL"]
    for s in corpus:
        brute = s
        for pat, repl, _ in R.patterns:
            brute = pat.sub(repl, brute)
        assert R.text(s) == brute, s
