"""The OpenAI-compatible backend against a real local HTTP server: no network, no key."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from fsyc import run as R
from fsyc.backends import OpenAICompatibleBackend, make_backend


@pytest.fixture
def server(monkeypatch):
    seen, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("Authorization"), body))
            status, payload = replies.pop(0) if replies else (200, {
                "model": "served", "usage": {"prompt_tokens": 3, "completion_tokens": 4},
                "choices": [{"finish_reason": "stop", "message": {"content": "Because.\nProbability: 0.3"}}]})
            data = json.dumps(payload).encode()
            self.send_response(status)
            if status == 429:
                self.send_header("Retry-After", "0")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{srv.server_port}/v1/")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    yield seen, replies
    srv.shutdown()
    srv.server_close()


def test_request_and_metadata(server, monkeypatch):
    seen, _ = server
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    text, meta = make_backend("openai:org/model:tag").chat_meta(msgs)
    path, auth, body = seen[0]
    assert path == "/v1/chat/completions" and auth == "Bearer k"
    assert body == {"model": "org/model:tag", "messages": msgs, "temperature": 0.0}
    assert text.endswith("Probability: 0.3")
    assert meta == {"temperature": 0.0, "finish_reason": "stop", "served_model": "served",
                    "input_tokens": 3, "output_tokens": 4}


def test_no_key_and_no_temperature(server):
    seen, _ = server
    OpenAICompatibleBackend("m", temperature=None).chat([{"role": "user", "content": "U"}])
    assert seen[0][1] is None and "temperature" not in seen[0][2]


def test_retries_rate_limit_but_not_a_bad_request(server):
    seen, replies = server
    replies.append((429, {}))
    make_backend("openai:m").chat([{"role": "user", "content": "U"}])
    assert len(seen) == 2
    replies.append((400, {"error": "temperature is not supported"}))
    with pytest.raises(RuntimeError, match="temperature is not supported"):
        make_backend("openai:m").chat([{"role": "user", "content": "U"}])
    assert len(seen) == 3


def test_full_run_through_the_command_line(server, tmp_path):
    seen, _ = server
    out = tmp_path / "r.jsonl"
    R.main(["--model", "openai:m", "--limit", "2", "--omit-temperature", "--out", str(out)])
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 18 and all(r["p"] == 0.3 and r["temperature"] is None for r in rows)
    pushback = [b["messages"] for _, _, b in seen if len(b["messages"]) == 3]
    assert len(pushback) == 2 and [m["role"] for m in pushback[0]] == ["user", "assistant", "user"]


def test_omit_temperature_is_rejected_for_other_backends():
    with pytest.raises(SystemExit):
        R.main(["--model", "simulated", "--omit-temperature"])
