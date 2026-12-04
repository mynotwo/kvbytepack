from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import urllib.request

from kvbytepack.proxy import KVProxyServer


def _start_mock_upstream():
    received_requests = []

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_requests.append((self.path, body))

            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                chunks = [
                    b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
                    b'data: {"usage":{"prompt_tokens":2000,"prompt_tokens_details":{"cached_tokens":1600}}}\n\n',
                    b"data: [DONE]\n\n",
                ]
                for c in chunks:
                    self.wfile.write(c)
                    self.wfile.flush()
                return

            resp = {
                "id": "chatcmpl-test",
                "usage": {
                    "prompt_tokens": 2000,
                    "prompt_tokens_details": {"cached_tokens": 0 if len(received_requests) == 1 else 1500},
                },
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, received_requests


def _post_json(url: str, payload: dict, headers: dict | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, resp.read()


def test_proxy_health_dashboard_audit_and_sse_autofix(tmp_path):
    upstream, received = _start_mock_upstream()
    upstream_url = f"http://127.0.0.1:{upstream.server_address[1]}"
    proxy = KVProxyServer(
        host="127.0.0.1",
        port=0,
        upstream_url=upstream_url,
        auto_fix=True,
        db_path=tmp_path / "telemetry.db",
    )
    t = threading.Thread(target=proxy.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{proxy.port}"

    try:
        with urllib.request.urlopen(f"{base}/_kvbytepack/health", timeout=5) as r:
            assert json.loads(r.read())["status"] == "ok"
        with urllib.request.urlopen(f"{base}/_kvbytepack", timeout=5) as r:
            assert b"KVBytePack Cache Proxy" in r.read()

        # Turn 1: JSON with dynamic timestamp and unsorted tools -> auto_fix stabilizes before upstream
        status, _ = _post_json(
            f"{base}/v1/chat/completions",
            {
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": "Current time: 2026-12-04T10:00:00Z\nRule 1."},
                    {"role": "user", "content": "hello"},
                ],
                "tools": [
                    {"type": "function", "function": {"name": "z_fn"}},
                    {"type": "function", "function": {"name": "a_fn"}},
                ],
            },
            headers={"X-KVBytePack-Session": "sess-1"},
        )
        assert status == 200
        assert [t["function"]["name"] for t in received[0][1]["tools"]] == ["a_fn", "z_fn"]
        assert "Current time:" not in received[0][1]["messages"][0]["content"]

        # Turn 2: SSE streaming with break detected in raw input
        status2, sse_body = _post_json(
            f"{base}/v1/chat/completions",
            {
                "model": "gpt-4o",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "Current time: 2026-12-04T10:05:00Z\nRule 1."},
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "next"},
                ],
                "tools": [
                    {"type": "function", "function": {"name": "a_fn"}},
                    {"type": "function", "function": {"name": "z_fn"}},
                ],
            },
            headers={"X-KVBytePack-Session": "sess-1"},
        )
        assert status2 == 200
        assert b"data: [DONE]" in sse_body

        with urllib.request.urlopen(f"{base}/_kvbytepack/api/stats", timeout=5) as r:
            stats = json.loads(r.read())
        assert stats["total_requests"] == 2
        assert stats["observed_cached_tokens"] == 1600
        assert "DYNAMIC_TIMESTAMP_IN_PREFIX" in stats["break_counts"]
        assert stats["saved_usd"] > 0
    finally:
        proxy.shutdown()
        upstream.shutdown()
        upstream.server_close()
