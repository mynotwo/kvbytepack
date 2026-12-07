from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any, List, Tuple

import pytest

from kvbytepack import (
    AlertNotifier,
    AlertPolicy,
    audit_records,
    detect_webhook_provider,
    evaluate_policy,
    format_feishu_payload,
    format_generic_payload,
    format_slack_payload,
    send_webhook_alert,
)
from kvbytepack._demo import build_demo_trace
from kvbytepack.cli import main


def _start_webhook_server() -> Tuple[ThreadingHTTPServer, List[dict]]:
    received: List[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, received


def test_evaluate_policy_and_payload_formatters():
    demo_report = audit_records(build_demo_trace())
    event = evaluate_policy(demo_report, AlertPolicy(min_hit_rate=0.70, min_wasted_usd=0.01), project="checkout-agent")
    assert event.triggered is True
    assert len(event.reasons) == 3

    slack = format_slack_payload(event)
    assert slack["blocks"][0]["text"]["text"] == "[KVBytePack] Cache regression in checkout-agent"

    feishu = format_feishu_payload(event)
    assert feishu["msg_type"] == "interactive"
    assert feishu["card"]["header"]["template"] == "red"

    generic = format_generic_payload(event)
    assert generic["event"] == "kvbytepack.cache_regression"
    assert generic["metrics"]["total_requests"] == 10

    assert detect_webhook_provider("https://hooks.slack.com/services/T0/B0/XX") == "slack"
    assert detect_webhook_provider("https://open.feishu.cn/open-apis/bot/v2/hook/abc") == "feishu"
    assert detect_webhook_provider("https://alerts.example.com/hook") == "generic"

    clean_report = audit_records(
        [{"session_id": "clean", "request": {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}}]
    )
    ok_event = evaluate_policy(clean_report, AlertPolicy(min_hit_rate=0.0, alert_on_breaks=True))
    assert ok_event.triggered is False

    guarded = evaluate_policy(demo_report, AlertPolicy(min_requests=100))
    assert guarded.triggered is False


def test_alert_notifier_cooldown_url_validation_and_cli_delivery():
    demo_report = audit_records(build_demo_trace())
    with pytest.raises(ValueError, match="http:// or https://"):
        send_webhook_alert("file:///tmp/bad.json", evaluate_policy(demo_report))

    server, received = _start_webhook_server()
    url = f"http://127.0.0.1:{server.server_address[1]}/webhook"
    try:
        notifier = AlertNotifier(
            url,
            policy=AlertPolicy(min_hit_rate=0.70, cooldown_seconds=60.0),
            provider="feishu",
            project="support-bot",
        )
        sent1 = notifier.notify_if_needed(demo_report, now=100.0)
        throttled = notifier.notify_if_needed(demo_report, now=120.0)
        sent2 = notifier.notify_if_needed(demo_report, now=165.0)
        assert sent1 is not None
        assert throttled is None
        assert sent2 is not None
        assert len(received) == 2
        assert received[0]["msg_type"] == "interactive"

        exit_code = main(
            ["audit", "--demo", "--webhook-url", url, "--webhook-provider", "slack", "--project", "ci-gate"]
        )
        assert exit_code == 0
        assert len(received) == 3
        assert "blocks" in received[2]
    finally:
        server.shutdown()
        server.server_close()

    # Unreachable endpoint should swallow OSError when raise_on_error=False
    closed_notifier = AlertNotifier(url, raise_on_error=False)
    assert closed_notifier.notify_if_needed(demo_report, now=1.0) is None
