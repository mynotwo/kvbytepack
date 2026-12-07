from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace
from typing import Any, List, Tuple

from kvbytepack import (
    AlertNotifier,
    AlertPolicy,
    KVBytePackLangChainHandler,
    KVBytePackLiteLLMCallback,
)


def _start_webhook_server() -> Tuple[ThreadingHTTPServer, List[dict]]:
    received: List[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            received.append(json.loads(self.rfile.read(length).decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, received


def test_litellm_callback_autofix_sync_async_and_alerts():
    server, received = _start_webhook_server()
    webhook_url = f"http://127.0.0.1:{server.server_address[1]}/hook"
    try:
        notifier = AlertNotifier(webhook_url, policy=AlertPolicy(min_hit_rate=0.9, alert_on_breaks=True))
        cb = KVBytePackLiteLLMCallback(auto_fix=True, session_id="lite-fallback", notifier=notifier)

        raw_req = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "Request ID: req_999000\nRule 1."},
                {"role": "user", "content": "hi"},
            ],
            "tools": [
                {"type": "function", "function": {"name": "z_fn"}},
                {"type": "function", "function": {"name": "a_fn"}},
            ],
            "timeout": 20.0,
        }
        fixed_req = cb.pre_call_hook(raw_req)
        assert [t["function"]["name"] for t in fixed_req["tools"]] == ["a_fn", "z_fn"]
        assert "[Volatile Context]" in fixed_req["messages"][1]["content"]
        assert fixed_req["timeout"] == 20.0

        async def _async_flow() -> None:
            patched = await cb.async_pre_call_hook(data=raw_req)
            assert [t["function"]["name"] for t in patched["tools"]] == ["a_fn", "z_fn"]

            cb.log_pre_api_call(
                "gpt-4o",
                [
                    {"role": "system", "content": "Current time: 2026-12-06T01:00:00Z\nRule."},
                    {"role": "user", "content": "turn 1"},
                ],
                {"litellm_call_id": "call-1", "metadata": {"session_id": "s-lite"}},
            )
            cb.log_success_event(
                {"litellm_call_id": "call-1"},
                {"usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 0}}},
            )
            await cb.async_log_success_event(
                {
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "system", "content": "Current time: 2026-12-06T01:01:00Z\nRule."},
                        {"role": "user", "content": "turn 1"},
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "turn 2"},
                    ],
                    "metadata": {"session_id": "s-lite"},
                },
                {"usage": {"prompt_tokens": 1200, "prompt_tokens_details": {"cached_tokens": 0}}},
            )

        asyncio.run(_async_flow())
        report = cb.audit()
        assert report.total_requests == 2
        assert "DYNAMIC_TIMESTAMP_IN_PREFIX" in report.break_counts
        assert len(received) >= 1
    finally:
        server.shutdown()
        server.server_close()


def test_langchain_handler_records_langgraph_turns_and_cache_usage():
    server, received = _start_webhook_server()
    webhook_url = f"http://127.0.0.1:{server.server_address[1]}/hook"
    try:
        notifier = AlertNotifier(webhook_url, policy=AlertPolicy(min_hit_rate=0.80, alert_on_breaks=True))
        handler = KVBytePackLangChainHandler(notifier=notifier)

        sys0 = SimpleNamespace(type="system", content="Current time: 2026-12-06T02:00:00Z\nGuide.")
        usr0 = SimpleNamespace(type="human", content="step 1")
        handler.on_chat_model_start(
            {"kwargs": {"model": "claude-sonnet-4"}},
            [[sys0, usr0]],
            run_id="run-1",
            metadata={"thread_id": "lg-thread-7"},
            invocation_params={"tools": [{"name": "search"}]},
        )
        ai_msg0 = SimpleNamespace(
            usage_metadata={
                "input_tokens": 1000,
                "output_tokens": 50,
                "input_token_details": {"cache_read": 0, "cache_creation": 800},
            }
        )
        handler.on_llm_end(SimpleNamespace(generations=[[SimpleNamespace(message=ai_msg0)]]), run_id="run-1")

        sys1 = SimpleNamespace(type="system", content="Current time: 2026-12-06T02:01:00Z\nGuide.")
        ai_hist = SimpleNamespace(type="ai", content="calling search", tool_calls=[{"name": "search", "args": {}}])
        tool_res = SimpleNamespace(type="tool", content='{"ok":true}', tool_call_id="tc_1")
        usr1 = SimpleNamespace(type="human", content="step 2")
        handler.on_chat_model_start(
            None,
            [[sys1, usr0, ai_hist, tool_res, usr1]],
            run_id="run-2",
            metadata={"thread_id": "lg-thread-7"},
            invocation_params={"model_name": "claude-sonnet-4"},
        )
        ai_msg1 = SimpleNamespace(
            usage_metadata={
                "input_tokens": 1200,
                "output_tokens": 40,
                "input_token_details": {"cache_read": 0, "cache_creation": 0},
            }
        )
        handler.on_llm_end(SimpleNamespace(generations=[[SimpleNamespace(message=ai_msg1)]]), run_id="run-2")

        handler.on_llm_start({"kwargs": {"model": "gpt-4o"}}, ["ping"], run_id="run-err")
        handler.on_llm_error(RuntimeError("boom"), run_id="run-err")

        report = handler.audit()
        assert report.total_requests == 2
        assert report.total_sessions == 1
        assert report.findings[0].session_id == "lg-thread-7"
        assert "DYNAMIC_TIMESTAMP_IN_PREFIX" in report.break_counts
        assert len(received) >= 1
    finally:
        server.shutdown()
        server.server_close()
