from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import kvbytepack
from kvbytepack import TraceRecorder, wrap_anthropic, wrap_openai


class _FakeModelDump:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def model_dump(self) -> dict:
        return dict(self._payload)


class _DummyResponseFormat:
    pass


class _FakeNotGiven:
    pass


_FakeNotGiven.__name__ = "NotGiven"


def test_top_level_exports_and_py_typed():
    pkg_dir = Path(kvbytepack.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
    for name in (
        "audit_file",
        "audit_records",
        "fix_trace",
        "stabilize_request",
        "wrap_openai",
        "wrap_anthropic",
        "TraceRecorder",
        "KVProxyServer",
        "calculate_roi",
    ):
        assert hasattr(kvbytepack, name)


def test_codec_missing_dependency_raises_clear_error(monkeypatch):
    for mod_name in ("kvbytepack.codec", "kvbytepack.tensor", "numpy", "zstandard"):
        monkeypatch.setitem(sys.modules, mod_name, None)
    kvbytepack.__dict__.pop("zip_tensor", None)
    kvbytepack.__dict__.pop("encode", None)

    with pytest.raises(ImportError, match="kvbytepack\\[codec\\]"):
        _ = kvbytepack.zip_tensor
    with pytest.raises(ImportError, match="kvbytepack\\[codec\\]"):
        _ = kvbytepack.encode

    kvbytepack.__dict__.pop("zip_tensor", None)
    kvbytepack.__dict__.pop("encode", None)


def test_wrap_openai_sync_chat_responses_and_passthrough(tmp_path):
    captured_chat = []
    captured_resp = []

    class FakeChatCompletions:
        def create(self, **kwargs):
            captured_chat.append(kwargs)
            return SimpleNamespace(
                usage=_FakeModelDump(
                    {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 800}}
                )
            )

    class FakeResponses:
        def create(self, **kwargs):
            captured_resp.append(kwargs)
            return {"usage": {"input_tokens": 500, "input_tokens_details": {"cached_tokens": 400}}}

    class FakeOpenAI:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=FakeChatCompletions())
            self.responses = FakeResponses()
            self.models = SimpleNamespace(list=lambda: ["gpt-4o"])
            self.entered = False
            self.exited = False

        def __enter__(self):
            self.entered = True
            return self

        def __exit__(self, *args):
            self.exited = True

    raw = FakeOpenAI()
    events = []
    with wrap_openai(raw, session_id="s-oai", on_fix=events.append) as client:
        assert raw.entered is True
        assert client.unwrap() is raw
        assert client.models.list() == ["gpt-4o"]

        client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "Request ID: req_123456\nStatic rules."},
                {"role": "user", "content": "hi"},
            ],
            tools=[
                {"type": "function", "function": {"name": "z_tool", "parameters": {"b": 1, "a": 2}}},
                {"type": "function", "function": {"name": "a_tool", "parameters": {"d": 4, "c": 3}}},
            ],
            timeout=15.0,
            response_format=_DummyResponseFormat,
            extra_headers=_FakeNotGiven(),
        )
        client.chat.completions.create(
            model="gpt-4o",
            stream=True,
            messages=[{"role": "user", "content": "streaming turn"}],
        )
        client.responses.create(
            model="gpt-5",
            instructions="Today is 2026-12-05\nBe brief.",
            input=[{"role": "user", "content": "status"}],
        )

    assert raw.exited is True
    assert events
    assert [t["function"]["name"] for t in captured_chat[0]["tools"]] == ["a_tool", "z_tool"]
    assert "req_123456" not in captured_chat[0]["messages"][0]["content"]
    assert "[Volatile Context]" in captured_chat[0]["messages"][1]["content"]
    assert captured_chat[0]["response_format"] is _DummyResponseFormat
    assert captured_chat[0]["timeout"] == 15.0
    assert "Today is" not in captured_resp[0]["instructions"]

    report = client.kvbytepack_recorder.audit()
    assert report.total_requests == 3
    out_path = client.kvbytepack_recorder.save(tmp_path / "sdk.jsonl")
    assert out_path.is_file() and len(out_path.read_text(encoding="utf-8").splitlines()) == 3


def test_wrap_anthropic_sync_and_async():
    seen_calls = []

    class FakeMessages:
        def create(self, **kwargs):
            seen_calls.append(kwargs)
            return SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=200,
                    cache_read_input_tokens=1500,
                    cache_creation_input_tokens=0,
                )
            )

        def stream(self, **kwargs):
            seen_calls.append({"stream_helper": True, **kwargs})
            return SimpleNamespace(text="stream")

    raw_sync = SimpleNamespace(messages=FakeMessages())
    wrapped = wrap_anthropic(raw_sync, session_id="s-anth")
    wrapped.messages.create(
        model="claude-sonnet-4",
        system=[
            {"type": "text", "text": "System guide " * 400},
            {"type": "thinking", "thinking": "internal"},
        ],
        messages=[{"role": "user", "content": "Analyze"}],
    )
    assert seen_calls[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in seen_calls[0]["system"][1]
    assert wrapped.messages.stream(
        model="claude-sonnet-4",
        system="Sys " * 1200,
        messages=[{"role": "user", "content": "Next"}],
    ).text == "stream"
    assert wrapped.kvbytepack_recorder.audit().total_requests == 2

    async def _run_async() -> None:
        async_calls = []

        class FakeAsyncMessages:
            async def create(self, **kwargs):
                async_calls.append(kwargs)
                return {"usage": {"input_tokens": 100, "cache_read_input_tokens": 900}}

        async_client = wrap_anthropic(SimpleNamespace(messages=FakeAsyncMessages()), session_id="s-async")
        await async_client.messages.create(
            model="claude-sonnet-4",
            system="Static " * 800,
            messages=[{"role": "user", "content": "Async turn"}],
        )
        assert isinstance(async_calls[0]["system"], list)
        assert async_calls[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert async_client.kvbytepack_recorder.audit().observed_cached_tokens == 900

    asyncio.run(_run_async())


def test_trace_recorder_max_records_cap():
    rec = TraceRecorder(max_records=2)
    for idx in range(4):
        rec.record({"model": "gpt-4o", "messages": [{"role": "user", "content": f"m{idx}"}]})
    rows = rec.records
    assert len(rows) == 2
    assert rows[0]["request"]["messages"][0]["content"] == "m2"
    assert rows[1]["request"]["messages"][0]["content"] == "m3"


def test_stabilize_tools_and_late_2026_pricing():
    tools = [
        {"type": "function", "function": {"name": "z_fn", "parameters": {"z": 1, "a": 2}}},
        {"type": "function", "function": {"name": "a_fn", "parameters": {"b": 2, "a": 1}}},
    ]
    out = kvbytepack.stabilize_tools(tools)
    assert [t["function"]["name"] for t in out] == ["a_fn", "z_fn"]
    assert list(out[0]["function"]["parameters"].keys()) == ["a", "b"]
    # Original list remains untouched
    assert [t["function"]["name"] for t in tools] == ["z_fn", "a_fn"]

    assert kvbytepack.resolve_pricing("anthropic/claude-opus-4-5-20251101").input_per_m == 5.0
    assert kvbytepack.resolve_pricing("claude-sonnet-4-5").model == "claude-sonnet-4-5"
    assert kvbytepack.resolve_pricing("google/gemini-2.5-pro").model == "gemini-2.5-pro"
    assert kvbytepack.resolve_pricing("llama.cpp/qwen3-32b").model == "qwen3-32b"
