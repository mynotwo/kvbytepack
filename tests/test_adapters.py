from __future__ import annotations

import json

from kvbytepack import audit_file, load_trace
from kvbytepack.cli import main


def test_load_wrapped_json_exports(tmp_path):
    p = tmp_path / "wrapped.json"
    p.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "session_id": "wrap-1",
                        "request": {
                            "model": "gpt-4o",
                            "messages": [
                                {"role": "system", "content": "Static prompt."},
                                {"role": "user", "content": "turn 1"},
                            ],
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    rows = load_trace(p)
    assert len(rows) == 1
    assert audit_file(p).total_requests == 1


def test_langfuse_adapter_and_cli_flag(tmp_path, capsys):
    lf_path = tmp_path / "langfuse.json"
    lf_path.write_text(
        json.dumps(
            [
                {
                    "id": "gen-1",
                    "traceId": "lf-trace-1",
                    "sessionId": "lf-sess-1",
                    "model": "claude-sonnet-4",
                    "input": [
                        {"role": "system", "content": "Current time: 2026-12-05T01:00:00Z\nRule 1."},
                        {"role": "user", "content": "step 1"},
                    ],
                    "tools": [{"name": "b_tool"}, {"name": "a_tool"}],
                    "usageDetails": {"input": 1000, "cachedInput": 0},
                },
                {
                    "id": "gen-2",
                    "traceId": "lf-trace-1",
                    "sessionId": "lf-sess-1",
                    "model": "claude-sonnet-4",
                    "input": [
                        {"role": "system", "content": "Current time: 2026-12-05T01:01:00Z\nRule 1."},
                        {"role": "user", "content": "step 1"},
                        {"role": "assistant", "content": "done"},
                        {"role": "user", "content": "step 2"},
                    ],
                    "tools": [{"name": "a_tool"}, {"name": "b_tool"}],
                    "usageDetails": {"input": 1200, "cachedInput": 0},
                },
            ]
        ),
        encoding="utf-8",
    )

    report = audit_file(lf_path, fmt="langfuse")
    assert report.total_requests == 2
    assert report.total_sessions == 1
    assert "DYNAMIC_TIMESTAMP_IN_PREFIX" in report.break_counts
    assert "UNSTABLE_TOOL_ORDER" in report.break_counts

    exit_code = main(["audit", str(lf_path), "--input-format", "langfuse", "--format", "json"])
    assert exit_code == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["total_requests"] == 2


def test_litellm_adapter_normalization(tmp_path):
    lm_path = tmp_path / "litellm.jsonl"
    lines = [
        {
            "call_id": "call-1",
            "model": "gpt-4o",
            "metadata": {"session_id": "lite-1"},
            "messages": [
                {"role": "system", "content": "Request ID: req_aaa111\nGuide."},
                {"role": "user", "content": "hello"},
            ],
            "usage": {"prompt_tokens": 900, "prompt_tokens_details": {"cached_tokens": 0}},
        },
        {
            "call_id": "call-2",
            "model": "gpt-4o",
            "metadata": {"session_id": "lite-1"},
            "messages": [
                {"role": "system", "content": "Request ID: req_bbb222\nGuide."},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "next"},
            ],
            "usage": {"prompt_tokens": 1100, "prompt_tokens_details": {"cached_tokens": 0}},
        },
    ]
    lm_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    report = audit_file(lm_path, fmt="litellm")
    assert report.total_requests == 2
    assert report.total_sessions == 1
    assert "VOLATILE_ID_IN_PREFIX" in report.break_counts
