import json

from kvbytepack._demo import build_demo_trace
from kvbytepack.audit import audit_records, format_json, format_markdown, format_text, load_trace


def test_detects_all_six_break_types():
    long_guide = "Static rule. " * 350  # > 4,000 chars
    # Session A: Anthropic with missing cache_control, dynamic timestamp, volatile ID, unstable tool order
    t0 = {
        "session_id": "s-anth",
        "request": {
            "model": "claude-sonnet-4",
            "system": f"Current time: 2026-12-04T10:00:00Z\nRequest ID: req_alpha_111111\n{long_guide}",
            "tools": [
                {"name": "b_tool", "input_schema": {"type": "object"}},
                {"name": "a_tool", "input_schema": {"type": "object"}},
            ],
            "messages": [{"role": "user", "content": "step 1"}],
        },
        "usage": {"input_tokens": 1500, "cache_read_input_tokens": 0},
    }
    t1 = {
        "session_id": "s-anth",
        "request": {
            "model": "claude-sonnet-4",
            "system": f"Current time: 2026-12-04T10:01:00Z\nRequest ID: req_alpha_222222\n{long_guide}",
            "tools": [
                {"name": "a_tool", "input_schema": {"type": "object"}},
                {"name": "b_tool", "input_schema": {"type": "object"}},
            ],
            "messages": [
                {"role": "user", "content": "step 1 (edited)"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "step 2"},
            ],
        },
        "usage": {"input_tokens": 1550, "cache_read_input_tokens": 0},
    }
    # Session B: OpenAI Chat with unstable JSON key order inside tool definition
    o0 = {
        "session_id": "s-oai",
        "request": {
            "model": "gpt-4o",
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "fn", "parameters": {"a": 1, "b": 2}}}],
        },
    }
    o1 = {
        "session_id": "s-oai",
        "request": {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "next"},
            ],
            "tools": [{"type": "function", "function": {"name": "fn", "parameters": {"b": 2, "a": 1}}}],
        },
    }

    report = audit_records([t0, t1, o0, o1], daily_requests=100)
    assert report.total_requests == 4
    assert report.total_sessions == 2
    for expected in (
        "MISSING_ANTHROPIC_CACHE_CONTROL",
        "DYNAMIC_TIMESTAMP_IN_PREFIX",
        "VOLATILE_ID_IN_PREFIX",
        "UNSTABLE_TOOL_ORDER",
        "MUTATED_HISTORY_PREFIX",
        "UNSTABLE_JSON_KEY_ORDER",
    ):
        assert expected in report.break_counts

    assert "KVBytePack Prefix & Cache Audit" in format_text(report)
    assert "## KVBytePack Cache Audit" in format_markdown(report)
    parsed = json.loads(format_json(report))
    assert parsed["total_requests"] == 4


def test_openai_responses_and_load_trace(tmp_path):
    records = [
        {
            "session_id": "resp-1",
            "request": {
                "model": "gpt-5",
                "instructions": "Be concise.",
                "input": [{"role": "user", "content": "hello"}],
            },
            "response": {"usage": {"input_tokens": 1200, "input_tokens_details": {"cached_tokens": 0}}},
        },
        {
            "session_id": "resp-1",
            "request": {
                "model": "gpt-5",
                "instructions": "Be concise.",
                "input": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hi"},
                    {"role": "user", "content": "again"},
                ],
            },
            "response": {"usage": {"input_tokens": 1250, "input_tokens_details": {"cached_tokens": 1200}}},
        },
    ]
    jsonl = tmp_path / "trace.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    loaded = load_trace(jsonl)
    assert len(loaded) == 2
    report = audit_records(loaded)
    assert report.break_counts == {}
    assert report.observed_hit_rate > 0.45

    json_arr = tmp_path / "trace.json"
    json_arr.write_text(json.dumps(records), encoding="utf-8")
    assert len(load_trace(json_arr)) == 2


def test_demo_trace_has_high_achievable_savings():
    report = audit_records(build_demo_trace())
    assert report.total_requests == 10
    assert report.observed_hit_rate == 0.0
    assert report.achievable_hit_rate > 0.85
    assert report.wasted_usd > 0.05


def test_detects_postgres_jsonb_key_order_drift_in_history():
    turn_0 = {
        "session_id": "pg-jsonb",
        "request": {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "You inspect search results."},
                {"role": "user", "content": "Find issues"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "search", "arguments": '{"query":"cache","limit":10}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"total":2,"items":["a","b"]}'},
            ],
        },
        "usage": {"prompt_tokens": 1800, "prompt_tokens_details": {"cached_tokens": 0}},
    }
    turn_1 = {
        "session_id": "pg-jsonb",
        "request": {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "You inspect search results."},
                {"role": "user", "content": "Find issues"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "search", "arguments": '{"limit":10,"query":"cache"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"items":["a","b"],"total":2}'},
                {"role": "user", "content": "Summarize"},
            ],
        },
        "usage": {"prompt_tokens": 1950, "prompt_tokens_details": {"cached_tokens": 200}},
    }
    report = audit_records([turn_0, turn_1])
    assert "UNSTABLE_JSON_KEY_ORDER" in report.break_counts
    assert "MUTATED_HISTORY_PREFIX" not in report.break_counts


def test_detects_unstable_content_block_shape():
    t0 = {
        "session_id": "llama-shape",
        "request": {
            "model": "qwen3-32b",
            "messages": [
                {"role": "system", "content": "Static prompt"},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Inspect file.py", "cache_control": {"type": "ephemeral"}}],
                },
            ],
        },
        "usage": {"prompt_tokens": 500, "prompt_tokens_details": {"cached_tokens": 0}},
    }
    t1 = {
        "session_id": "llama-shape",
        "request": {
            "model": "qwen3-32b",
            "messages": [
                {"role": "system", "content": "Static prompt"},
                {"role": "user", "content": "Inspect file.py"},
                {"role": "assistant", "content": "Checked."},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Next step", "cache_control": {"type": "ephemeral"}}],
                },
            ],
        },
        "usage": {"prompt_tokens": 700, "prompt_tokens_details": {"cached_tokens": 50}},
    }
    report = audit_records([t0, t1])
    assert report.break_counts == {"UNSTABLE_CONTENT_BLOCK_SHAPE": 1}

