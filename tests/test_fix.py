import copy

from kvbytepack._demo import build_demo_trace
from kvbytepack.fix import fix_trace, stabilize_request, verify_fix


def test_stabilize_request_does_not_mutate_input_and_fixes_all_layers():
    long_guide = "Static instruction line. " * 220  # > 4,000 chars
    raw = {
        "model": "claude-sonnet-4",
        "system": f"Current time: 2026-12-04T15:00:00Z\nRequest ID: req_abc1234567\n{long_guide}",
        "tools": [
            {"name": "zebra", "input_schema": {"z": 1, "a": 2}},
            {"name": "alpha", "input_schema": {"b": 2, "a": 1}},
        ],
        "messages": [{"role": "user", "content": "Explain codec.py"}],
    }
    snapshot = copy.deepcopy(raw)
    fixed, changes = stabilize_request(raw)

    assert raw == snapshot
    assert [t["name"] for t in fixed["tools"]] == ["alpha", "zebra"]
    assert list(fixed["tools"][0]["input_schema"].keys()) == ["a", "b"]
    assert isinstance(fixed["system"], list)
    assert fixed["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert fixed["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "Current time:" not in fixed["system"][0]["text"]
    assert "req_abc1234567" not in fixed["system"][0]["text"]
    assert "[Volatile Context]" in fixed["messages"][-1]["content"]
    assert "Current time:" in fixed["messages"][-1]["content"]
    assert len(changes) == 3


def test_stabilize_openai_responses_hoists_volatile_instructions():
    raw = {
        "model": "gpt-5",
        "instructions": "You are terse.\nToday is 2026-12-04.\nAlways verify tests.",
        "input": [{"role": "user", "content": "Check status"}],
    }
    fixed, changes = stabilize_request(raw)
    assert "2026-12-04" not in fixed["instructions"]
    assert "Always verify tests." in fixed["instructions"]
    assert "[Volatile Context]" in fixed["input"][0]["content"]
    assert any(c["action"] == "hoist_volatile_context" for c in changes)


def test_fix_demo_trace_raises_hit_rate_over_85_percent_with_zero_breaks():
    raw_records = build_demo_trace()
    fixed_records, changes = fix_trace(raw_records)
    assert len(changes) == 10
    before, after = verify_fix(raw_records, fixed_records)
    assert before.observed_hit_rate == 0.0
    assert after.observed_hit_rate > 0.85
    assert after.break_counts == {}
    assert after.observed_cost_usd < before.observed_cost_usd


def test_fix_canonicalizes_postgres_jsonb_history_round_trip():
    t0 = {
        "session_id": "pg-anth",
        "request": {
            "model": "claude-sonnet-4",
            "system": [{"type": "text", "text": "Static sys.", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": "Run tool"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "t1", "name": "lookup", "input": {"z": 1, "a": 2}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t1", "content": '{"b":2,"a":1}'}],
                },
            ],
        },
    }
    t1 = {
        "session_id": "pg-anth",
        "request": {
            "model": "claude-sonnet-4",
            "system": [{"type": "text", "text": "Static sys.", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": "Run tool"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "t1", "name": "lookup", "input": {"a": 2, "z": 1}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t1", "content": '{"a":1,"b":2}'}],
                },
                {"role": "user", "content": "Next question"},
            ],
        },
    }
    fixed, _ = fix_trace([t0, t1])
    before, after = verify_fix([t0, t1], fixed)
    assert "UNSTABLE_JSON_KEY_ORDER" in before.break_counts
    assert after.break_counts == {}
    assert after.observed_hit_rate > 0.4
    assert after.findings[1].observed_cached_tokens >= 80


def test_fix_respects_anthropic_four_breakpoint_ceiling_and_skips_thinking():
    payload = {
        "model": "claude-sonnet-4",
        "system": [
            {"type": "text", "text": "Static block"},
            {"type": "thinking", "thinking": "hidden"},
        ],
        "tools": [{"name": "tool_a", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "u1", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": [{"type": "text", "text": "u2", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": [{"type": "text", "text": "u3", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": [{"type": "text", "text": "u4", "cache_control": {"type": "ephemeral"}}]},
        ],
    }
    capped, changes = stabilize_request(payload, provider="anthropic", add_cache_control=True)
    assert not any(c["action"] == "add_anthropic_cache_control" for c in changes)
    assert "cache_control" not in capped["system"][0]

    payload_headroom = {
        "model": "claude-sonnet-4",
        "system": [
            {"type": "text", "text": "Static block"},
            {"type": "thinking", "thinking": "hidden"},
        ],
        "messages": [{"role": "user", "content": "hello"}],
    }
    fixed, changes2 = stabilize_request(payload_headroom, provider="anthropic", add_cache_control=True)
    assert any(c["action"] == "add_anthropic_cache_control" for c in changes2)
    assert fixed["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in fixed["system"][1]


def test_fix_collapses_lone_text_blocks_on_openai_but_keeps_anthropic_cc_and_snake_case():
    oai_t0 = {
        "session_id": "shape-fix",
        "request": {
            "model": "qwen3-32b",
            "messages": [
                {"role": "system", "content": "Always call run_command and session_manager carefully."},
                {"role": "user", "content": [{"type": "text", "text": "step 1", "cache_control": {"type": "ephemeral"}}]},
            ],
        },
    }
    oai_t1 = {
        "session_id": "shape-fix",
        "request": {
            "model": "qwen3-32b",
            "messages": [
                {"role": "system", "content": "Always call run_command and session_manager carefully."},
                {"role": "user", "content": "step 1"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": [{"type": "text", "text": "step 2", "cache_control": {"type": "ephemeral"}}]},
            ],
        },
    }
    fixed, _ = fix_trace([oai_t0, oai_t1])
    assert fixed[0]["request"]["messages"][1]["content"] == "step 1"
    assert "run_command" in fixed[0]["request"]["messages"][0]["content"]
    _, after = verify_fix([oai_t0, oai_t1], fixed)
    assert after.break_counts == {}

    anth_req = {
        "model": "claude-sonnet-4",
        "system": "Static",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "kept cc", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": [{"type": "text", "text": "unmarked lone"}]},
        ],
    }
    anth_fixed, _ = stabilize_request(anth_req, provider="anthropic")
    assert isinstance(anth_fixed["messages"][0]["content"], list)
    assert anth_fixed["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert anth_fixed["messages"][1]["content"] == "unmarked lone"

