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
