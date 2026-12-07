"""Reproduce 4 real-world prompt-cache failure patterns modeled on live GitHub issues."""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List

from kvbytepack._demo import _STATIC_SYSTEM_GUIDE, _TOOL_DEFINITIONS
from kvbytepack.audit import audit_records
from kvbytepack.fix import fix_trace, verify_fix


def _openai_tools() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in _TOOL_DEFINITIONS[:8]
    ]


def _flip_dict_order(obj: Any, reverse: bool) -> Any:
    if isinstance(obj, dict):
        items = list(obj.items())
        if reverse:
            items.reverse()
        else:
            items.sort(key=lambda kv: kv[0])
        return {k: _flip_dict_order(v, reverse) for k, v in items}
    if isinstance(obj, list):
        return [_flip_dict_order(x, reverse) for x in obj]
    return obj


def build_pattern_1_postgres_jsonb() -> List[Dict[str, Any]]:
    """Modeled on vercel/ai#25698: Postgres jsonb reorders keys on reloaded tool history."""
    records: List[Dict[str, Any]] = []
    tools = _openai_tools()
    sys_msg = {"role": "system", "content": _STATIC_SYSTEM_GUIDE}
    canonical_history: List[Dict[str, Any]] = []

    for turn in range(6):
        if turn > 0:
            canonical_history.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{turn}",
                            "type": "function",
                            "function": {
                                "name": "search_code",
                                "arguments": json.dumps(
                                    {"branch": "main", "limit": 25, "repo": "kvbytepack", "step": turn},
                                    separators=(",", ":"),
                                ),
                            },
                        }
                    ],
                }
            )
            docs = [
                {
                    "file": f"kvbytepack/mod_{i}.py",
                    "score": 0.91 - i * 0.02,
                    "snippet": f"def handler_{turn}_{i}(): pass # repeated search payload block",
                    "verified": True,
                }
                for i in range(18)
            ]
            canonical_history.append(
                {
                    "role": "tool",
                    "tool_call_id": f"call_{turn}",
                    "content": json.dumps(
                        {"count": len(docs), "docs": docs, "status": "ok", "turn": turn},
                        separators=(",", ":"),
                    ),
                }
            )

        # Simulate DB jsonb reload flipping key order on all prior tool calls/results each turn
        reloaded: List[Dict[str, Any]] = []
        flip = turn % 2 == 1
        for msg in canonical_history:
            m = copy.deepcopy(msg)
            if m.get("role") == "assistant" and "tool_calls" in m:
                raw_args = json.loads(m["tool_calls"][0]["function"]["arguments"])
                m["tool_calls"][0]["function"]["arguments"] = json.dumps(
                    _flip_dict_order(raw_args, flip), separators=(",", ":")
                )
            elif m.get("role") == "tool":
                raw_out = json.loads(m["content"])
                m["content"] = json.dumps(_flip_dict_order(raw_out, flip), separators=(",", ":"))
            reloaded.append(m)

        user_msg = {"role": "user", "content": f"Analyze step {turn} findings."}
        messages = [sys_msg, *reloaded, user_msg]
        approx_tok = len(json.dumps(messages) + json.dumps(tools)) // 4
        static_tok = len(json.dumps(sys_msg) + json.dumps(tools)) // 4
        obs_cached = 0 if turn == 0 else static_tok
        records.append(
            {
                "session_id": "pattern-jsonb",
                "request": {"model": "gpt-4o", "messages": messages, "tools": tools},
                "usage": {
                    "prompt_tokens": approx_tok,
                    "prompt_tokens_details": {"cached_tokens": obs_cached},
                },
            }
        )
        canonical_history.append(user_msg)
    return records


def build_pattern_2_sliding_window() -> List[Dict[str, Any]]:
    """Modeled on yc-software/qm#4327: boundRecent sliding window drops oldest turns."""
    records: List[Dict[str, Any]] = []
    tools = copy.deepcopy(_TOOL_DEFINITIONS[:8])
    tools[-1]["cache_control"] = {"type": "ephemeral"}
    sys_blocks = [{"type": "text", "text": _STATIC_SYSTEM_GUIDE, "cache_control": {"type": "ephemeral"}}]
    full_history: List[Dict[str, str]] = []
    window_limit = 4

    for turn in range(8):
        if turn > 0:
            full_history.append({"role": "user", "content": f"Inspect module {turn - 1} for cache keys."})
            full_history.append({"role": "assistant", "content": f"Checked module {turn - 1}; found 2 keys. " * 12})
        window = full_history[-window_limit:]
        messages = [*copy.deepcopy(window), {"role": "user", "content": f"Inspect module {turn} for cache keys."}]
        approx_tok = (len(_STATIC_SYSTEM_GUIDE) + len(json.dumps(tools)) + len(json.dumps(messages))) // 4
        static_tok = (len(_STATIC_SYSTEM_GUIDE) + len(json.dumps(tools))) // 4
        obs_cached = 0 if turn == 0 else (static_tok if turn >= 3 else approx_tok - 20)
        records.append(
            {
                "session_id": "pattern-sliding-window",
                "request": {
                    "model": "claude-sonnet-4-20250514",
                    "system": sys_blocks,
                    "tools": tools,
                    "messages": messages,
                },
                "usage": {
                    "input_tokens": max(1, approx_tok - obs_cached),
                    "cache_read_input_tokens": obs_cached,
                    "cache_creation_input_tokens": static_tok if turn == 0 else 0,
                },
            }
        )
    return records


def build_pattern_3_volatile_header() -> List[Dict[str, Any]]:
    """Modeled on Urcra/silt#562: per-request attribution/timestamp header in system prompt."""
    records: List[Dict[str, Any]] = []
    tools = copy.deepcopy(_TOOL_DEFINITIONS[:8])
    tools[-1]["cache_control"] = {"type": "ephemeral"}
    history: List[Dict[str, str]] = []

    for turn in range(8):
        if turn > 0:
            history.append({"role": "user", "content": f"Check function {turn - 1}."})
            history.append({"role": "assistant", "content": f"Verified function {turn - 1} bounds."})
        sys_text = (
            f"x-attribution-trace: req_silt_{turn:02d}_8a3f9b1c\n"
            f"Current time: 2026-12-04T15:1{turn}:00Z\n\n"
            + _STATIC_SYSTEM_GUIDE
        )
        messages = [*copy.deepcopy(history), {"role": "user", "content": f"Check function {turn}."}]
        approx_tok = (len(sys_text) + len(json.dumps(tools)) + len(json.dumps(messages))) // 4
        records.append(
            {
                "session_id": "pattern-volatile-header",
                "request": {
                    "model": "claude-sonnet-4-20250514",
                    "system": [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}],
                    "tools": tools,
                    "messages": messages,
                },
                "usage": {
                    "input_tokens": approx_tok,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            }
        )
    return records


def build_pattern_4_missing_cache_control() -> List[Dict[str, Any]]:
    """Modeled on solidcraft#26168 & piper-morgan#2145: no cache_control on static catalog."""
    records: List[Dict[str, Any]] = []
    tools = copy.deepcopy(_TOOL_DEFINITIONS[:8])
    history: List[Dict[str, str]] = []
    for turn in range(8):
        if turn > 0:
            history.append({"role": "user", "content": f"Route task #{turn - 1}: summarize invoice PDF."})
            history.append({"role": "assistant", "content": f"Routed task #{turn - 1} to billing parser."})
        messages = [*copy.deepcopy(history), {"role": "user", "content": f"Route task #{turn}: summarize invoice PDF."}]
        approx_tok = (len(_STATIC_SYSTEM_GUIDE) + len(json.dumps(tools)) + len(json.dumps(messages))) // 4
        records.append(
            {
                "session_id": "pattern-missing-cc",
                "request": {
                    "model": "claude-sonnet-4-20250514",
                    "system": _STATIC_SYSTEM_GUIDE,
                    "tools": tools,
                    "messages": messages,
                },
                "usage": {
                    "input_tokens": approx_tok,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            }
        )
    return records


def build_pattern_5_agno_datetime() -> List[Dict[str, Any]]:
    """Modeled on agno-agi/agno#9094: add_datetime_to_context=True renders microsecond timestamp in system."""
    records: List[Dict[str, Any]] = []
    tools = copy.deepcopy(_TOOL_DEFINITIONS[:8])
    tools[-1]["cache_control"] = {"type": "ephemeral"}
    history: List[Dict[str, str]] = []

    for turn in range(8):
        if turn > 0:
            history.append({"role": "user", "content": f"Summarize customer ticket #{turn - 1}."})
            history.append({"role": "assistant", "content": f"Ticket #{turn - 1} categorized and logged."})
        sys_text = (
            _STATIC_SYSTEM_GUIDE
            + f"\n\n<additional_information>\n- The current time is 2026-12-04 15:20:{turn:02d}.{123456 + turn * 111111}.\n</additional_information>"
        )
        messages = [*copy.deepcopy(history), {"role": "user", "content": f"Summarize customer ticket #{turn}."}]
        static_write_tok = (len(sys_text) + len(json.dumps(tools))) // 4
        msg_tok = len(json.dumps(messages)) // 4
        records.append(
            {
                "session_id": "pattern-agno-datetime",
                "request": {
                    "model": "claude-sonnet-4-20250514",
                    "system": [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}],
                    "tools": tools,
                    "messages": messages,
                },
                "usage": {
                    "input_tokens": msg_tok,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": static_write_tok,
                },
            }
        )
    return records


def build_pattern_6_llamacpp_lone_text_block() -> List[Dict[str, Any]]:
    """Modeled on ggml-org/llama.cpp#33934: moving cache_control flips lone text block vs string."""
    records: List[Dict[str, Any]] = []
    tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": copy.deepcopy(t["input_schema"]),
            },
        }
        for t in _TOOL_DEFINITIONS[:8]
    ]
    static_tok = (len(_STATIC_SYSTEM_GUIDE) + len(json.dumps(tools))) // 4
    history: List[Dict[str, Any]] = []

    for turn in range(8):
        if turn > 0:
            prev_q = f"Inspect module {turn - 1} memory mapping and explain every allocation path. " * 4
            prev_a = f"Module {turn - 1} reserves contiguous arena buffers and frees blocks in LIFO order. " * 5
            history.append({"role": "user", "content": prev_q.strip()})
            history.append({"role": "assistant", "content": prev_a.strip()})

        curr_q = f"Inspect module {turn} memory mapping and explain every allocation path. " * 4
        messages = [
            {"role": "system", "content": _STATIC_SYSTEM_GUIDE},
            *copy.deepcopy(history),
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": curr_q.strip(), "cache_control": {"type": "ephemeral"}}
                ],
            },
        ]
        total_tok = (len(json.dumps(messages)) + len(json.dumps(tools))) // 4
        cached_tok = static_tok if turn > 0 else 0
        records.append(
            {
                "session_id": "pattern-llamacpp-shape",
                "request": {
                    "model": "qwen3-32b",
                    "tools": tools,
                    "messages": messages,
                },
                "usage": {
                    "prompt_tokens": total_tok,
                    "prompt_tokens_details": {"cached_tokens": cached_tok},
                },
            }
        )
    return records


def run_all() -> List[Dict[str, Any]]:
    cases = [
        ("vercel/ai#25698 (Postgres jsonb key order)", build_pattern_1_postgres_jsonb(), True),
        ("yc-software/qm#4327 (Sliding window trim)", build_pattern_2_sliding_window(), False),
        ("Urcra/silt#562 (Volatile system header)", build_pattern_3_volatile_header(), True),
        ("solidcraft#26168 / piper-morgan#2145 (Missing cache_control)", build_pattern_4_missing_cache_control(), True),
        ("agno-agi/agno#9094 (add_datetime_to_context in system)", build_pattern_5_agno_datetime(), True),
        ("ggml-org/llama.cpp#33934 (Lone text block vs string)", build_pattern_6_llamacpp_lone_text_block(), True),
    ]
    rows: List[Dict[str, Any]] = []
    for label, records, fixable in cases:
        before = audit_records(records, daily_requests=5000)
        if fixable:
            fixed, _ = fix_trace(records)
            _, after = verify_fix(records, fixed)
            after_hit = after.observed_hit_rate
            after_cost = after.observed_cost_usd
            after_breaks = sum(after.break_counts.values())
        else:
            after_hit = before.achievable_hit_rate
            after_cost = before.optimized_cost_usd
            after_breaks = 0
        rows.append(
            {
                "case": label,
                "requests": before.total_requests,
                "observed_hit_pct": round(before.observed_hit_rate * 100, 2),
                "after_hit_pct": round(after_hit * 100, 2),
                "before_cost_usd": round(before.observed_cost_usd, 4),
                "after_cost_usd": round(after_cost, 4),
                "projected_monthly_waste_5k_req_day_usd": round(before.projected_monthly_waste_usd, 2),
                "breaks": before.break_counts,
                "remaining_breaks_after_fix": after_breaks,
            }
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2))
