"""Shared JSON canonicalization, deterministic tool sorting, and content-shape helpers."""
from __future__ import annotations

import copy
import json
from typing import Any, List, Optional, Sequence, Tuple


def sort_keys_recursive(obj: Any) -> Any:
    """Return a copy of dicts/lists with all dict keys sorted recursively."""
    if isinstance(obj, dict):
        return {k: sort_keys_recursive(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, list):
        return [sort_keys_recursive(item) for item in obj]
    return obj


def canonicalize_json_string(raw_str: str) -> str:
    """Canonicalize an embedded JSON object/array string into sorted compact JSON."""
    stripped = raw_str.strip()
    if not stripped.startswith(("{", "[")):
        return raw_str
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return raw_str
    if not isinstance(parsed, (dict, list)):
        return raw_str
    return json.dumps(
        sort_keys_recursive(parsed),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def canonicalize_json_value(value: Any) -> Any:
    """Recursively sort dict keys and canonicalize embedded JSON strings for diff checks."""
    if isinstance(value, dict):
        return {k: canonicalize_json_value(value[k]) for k in sorted(value.keys())}
    if isinstance(value, list):
        return [canonicalize_json_value(item) for item in value]
    if isinstance(value, str):
        return canonicalize_json_string(value)
    return value


def canonicalize_message_json(serialized_msg: str) -> Optional[str]:
    """Normalize a serialized message JSON string for semantic key-order comparison."""
    try:
        parsed = json.loads(serialized_msg)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, (dict, list)):
        return None
    return json.dumps(
        canonicalize_json_value(parsed),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def tool_sort_key(tool: Any) -> Tuple[str, str]:
    """Compute a deterministic sort key (name, canonical repr) for OpenAI/Anthropic tools."""
    name = ""
    if isinstance(tool, dict):
        if isinstance(tool.get("name"), str):
            name = tool["name"]
        elif isinstance(tool.get("function"), dict) and isinstance(tool["function"].get("name"), str):
            name = tool["function"]["name"]
    return (name, repr(sort_keys_recursive(tool)))


def stabilize_tools(tools: Sequence[Any]) -> List[Any]:
    """Return a deep-copied tool catalog sorted by tool name with canonicalized schema keys."""
    copied = [copy.deepcopy(t) for t in tools]
    return [sort_keys_recursive(t) for t in sorted(copied, key=tool_sort_key)]


def extract_lone_text(content: Any) -> Optional[str]:
    """Return text if content is a plain string or a single-element text block array."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and len(content) == 1:
        block = content[0]
        if (
            isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ):
            return block["text"]
    return None


def is_content_shape_flip(prev_serialized: str, curr_serialized: str) -> bool:
    """Detect messages whose text stayed identical but flipped between str and [text block]."""
    try:
        prev_obj = json.loads(prev_serialized)
        curr_obj = json.loads(curr_serialized)
    except json.JSONDecodeError:
        return False
    if not (isinstance(prev_obj, dict) and isinstance(curr_obj, dict)):
        return False
    if prev_obj.get("role") != curr_obj.get("role"):
        return False

    prev_other = {k: sort_keys_recursive(v) for k, v in prev_obj.items() if k != "content"}
    curr_other = {k: sort_keys_recursive(v) for k, v in curr_obj.items() if k != "content"}
    if prev_other != curr_other:
        return False

    prev_content = prev_obj.get("content")
    curr_content = curr_obj.get("content")
    if prev_content == curr_content:
        return False
    prev_text = extract_lone_text(prev_content)
    curr_text = extract_lone_text(curr_content)
    return prev_text is not None and prev_text == curr_text


def canonicalize_history_item(item: Any) -> Any:
    """Sort JSON keys inside tool calls, arguments, and tool outputs of one message."""
    if not isinstance(item, dict):
        return item
    out = dict(item)
    role = out.get("role")
    if role == "tool" and isinstance(out.get("content"), str):
        out["content"] = canonicalize_json_string(out["content"])
    elif role == "tool" and isinstance(out.get("content"), (dict, list)):
        out["content"] = sort_keys_recursive(out["content"])

    if out.get("type") == "function_call" and isinstance(out.get("arguments"), str):
        out["arguments"] = canonicalize_json_string(out["arguments"])
    if out.get("type") == "function_call_output":
        val = out.get("output")
        if isinstance(val, str):
            out["output"] = canonicalize_json_string(val)
        elif isinstance(val, (dict, list)):
            out["output"] = sort_keys_recursive(val)

    tool_calls = out.get("tool_calls")
    if isinstance(tool_calls, list):
        new_calls = []
        for tc in tool_calls:
            if isinstance(tc, dict):
                tc_copy = dict(tc)
                fn = tc_copy.get("function")
                if isinstance(fn, dict):
                    fn_copy = dict(fn)
                    if isinstance(fn_copy.get("arguments"), str):
                        fn_copy["arguments"] = canonicalize_json_string(fn_copy["arguments"])
                    tc_copy["function"] = sort_keys_recursive(fn_copy)
                new_calls.append(sort_keys_recursive(tc_copy))
            else:
                new_calls.append(tc)
        out["tool_calls"] = new_calls

    content = out.get("content")
    if isinstance(content, list):
        new_blocks = []
        for block in content:
            if isinstance(block, dict):
                b_copy = dict(block)
                b_type = b_copy.get("type")
                if b_type == "tool_use" and isinstance(b_copy.get("input"), (dict, list)):
                    b_copy["input"] = sort_keys_recursive(b_copy["input"])
                elif b_type == "tool_result":
                    res_val = b_copy.get("content")
                    if isinstance(res_val, str):
                        b_copy["content"] = canonicalize_json_string(res_val)
                    elif isinstance(res_val, (dict, list)):
                        b_copy["content"] = sort_keys_recursive(res_val)
                new_blocks.append(b_copy)
            else:
                new_blocks.append(block)
        out["content"] = new_blocks
    return out


__all__ = [
    "canonicalize_history_item",
    "canonicalize_json_string",
    "canonicalize_json_value",
    "canonicalize_message_json",
    "extract_lone_text",
    "is_content_shape_flip",
    "sort_keys_recursive",
    "stabilize_tools",
    "tool_sort_key",
]
