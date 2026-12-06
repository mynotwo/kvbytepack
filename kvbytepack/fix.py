"""Deterministic request stabilizer for LLM prompt-cache and KV-prefix reuse."""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Sequence, Tuple

from .audit import (
    AuditReport,
    VOLATILE_ID_RE,
    VOLATILE_TIMESTAMP_RE,
    audit_records,
    detect_provider,
    extract_request_view,
    unwrap_record,
)
from .pricing import estimate_tokens

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _sort_keys_recursive(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sort_keys_recursive(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, list):
        return [_sort_keys_recursive(item) for item in obj]
    return obj


def _tool_sort_key(tool: Any) -> Tuple[str, str]:
    name = ""
    if isinstance(tool, dict):
        if isinstance(tool.get("name"), str):
            name = tool["name"]
        elif isinstance(tool.get("function"), dict) and isinstance(tool["function"].get("name"), str):
            name = tool["function"]["name"]
    return (name, repr(_sort_keys_recursive(tool)))


def _is_volatile(text: str) -> bool:
    return bool(VOLATILE_TIMESTAMP_RE.search(text) or VOLATILE_ID_RE.search(text))


def _strip_volatile_from_text(text: str) -> Tuple[str, List[str]]:
    """Remove volatile timestamp/ID lines or sentences and return (clean_text, hoisted)."""
    if not text or not _is_volatile(text):
        return text, []

    kept_lines: List[str] = []
    hoisted: List[str] = []
    for line in text.splitlines():
        if not _is_volatile(line):
            kept_lines.append(line)
            continue
        stripped = line.strip()
        if len(stripped) <= 180 or ":" in stripped[:40]:
            if stripped:
                hoisted.append(stripped)
            continue
        # Long paragraph: extract only volatile sentences
        sentences = _SENTENCE_SPLIT_RE.split(line)
        kept_sents: List[str] = []
        for sent in sentences:
            if _is_volatile(sent):
                if sent.strip():
                    hoisted.append(sent.strip())
            else:
                kept_sents.append(sent)
        if kept_sents:
            kept_lines.append(" ".join(kept_sents))

    cleaned = "\n".join(kept_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, hoisted


def _append_volatile_to_last_user(
    payload: Dict[str, Any], provider: str, hoisted: List[str]
) -> None:
    if not hoisted:
        return
    note = "[Volatile Context]\n" + "\n".join(hoisted)

    if provider == "openai_responses":
        inp = payload.get("input")
        if isinstance(inp, str):
            payload["input"] = f"{inp}\n\n{note}" if inp else note
            return
        if isinstance(inp, list):
            for item in reversed(inp):
                if isinstance(item, dict) and item.get("role") == "user":
                    _append_to_message_content(item, note)
                    return
            inp.append({"role": "user", "content": note})
            return

    messages = payload.get("messages")
    if not isinstance(messages, list):
        payload["messages"] = [{"role": "user", "content": note}]
        return
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            _append_to_message_content(msg, note)
            return
    messages.append({"role": "user", "content": note})


def _append_to_message_content(msg: Dict[str, Any], note: str) -> None:
    content = msg.get("content")
    if isinstance(content, str):
        msg["content"] = f"{content}\n\n{note}" if content else note
    elif isinstance(content, list):
        msg["content"] = [*content, {"type": "text", "text": note}]
    elif content is None:
        msg["content"] = note


def _hoist_volatile_system(payload: Dict[str, Any], provider: str) -> List[str]:
    hoisted: List[str] = []

    if provider == "anthropic" and "system" in payload:
        sys_val = payload["system"]
        if isinstance(sys_val, str):
            cleaned, found = _strip_volatile_from_text(sys_val)
            if found:
                payload["system"] = cleaned
                hoisted.extend(found)
        elif isinstance(sys_val, list):
            new_blocks = []
            for block in sys_val:
                if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                    cleaned, found = _strip_volatile_from_text(block["text"])
                    hoisted.extend(found)
                    if cleaned or not found:
                        updated = dict(block)
                        updated["text"] = cleaned
                        new_blocks.append(updated)
                else:
                    new_blocks.append(block)
            payload["system"] = new_blocks

    if provider == "openai_responses" and isinstance(payload.get("instructions"), str):
        cleaned, found = _strip_volatile_from_text(payload["instructions"])
        if found:
            payload["instructions"] = cleaned
            hoisted.extend(found)

    container_key = "input" if provider == "openai_responses" else "messages"
    items = payload.get(container_key)
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                break
            if item.get("role") not in ("system", "developer"):
                break
            content = item.get("content")
            if isinstance(content, str):
                cleaned, found = _strip_volatile_from_text(content)
                if found:
                    item["content"] = cleaned
                    hoisted.extend(found)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        cleaned, found = _strip_volatile_from_text(block["text"])
                        if found:
                            block["text"] = cleaned
                            hoisted.extend(found)

    if hoisted:
        _append_volatile_to_last_user(payload, provider, hoisted)
    return hoisted


_ANTHROPIC_MAX_BREAKPOINTS = 4


def _count_cache_control(obj: Any) -> int:
    if isinstance(obj, dict):
        count = 1 if "cache_control" in obj else 0
        return count + sum(_count_cache_control(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_cache_control(item) for item in obj)
    return 0


def _stamp_anthropic_blocks(blocks: List[Any]) -> bool:
    for block in reversed(blocks):
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype in ("thinking", "redacted_thinking"):
            continue
        if btype == "text" and not block.get("text"):
            continue
        if "cache_control" in block:
            return False
        block["cache_control"] = {"type": "ephemeral"}
        return True
    return False


def _ensure_anthropic_cache_control(payload: Dict[str, Any]) -> bool:
    used = sum(
        _count_cache_control(payload.get(k))
        for k in ("system", "tools", "messages")
    )
    if used >= _ANTHROPIC_MAX_BREAKPOINTS:
        return False

    applied = False
    sys_val = payload.get("system")
    if isinstance(sys_val, str) and sys_val:
        payload["system"] = [
            {"type": "text", "text": sys_val, "cache_control": {"type": "ephemeral"}}
        ]
        applied = True
        used += 1
    elif isinstance(sys_val, list) and sys_val:
        has_sys_cc = any(isinstance(b, dict) and "cache_control" in b for b in sys_val)
        if not has_sys_cc and _stamp_anthropic_blocks(sys_val):
            applied = True
            used += 1

    tools = payload.get("tools")
    if used < _ANTHROPIC_MAX_BREAKPOINTS and isinstance(tools, list) and tools and isinstance(tools[-1], dict):
        has_tool_cc = any(isinstance(t, dict) and "cache_control" in t for t in tools)
        if not has_tool_cc:
            tools[-1]["cache_control"] = {"type": "ephemeral"}
            applied = True
    return applied


def _canonicalize_json_string(raw_str: str) -> str:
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
        _sort_keys_recursive(parsed),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _canonicalize_history_item(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    out = dict(item)
    role = out.get("role")
    if role == "tool" and isinstance(out.get("content"), str):
        out["content"] = _canonicalize_json_string(out["content"])
    elif role == "tool" and isinstance(out.get("content"), (dict, list)):
        out["content"] = _sort_keys_recursive(out["content"])

    if out.get("type") == "function_call" and isinstance(out.get("arguments"), str):
        out["arguments"] = _canonicalize_json_string(out["arguments"])
    if out.get("type") == "function_call_output":
        val = out.get("output")
        if isinstance(val, str):
            out["output"] = _canonicalize_json_string(val)
        elif isinstance(val, (dict, list)):
            out["output"] = _sort_keys_recursive(val)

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
                        fn_copy["arguments"] = _canonicalize_json_string(fn_copy["arguments"])
                    tc_copy["function"] = _sort_keys_recursive(fn_copy)
                new_calls.append(_sort_keys_recursive(tc_copy))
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
                    b_copy["input"] = _sort_keys_recursive(b_copy["input"])
                elif b_type == "tool_result":
                    res_val = b_copy.get("content")
                    if isinstance(res_val, str):
                        b_copy["content"] = _canonicalize_json_string(res_val)
                    elif isinstance(res_val, (dict, list)):
                        b_copy["content"] = _sort_keys_recursive(res_val)
                new_blocks.append(b_copy)
            else:
                new_blocks.append(block)
        out["content"] = new_blocks
    return out


def _canonicalize_history_json(payload: Dict[str, Any], provider: str) -> bool:
    key = "input" if provider == "openai_responses" else "messages"
    items = payload.get(key)
    if not isinstance(items, list):
        return False
    updated = [_canonicalize_history_item(item) for item in items]
    if json.dumps(updated, ensure_ascii=False) != json.dumps(items, ensure_ascii=False):
        payload[key] = updated
        return True
    return False


def stabilize_request(
    payload: Dict[str, Any],
    *,
    provider: str = "auto",
    add_cache_control: bool = False,
    hoist_volatile: bool = True,
    sort_history_json: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Return a deep-copied, cache-stabilized request payload and list of changes."""
    fixed = copy.deepcopy(payload)
    resolved_provider = detect_provider(fixed) if provider == "auto" else provider
    changes: List[Dict[str, Any]] = []

    tools = fixed.get("tools")
    if isinstance(tools, list) and tools:
        sorted_tools = [_sort_keys_recursive(t) for t in sorted(tools, key=_tool_sort_key)]
        if json.dumps(sorted_tools, ensure_ascii=False) != json.dumps(tools, ensure_ascii=False):
            fixed["tools"] = sorted_tools
            changes.append(
                {
                    "action": "canonicalize_tools",
                    "detail": f"Sorted {len(sorted_tools)} tools by name and canonicalized JSON keys.",
                }
            )

    if hoist_volatile:
        hoisted = _hoist_volatile_system(fixed, resolved_provider)
        if hoisted:
            changes.append(
                {
                    "action": "hoist_volatile_context",
                    "count": len(hoisted),
                    "items": hoisted,
                    "detail": "Moved dynamic timestamp/ID lines from system prefix to trailing user context.",
                }
            )

    if sort_history_json and _canonicalize_history_json(fixed, resolved_provider):
        changes.append(
            {
                "action": "canonicalize_history_json",
                "detail": "Sorted JSON keys inside tool-call inputs, arguments, and tool outputs.",
            }
        )

    view = extract_request_view(fixed)
    should_add_cc = add_cache_control or (
        resolved_provider == "anthropic"
        and view.static_prefix_chars >= 4000
        and not view.has_anthropic_cache_control
    )
    if should_add_cc and resolved_provider == "anthropic":
        if _ensure_anthropic_cache_control(fixed):
            changes.append(
                {
                    "action": "add_anthropic_cache_control",
                    "detail": "Added ephemeral cache_control breakpoint on static system/tools prefix.",
                }
            )

    return fixed, changes


def fix_trace(
    records: Sequence[Dict[str, Any]],
    *,
    provider: str = "auto",
    add_cache_control: bool = False,
    hoist_volatile: bool = True,
    sort_history_json: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stabilize every request in a trace and return (fixed_records, summary)."""
    fixed_records: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        new_rec = copy.deepcopy(rec)
        if isinstance(new_rec.get("request"), dict):
            fixed_req, changes = stabilize_request(
                new_rec["request"],
                provider=provider,
                add_cache_control=add_cache_control,
                hoist_volatile=hoist_volatile,
                sort_history_json=sort_history_json,
            )
            new_rec["request"] = fixed_req
        else:
            fixed_req, changes = stabilize_request(
                new_rec,
                provider=provider,
                add_cache_control=add_cache_control,
                hoist_volatile=hoist_volatile,
                sort_history_json=sort_history_json,
            )
            new_rec = fixed_req
        fixed_records.append(new_rec)
        if changes:
            summaries.append({"index": idx, "changes": changes})
    return fixed_records, summaries


def simulate_prefix_cache_usage(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Simulate real prefix-cache hits from byte-exact LCP across consecutive session turns."""
    simulated: List[Dict[str, Any]] = []
    prev_views: Dict[str, Any] = {}

    for idx, rec in enumerate(records):
        new_rec = copy.deepcopy(rec)
        session_id, payload, _ = unwrap_record(new_rec, idx)
        view = extract_request_view(payload)
        prev = prev_views.get(session_id)

        full_text = "\n".join(
            part for part in (view.system_text, view.tools_text, *view.all_messages) if part
        )
        total_tokens = estimate_tokens(full_text)
        cached_tokens = 0
        cache_write_tokens = 0

        if prev is None:
            if view.provider == "anthropic" and view.has_anthropic_cache_control:
                static_tok = estimate_tokens(
                    "\n".join(p for p in (view.system_text, view.tools_text) if p)
                )
                cache_write_tokens = min(total_tokens, static_tok)
        else:
            can_hit = view.provider != "anthropic" or view.has_anthropic_cache_control
            if can_hit:
                matched_parts: List[str] = []
                if prev.system_text == view.system_text:
                    if view.system_text:
                        matched_parts.append(view.system_text)
                    if prev.tools_text == view.tools_text:
                        if view.tools_text:
                            matched_parts.append(view.tools_text)
                        for p_msg, c_msg in zip(prev.all_messages, view.history_items):
                            if p_msg == c_msg:
                                matched_parts.append(c_msg)
                            else:
                                break
                cached_tokens = min(total_tokens, estimate_tokens("\n".join(matched_parts)))

        if view.provider == "anthropic":
            usage_obj = {
                "input_tokens": max(0, total_tokens - cached_tokens - cache_write_tokens),
                "cache_read_input_tokens": cached_tokens,
                "cache_creation_input_tokens": cache_write_tokens,
            }
        else:
            usage_obj = {
                "prompt_tokens": total_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            }

        if isinstance(new_rec.get("response"), dict):
            new_rec["response"]["usage"] = usage_obj
        else:
            new_rec["usage"] = usage_obj
        simulated.append(new_rec)
        prev_views[session_id] = view

    return simulated


def verify_fix(
    before_records: Sequence[Dict[str, Any]],
    after_records: Sequence[Dict[str, Any]],
) -> Tuple[AuditReport, AuditReport]:
    """Audit raw trace vs simulated post-fix trace."""
    before_report = audit_records(before_records)
    simulated_after = simulate_prefix_cache_usage(after_records)
    after_report = audit_records(simulated_after)
    return before_report, after_report
