"""Prompt-cache and KV-prefix audit engine for LLM request traces."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .pricing import ModelPricing, calculate_input_cost_usd, estimate_tokens, resolve_pricing

VOLATILE_TIMESTAMP_RE = re.compile(
    r"(?:"
    r"\b20\d{2}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
    r"|\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),?\s+\d{1,2}\s+"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+20\d{2}"
    r"(?:\s+\d{2}:\d{2}:\d{2}(?:\s+[A-Z]{2,5})?)?\b"
    r"|(?i:\b(?:current\s+(?:time|date|datetime|timestamp)|today\s+is|generated\s+at)\b)"
    r"|\b1[6-9]\d{8}(?:\d{3})?\b"
    r")"
)

VOLATILE_ID_RE = re.compile(
    r"(?:"
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
    r"|\b(?:req|trace|span|run|call|session|turn|msg|inv|request)_[A-Za-z0-9_-]{6,}\b"
    r"|\b[0-9a-fA-F]{16,}\b"
    r")"
)

BREAK_DESCRIPTIONS: Dict[str, str] = {
    "DYNAMIC_TIMESTAMP_IN_PREFIX": "Changing timestamp or date text inside the system/tool prefix",
    "VOLATILE_ID_IN_PREFIX": "Changing request/trace/UUID identifier inside the prefix",
    "UNSTABLE_TOOL_ORDER": "Identical tools emitted in a different order across turns",
    "UNSTABLE_JSON_KEY_ORDER": "Identical tool/JSON schema serialized with different key ordering",
    "MUTATED_HISTORY_PREFIX": "Earlier conversation messages were edited or truncated instead of appended",
    "MISSING_ANTHROPIC_CACHE_CONTROL": "Anthropic prefix >= 4,000 chars has no cache_control breakpoint",
}


@dataclass(frozen=True)
class PrefixBreak:
    """One detected cache invalidation cause at a specific turn."""

    code: str
    segment: str
    offset: int
    before_excerpt: str
    after_excerpt: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TurnFinding:
    """Audit metrics and detected breaks for one request turn."""

    session_id: str
    turn_index: int
    model: str
    provider: str
    input_tokens: int
    observed_cached_tokens: int
    achievable_cached_tokens: int
    usage_estimated: bool
    observed_cost_usd: float
    optimized_cost_usd: float
    wasted_usd: float
    breaks: Tuple[PrefixBreak, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["breaks"] = [b.to_dict() for b in self.breaks]
        return data


@dataclass(frozen=True)
class AuditReport:
    """Aggregated cache-efficiency report across all sessions and turns."""

    total_requests: int
    total_sessions: int
    total_input_tokens: int
    observed_cached_tokens: int
    achievable_cached_tokens: int
    observed_hit_rate: float
    achievable_hit_rate: float
    observed_cost_usd: float
    optimized_cost_usd: float
    wasted_usd: float
    projected_monthly_waste_usd: float
    projection_basis: str
    break_counts: Dict[str, int]
    findings: Tuple[TurnFinding, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            **{k: getattr(self, k) for k in ("total_requests", "total_sessions", "total_input_tokens", "observed_cached_tokens", "achievable_cached_tokens", "projection_basis")},
            "observed_hit_rate": round(self.observed_hit_rate, 6),
            "achievable_hit_rate": round(self.achievable_hit_rate, 6),
            "observed_cost_usd": round(self.observed_cost_usd, 6),
            "optimized_cost_usd": round(self.optimized_cost_usd, 6),
            "wasted_usd": round(self.wasted_usd, 6),
            "projected_monthly_waste_usd": round(self.projected_monthly_waste_usd, 4),
            "break_counts": dict(self.break_counts),
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class RequestView:
    """Normalized structural view of an LLM request payload."""

    provider: str
    model: str
    system_text: str
    tools_raw_list: List[Any]
    tools_text: str
    history_items: List[str]
    current_turn_text: str
    all_messages: List[str]
    has_anthropic_cache_control: bool
    static_prefix_chars: int


def load_trace(path: str | Path) -> List[Dict[str, Any]]:
    """Load JSONL or JSON array trace records from disk."""
    raw = Path(path).read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError("JSON trace root must be a list of objects")
        return [item for item in parsed if isinstance(item, dict)]
    records: List[Dict[str, Any]] = []
    for lineno, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"Line {lineno} in trace is not a JSON object")
        records.append(obj)
    return records


def unwrap_record(record: Dict[str, Any], index: int) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Extract (session_id, request_payload, usage_dict) from a trace record."""
    payload = record["request"] if isinstance(record.get("request"), dict) else record
    session_id = str(
        record.get("session_id") or payload.get("session_id") or record.get("conversation_id") or "default"
    )
    usage: Dict[str, Any] = {}
    if isinstance(record.get("usage"), dict):
        usage = record["usage"]
    elif isinstance(record.get("response"), dict) and isinstance(record["response"].get("usage"), dict):
        usage = record["response"]["usage"]
    return session_id or f"session-{index}", payload, usage


def detect_provider(payload: Dict[str, Any]) -> str:
    """Infer API dialect ('anthropic', 'openai_responses', or 'openai_chat')."""
    if "system" in payload:
        return "anthropic"
    tools = payload.get("tools") or []
    if isinstance(tools, list) and any(isinstance(t, dict) and "input_schema" in t for t in tools):
        return "anthropic"
    if "input" in payload and "messages" not in payload:
        return "openai_responses"
    model = str(payload.get("model") or "").lower()
    if "claude" in model and "messages" in payload and "instructions" not in payload:
        for msg in payload.get("messages") or []:
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, list) and any(
                isinstance(b, dict) and ("cache_control" in b or b.get("type") in ("tool_use", "tool_result"))
                for b in content
            ):
                return "anthropic"
    return "openai_chat"


def _serialize_raw(value: Any) -> str:
    """Serialize preserving exact dict key order so key-order instabilities remain visible."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _has_cache_control(obj: Any) -> bool:
    if isinstance(obj, dict):
        return "cache_control" in obj or any(_has_cache_control(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_cache_control(item) for item in obj)
    return False


def _split_leading_system(items: Sequence[Any], system_parts: List[str], non_system: List[str]) -> None:
    seen_non_sys = False
    for item in items:
        role = item.get("role") if isinstance(item, dict) else None
        if not seen_non_sys and role in ("system", "developer"):
            system_parts.append(_serialize_raw(item))
        else:
            seen_non_sys = True
            non_system.append(_serialize_raw(item))


def extract_request_view(payload: Dict[str, Any]) -> RequestView:
    """Extract normalized prefix segments from an OpenAI or Anthropic request."""
    provider = detect_provider(payload)
    model = str(payload.get("model") or "")
    system_parts: List[str] = []
    non_system: List[str] = []

    if provider == "anthropic":
        if payload.get("system") is not None:
            system_parts.append(_serialize_raw(payload["system"]))
        for msg in payload.get("messages") or []:
            non_system.append(_serialize_raw(msg))
    elif provider == "openai_responses":
        if payload.get("instructions") is not None:
            system_parts.append(_serialize_raw(payload["instructions"]))
        inp = payload.get("input")
        if isinstance(inp, list):
            _split_leading_system(inp, system_parts, non_system)
        elif inp is not None:
            non_system.append(_serialize_raw(inp))
    else:
        _split_leading_system(payload.get("messages") or [], system_parts, non_system)

    tools_raw = payload.get("tools")
    tools_list = list(tools_raw) if isinstance(tools_raw, list) else []
    tools_text = _serialize_raw(tools_list) if tools_list else ""
    system_text = "\n".join(system_parts)
    has_cc = any(_has_cache_control(x) for x in (payload.get("system"), tools_list, payload.get("messages")))

    return RequestView(
        provider=provider,
        model=model,
        system_text=system_text,
        tools_raw_list=tools_list,
        tools_text=tools_text,
        history_items=non_system[:-1] if len(non_system) > 1 else [],
        current_turn_text=non_system[-1] if non_system else "",
        all_messages=non_system,
        has_anthropic_cache_control=has_cc,
        static_prefix_chars=len(system_text) + len(tools_text),
    )


def _tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        if isinstance(tool.get("name"), str):
            return tool["name"]
        fn = tool.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return fn["name"]
    return _serialize_raw(tool)


def _lcp_offset(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    for idx in range(limit):
        if a[idx] != b[idx]:
            return idx
    return limit


def _excerpt(text: str, offset: int, radius: int = 36) -> str:
    start, end = max(0, offset - 12), min(len(text), offset + radius)
    snippet = text[start:end].replace("\n", "\\n")
    return ("..." if start > 0 else "") + snippet + ("..." if end < len(text) else "")


def _extract_usage_tokens(view: RequestView, usage: Dict[str, Any], provider: str) -> Tuple[int, int, int, bool]:
    """Return (total_input_tokens, cached_read_tokens, cache_write_tokens, estimated)."""
    if usage:
        if provider == "anthropic" and "input_tokens" in usage:
            uncached = int(usage.get("input_tokens") or 0)
            cached = int(usage.get("cache_read_input_tokens") or 0)
            write = int(usage.get("cache_creation_input_tokens") or 0)
            return uncached + cached + write, cached, write, False
        if "prompt_tokens" in usage:
            total = int(usage.get("prompt_tokens") or 0)
            details = usage.get("prompt_tokens_details") or {}
            return total, int(details.get("cached_tokens") or usage.get("cached_tokens") or 0), 0, False
        if "input_tokens" in usage:
            total = int(usage.get("input_tokens") or 0)
            details = usage.get("input_tokens_details") or {}
            return total, int(details.get("cached_tokens") or usage.get("cached_tokens") or 0), 0, False
    full_text = "\n".join(p for p in (view.system_text, view.tools_text, *view.all_messages) if p)
    return estimate_tokens(full_text), 0, 0, True


def _strip_kvbp_volatile_suffix(serialized_msg: str) -> str:
    marker = "\\n\\n[Volatile Context]\\n"
    if marker in serialized_msg:
        idx = serialized_msg.find(marker)
        tail_quote = serialized_msg.rfind('"')
        if tail_quote > idx:
            return serialized_msg[:idx] + serialized_msg[tail_quote:]
    plain_marker = "\n\n[Volatile Context]\n"
    return serialized_msg.split(plain_marker, 1)[0] if plain_marker in serialized_msg else serialized_msg


def _classify_volatile_text(win_a: str, win_b: str) -> List[str]:
    codes: List[str] = []
    if VOLATILE_TIMESTAMP_RE.search(win_a) or VOLATILE_TIMESTAMP_RE.search(win_b):
        codes.append("DYNAMIC_TIMESTAMP_IN_PREFIX")
    if VOLATILE_ID_RE.search(win_a) or VOLATILE_ID_RE.search(win_b):
        codes.append("VOLATILE_ID_IN_PREFIX")
    return codes


def _detect_breaks_for_turn(prev: Optional[RequestView], curr: RequestView) -> List[PrefixBreak]:
    breaks: List[PrefixBreak] = []
    if curr.provider == "anthropic" and curr.static_prefix_chars >= 4000 and not curr.has_anthropic_cache_control:
        breaks.append(PrefixBreak(
            "MISSING_ANTHROPIC_CACHE_CONTROL", "system/tools", 0, "",
            f"static_prefix_chars={curr.static_prefix_chars}",
            "Anthropic requires explicit cache_control breakpoints for prefixes >= 4,000 chars.",
        ))
    if prev is None:
        return breaks

    if prev.system_text != curr.system_text:
        off = _lcp_offset(prev.system_text, curr.system_text)
        w_a = prev.system_text[max(0, off - 24):off + 96]
        w_b = curr.system_text[max(0, off - 24):off + 96]
        b_ex, a_ex = _excerpt(prev.system_text, off), _excerpt(curr.system_text, off)
        vcodes = _classify_volatile_text(w_a, w_b) or ["MUTATED_HISTORY_PREFIX"]
        for code in vcodes:
            breaks.append(PrefixBreak(code, "system", off, b_ex, a_ex, BREAK_DESCRIPTIONS[code]))

    if prev.tools_text != curr.tools_text and (prev.tools_raw_list or curr.tools_raw_list):
        prev_names = [_tool_name(t) for t in prev.tools_raw_list]
        curr_names = [_tool_name(t) for t in curr.tools_raw_list]
        off = _lcp_offset(prev.tools_text, curr.tools_text)
        b_ex, a_ex = _excerpt(prev.tools_text, off), _excerpt(curr.tools_text, off)
        if len(prev_names) > 1 and len(prev_names) == len(curr_names) and sorted(prev_names) == sorted(curr_names) and prev_names != curr_names:
            breaks.append(PrefixBreak("UNSTABLE_TOOL_ORDER", "tools", off, b_ex, a_ex, BREAK_DESCRIPTIONS["UNSTABLE_TOOL_ORDER"]))
        elif json.dumps(sorted(prev.tools_raw_list, key=_tool_name), sort_keys=True) == json.dumps(sorted(curr.tools_raw_list, key=_tool_name), sort_keys=True):
            breaks.append(PrefixBreak("UNSTABLE_JSON_KEY_ORDER", "tools", off, b_ex, a_ex, BREAK_DESCRIPTIONS["UNSTABLE_JSON_KEY_ORDER"]))
        else:
            for code in _classify_volatile_text(prev.tools_text[max(0, off - 24):off + 96], curr.tools_text[max(0, off - 24):off + 96]):
                breaks.append(PrefixBreak(code, "tools", off, b_ex, a_ex, BREAK_DESCRIPTIONS[code]))

    prev_convo, curr_history = prev.all_messages, curr.history_items
    if prev_convo:
        if len(curr_history) < len(prev_convo):
            breaks.append(PrefixBreak(
                "MUTATED_HISTORY_PREFIX", "history", 0,
                f"prev_turns={len(prev_convo)}", f"curr_history={len(curr_history)}",
                BREAK_DESCRIPTIONS["MUTATED_HISTORY_PREFIX"],
            ))
        else:
            for idx, prev_msg in enumerate(prev_convo):
                if curr_history[idx] != prev_msg and _strip_kvbp_volatile_suffix(prev_msg) != _strip_kvbp_volatile_suffix(curr_history[idx]):
                    off = _lcp_offset(prev_msg, curr_history[idx])
                    win = curr_history[idx][max(0, off - 24):off + 96]
                    code = (_classify_volatile_text("", win) or ["MUTATED_HISTORY_PREFIX"])[0]
                    breaks.append(PrefixBreak(code, f"history[{idx}]", off, _excerpt(prev_msg, off), _excerpt(curr_history[idx], off), BREAK_DESCRIPTIONS[code]))
                    break

    return breaks


def _achievable_prefix_tokens(
    prev: Optional[RequestView], curr: RequestView, total_input_tokens: int, observed_cached: int
) -> int:
    if prev is None:
        return min(total_input_tokens, observed_cached)
    prefix_parts = [p for p in (curr.system_text, curr.tools_text) if p]
    reusable_count = min(len(prev.all_messages), len(curr.history_items))
    prefix_parts.extend(curr.history_items[:reusable_count])
    return min(total_input_tokens, max(observed_cached, estimate_tokens("\n".join(prefix_parts))))


def audit_records(records: Sequence[Dict[str, Any]], daily_requests: Optional[int] = None) -> AuditReport:
    """Audit a sequence of LLM trace records for cache invalidation and cost waste."""
    prev_by_session: Dict[str, RequestView] = {}
    turn_counter: Dict[str, int] = Counter()
    break_counts: Dict[str, int] = Counter()
    findings: List[TurnFinding] = []
    total_input = total_obs_cached = total_ach_cached = 0
    total_obs_cost = total_opt_cost = 0.0

    for idx, rec in enumerate(records):
        session_id, payload, usage = unwrap_record(rec, idx)
        view = extract_request_view(payload)
        turn_idx = turn_counter[session_id]
        turn_counter[session_id] += 1
        prev_view = prev_by_session.get(session_id)

        pricing: ModelPricing = resolve_pricing(view.model)
        in_tok, obs_cached, obs_write, estimated = _extract_usage_tokens(view, usage, view.provider)
        breaks = _detect_breaks_for_turn(prev_view, view)
        for b in breaks:
            break_counts[b.code] += 1

        ach_cached = _achievable_prefix_tokens(prev_view, view, in_tok, obs_cached)
        obs_cost = calculate_input_cost_usd(max(0, in_tok - obs_cached - obs_write), obs_cached, obs_write, pricing)

        if prev_view is None and view.provider == "anthropic":
            static_tok = min(in_tok, estimate_tokens("\n".join(p for p in (view.system_text, view.tools_text) if p)))
            opt_write = static_tok if static_tok > 0 else obs_write
            opt_read = min(max(0, in_tok - opt_write), ach_cached)
            opt_uncached = max(0, in_tok - opt_write - opt_read)
        else:
            opt_write, opt_read = 0, ach_cached
            opt_uncached = max(0, in_tok - opt_read)
        opt_cost = calculate_input_cost_usd(opt_uncached, opt_read, opt_write, pricing)
        if opt_cost > obs_cost and not breaks:
            opt_cost = obs_cost

        wasted = max(0.0, obs_cost - opt_cost)
        findings.append(TurnFinding(
            session_id, turn_idx, view.model or pricing.model, view.provider,
            in_tok, obs_cached, ach_cached, estimated, obs_cost, opt_cost, wasted, tuple(breaks),
        ))
        total_input += in_tok
        total_obs_cached += obs_cached
        total_ach_cached += ach_cached
        total_obs_cost += obs_cost
        total_opt_cost += opt_cost
        prev_by_session[session_id] = view

    n_req = len(findings)
    total_waste = max(0.0, total_obs_cost - total_opt_cost)
    if daily_requests is not None and n_req > 0:
        projected = total_waste * (daily_requests / n_req) * 30.0
        basis = f"scaled to {daily_requests} requests/day x 30 days"
    else:
        projected = total_waste * 30.0
        basis = "30x trace waste (pass --daily-requests to scale to fleet volume)"

    return AuditReport(
        n_req, len(prev_by_session), total_input, total_obs_cached, total_ach_cached,
        (total_obs_cached / total_input) if total_input else 0.0,
        (total_ach_cached / total_input) if total_input else 0.0,
        total_obs_cost, total_opt_cost, total_waste, projected, basis,
        dict(sorted(break_counts.items())), tuple(findings),
    )


def format_text(report: AuditReport) -> str:
    """Format an AuditReport as concise terminal text."""
    lines = [
        "KVBytePack Prefix & Cache Audit",
        f"Requests: {report.total_requests} across {report.total_sessions} session(s)",
        f"Input tokens: {report.total_input_tokens:,}",
        f"Observed cache hit rate:   {report.observed_hit_rate * 100:6.2f}% ({report.observed_cached_tokens:,} tokens)",
        f"Achievable cache hit rate: {report.achievable_hit_rate * 100:6.2f}% ({report.achievable_cached_tokens:,} tokens)",
        f"Observed input cost:  ${report.observed_cost_usd:.4f}",
        f"Optimized input cost: ${report.optimized_cost_usd:.4f}",
        f"Wasted in trace:      ${report.wasted_usd:.4f}",
        f"Projected monthly waste: ${report.projected_monthly_waste_usd:.2f} ({report.projection_basis})",
    ]
    if report.break_counts:
        lines.extend(["", "Detected cache breaks:"])
        for code, count in report.break_counts.items():
            lines.append(f"  - {code}: {count} ({BREAK_DESCRIPTIONS.get(code, '')})")
    samples = [(f.session_id, f.turn_index, b) for f in report.findings for b in f.breaks][:5]
    if samples:
        lines.extend(["", "First diff locations:"])
        for sess, turn, brk in samples:
            lines.append(f"  - [{sess} turn {turn}] {brk.code} in {brk.segment} @ offset {brk.offset}")
            if brk.before_excerpt or brk.after_excerpt:
                lines.append(f"      before: {brk.before_excerpt}")
                lines.append(f"      after:  {brk.after_excerpt}")
    return "\n".join(lines)


def format_markdown(report: AuditReport) -> str:
    """Format an AuditReport as Markdown suitable for PR comments."""
    lines = [
        "## KVBytePack Cache Audit",
        "",
        f"- **Requests:** {report.total_requests} ({report.total_sessions} session(s))",
        f"- **Observed cache hit rate:** {report.observed_hit_rate * 100:.2f}%",
        f"- **Achievable cache hit rate:** {report.achievable_hit_rate * 100:.2f}%",
        f"- **Trace waste:** ${report.wasted_usd:.4f} (observed ${report.observed_cost_usd:.4f} vs optimized ${report.optimized_cost_usd:.4f})",
        f"- **Projected monthly waste:** ${report.projected_monthly_waste_usd:.2f} ({report.projection_basis})",
    ]
    if report.break_counts:
        lines.extend(["", "| Break code | Count | Meaning |", "|---|---:|---|"])
        for code, count in report.break_counts.items():
            lines.append(f"| `{code}` | {count} | {BREAK_DESCRIPTIONS.get(code, '')} |")
    return "\n".join(lines)


def format_json(report: AuditReport) -> str:
    """Serialize an AuditReport as indented JSON."""
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
