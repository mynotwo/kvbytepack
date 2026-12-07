"""Report formatting helpers for KVBytePack audit output."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Dict

if TYPE_CHECKING:
    from .audit import AuditReport

BREAK_DESCRIPTIONS: Dict[str, str] = {
    "DYNAMIC_TIMESTAMP_IN_PREFIX": "Changing timestamp or date text inside the system/tool prefix",
    "VOLATILE_ID_IN_PREFIX": "Changing request/trace/UUID identifier inside the prefix",
    "UNSTABLE_TOOL_ORDER": "Identical tools emitted in a different order across turns",
    "UNSTABLE_JSON_KEY_ORDER": "Identical tool/JSON schema or history payload serialized with different key ordering",
    "UNSTABLE_CONTENT_BLOCK_SHAPE": "Same message text switched between plain string and single-text-block array across turns",
    "MUTATED_HISTORY_PREFIX": "Earlier conversation messages were edited or truncated instead of appended",
    "MISSING_ANTHROPIC_CACHE_CONTROL": "Anthropic prefix >= 4,000 chars has no cache_control breakpoint",
}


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
