"""Cache-regression alert policies and Slack/Feishu/generic webhook delivery."""
from __future__ import annotations

from dataclasses import dataclass
import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit
import urllib.error
import urllib.request

from .audit import AuditReport

VALID_WEBHOOK_PROVIDERS = ("auto", "slack", "feishu", "generic")


@dataclass(frozen=True)
class AlertPolicy:
    """Thresholds controlling when a prompt-cache audit triggers an alert."""

    min_hit_rate: Optional[float] = 0.70
    min_wasted_usd: float = 0.0
    alert_on_breaks: bool = True
    min_requests: int = 1
    cooldown_seconds: float = 0.0


@dataclass(frozen=True)
class AlertEvent:
    """Evaluated cache-regression alert outcome and underlying audit report."""

    triggered: bool
    reasons: Tuple[str, ...]
    report: AuditReport
    project: str = "kvbytepack"

    def first_diff_summary(self) -> Optional[str]:
        for finding in self.report.findings:
            if finding.breaks:
                brk = finding.breaks[0]
                return (
                    f"[{finding.session_id} turn {finding.turn_index}] "
                    f"{brk.code} in {brk.segment} @ offset {brk.offset}"
                )
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "triggered": self.triggered,
            "project": self.project,
            "reasons": list(self.reasons),
            "metrics": {
                "total_requests": self.report.total_requests,
                "total_sessions": self.report.total_sessions,
                "observed_hit_rate": round(self.report.observed_hit_rate, 6),
                "achievable_hit_rate": round(self.report.achievable_hit_rate, 6),
                "wasted_usd": round(self.report.wasted_usd, 6),
                "projected_monthly_waste_usd": round(self.report.projected_monthly_waste_usd, 2),
            },
            "break_counts": dict(self.report.break_counts),
            "first_diff": self.first_diff_summary(),
        }


def evaluate_policy(
    report: AuditReport,
    policy: Optional[AlertPolicy] = None,
    *,
    project: str = "kvbytepack",
) -> AlertEvent:
    """Evaluate an AuditReport against AlertPolicy and return an AlertEvent."""
    active = policy or AlertPolicy()
    if report.total_requests < active.min_requests:
        return AlertEvent(False, (), report, project=project)

    reasons: List[str] = []
    if active.alert_on_breaks and report.break_counts:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(report.break_counts.items()))
        reasons.append(f"Detected prefix breaks: {summary}")
    if active.min_hit_rate is not None and report.observed_hit_rate < active.min_hit_rate:
        reasons.append(
            f"Observed hit rate {report.observed_hit_rate * 100:.1f}% < target {active.min_hit_rate * 100:.1f}%"
        )
    if active.min_wasted_usd > 0.0 and report.wasted_usd > active.min_wasted_usd:
        reasons.append(
            f"Wasted ${report.wasted_usd:.4f} exceeded threshold ${active.min_wasted_usd:.4f}"
        )

    return AlertEvent(bool(reasons), tuple(reasons), report, project=project)


def detect_webhook_provider(webhook_url: str) -> str:
    """Infer webhook payload format ('slack', 'feishu', or 'generic') from URL."""
    host = urlsplit(webhook_url).netloc.lower()
    if "hooks.slack.com" in host or "slack.com" in host:
        return "slack"
    if "open.feishu.cn" in host or "open.larksuite.com" in host:
        return "feishu"
    return "generic"


def format_slack_payload(event: AlertEvent) -> Dict[str, Any]:
    """Build a Slack Block Kit webhook payload."""
    rep = event.report
    headline = f"[KVBytePack] Cache regression in {event.project}"
    fields = [
        {"type": "mrkdwn", "text": f"*Observed Hit Rate*\n{rep.observed_hit_rate * 100:.2f}%"},
        {"type": "mrkdwn", "text": f"*Achievable Hit Rate*\n{rep.achievable_hit_rate * 100:.2f}%"},
        {"type": "mrkdwn", "text": f"*Trace Waste*\n${rep.wasted_usd:.4f}"},
        {"type": "mrkdwn", "text": f"*Projected Monthly Waste*\n${rep.projected_monthly_waste_usd:.2f}"},
    ]
    details = "\n".join(f"- {r}" for r in event.reasons) if event.reasons else "No regressions."
    first_diff = event.first_diff_summary()
    if first_diff:
        details += f"\n- First diff: `{first_diff}`"

    return {
        "text": f"{headline}: {', '.join(event.reasons) or 'ok'}",
        "blocks": [
            {"type": "header", "text": {"type": "plain_text", "text": headline}},
            {"type": "section", "fields": fields},
            {"type": "section", "text": {"type": "mrkdwn", "text": details}},
        ],
    }


def format_feishu_payload(event: AlertEvent) -> Dict[str, Any]:
    """Build a Feishu / Lark interactive card webhook payload."""
    rep = event.report
    lines = [
        f"**Observed hit rate:** {rep.observed_hit_rate * 100:.2f}% (achievable {rep.achievable_hit_rate * 100:.2f}%)",
        f"**Trace waste:** ${rep.wasted_usd:.4f} | **Projected monthly waste:** ${rep.projected_monthly_waste_usd:.2f}",
    ]
    for reason in event.reasons:
        lines.append(f"- {reason}")
    first_diff = event.first_diff_summary()
    if first_diff:
        lines.append(f"- First diff: `{first_diff}`")

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "template": "red" if event.triggered else "green",
                "title": {"tag": "plain_text", "content": f"KVBytePack Cache Alert: {event.project}"},
            },
            "elements": [
                {"tag": "markdown", "content": "\n".join(lines)},
            ],
        },
    }


def format_generic_payload(event: AlertEvent) -> Dict[str, Any]:
    """Build a structured JSON webhook payload for custom HTTP endpoints."""
    data = event.to_dict()
    data["event"] = "kvbytepack.cache_regression"
    return data


def build_webhook_payload(event: AlertEvent, webhook_url: str, *, provider: str = "auto") -> Dict[str, Any]:
    if provider not in VALID_WEBHOOK_PROVIDERS:
        raise ValueError(
            f"Unsupported webhook provider '{provider}'. Choose from: {', '.join(VALID_WEBHOOK_PROVIDERS)}"
        )
    resolved = detect_webhook_provider(webhook_url) if provider == "auto" else provider
    if resolved == "slack":
        return format_slack_payload(event)
    if resolved == "feishu":
        return format_feishu_payload(event)
    return format_generic_payload(event)


def send_webhook_alert(
    webhook_url: str,
    event: AlertEvent,
    *,
    provider: str = "auto",
    timeout: float = 10.0,
) -> int:
    """POST an AlertEvent JSON payload to Slack, Feishu, or a generic HTTP webhook."""
    parsed = urlsplit(webhook_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("webhook_url must be a valid http:// or https:// URL")

    payload = build_webhook_payload(event, webhook_url, provider=provider)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status)


class AlertNotifier:
    """Thread-safe cooldown-aware dispatcher that posts webhook alerts on regressions."""

    def __init__(
        self,
        webhook_url: str,
        *,
        policy: Optional[AlertPolicy] = None,
        provider: str = "auto",
        project: str = "kvbytepack",
        timeout: float = 10.0,
        raise_on_error: bool = False,
    ) -> None:
        parsed = urlsplit(webhook_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("webhook_url must be a valid http:// or https:// URL")
        self.webhook_url = webhook_url
        self.policy = policy or AlertPolicy()
        self.provider = provider
        self.project = project
        self.timeout = timeout
        self.raise_on_error = raise_on_error
        self._lock = threading.Lock()
        self._last_sent_at: Optional[float] = None

    def notify_if_needed(
        self, report: AuditReport, *, now: Optional[float] = None
    ) -> Optional[AlertEvent]:
        event = evaluate_policy(report, self.policy, project=self.project)
        if not event.triggered:
            return None

        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if (
                self._last_sent_at is not None
                and self.policy.cooldown_seconds > 0.0
                and (ts - self._last_sent_at) < self.policy.cooldown_seconds
            ):
                return None
            self._last_sent_at = ts

        try:
            send_webhook_alert(
                self.webhook_url,
                event,
                provider=self.provider,
                timeout=self.timeout,
            )
        except (OSError, urllib.error.URLError):
            if self.raise_on_error:
                raise
            return None
        return event


__all__ = [
    "AlertEvent",
    "AlertNotifier",
    "AlertPolicy",
    "VALID_WEBHOOK_PROVIDERS",
    "build_webhook_payload",
    "detect_webhook_provider",
    "evaluate_policy",
    "format_feishu_payload",
    "format_generic_payload",
    "format_slack_payload",
    "send_webhook_alert",
]
