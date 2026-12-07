"""Unified CLI for KVBytePack prompt-cache auditing, fixing, proxy, and KV ROI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from ._demo import build_demo_trace
from .alerts import VALID_WEBHOOK_PROVIDERS, AlertPolicy, evaluate_policy, send_webhook_alert
from .audit import audit_records, format_json, format_markdown, format_text, load_trace
from .fix import fix_trace, verify_fix
from .proxy import KVProxyServer
from .roi import calculate_roi, format_roi_json, format_roi_text, format_roi_yaml


def run_smoke() -> int:
    """Run the original CPU-only byte-exact codec smoke check."""
    from .__main__ import run_smoke_check

    run_smoke_check()
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    if args.demo:
        records = build_demo_trace()
    elif args.trace:
        records = load_trace(args.trace, fmt=args.input_format)
    else:
        raise SystemExit("Pass a trace JSON/JSONL file path or --demo.")

    report = audit_records(records, daily_requests=args.daily_requests, fmt=args.input_format)
    if args.format == "json":
        print(format_json(report))
    elif args.format == "markdown":
        print(format_markdown(report))
    else:
        print(format_text(report))

    if args.webhook_url:
        policy = AlertPolicy(
            min_hit_rate=args.fail_under_hit_rate,
            alert_on_breaks=True,
        )
        event = evaluate_policy(report, policy, project=args.project)
        if event.triggered:
            send_webhook_alert(args.webhook_url, event, provider=args.webhook_provider)

    if args.fail_on_breaks and report.break_counts:
        return 2
    if args.fail_under_hit_rate is not None and report.observed_hit_rate < args.fail_under_hit_rate:
        return 2
    return 0


def _cmd_fix(args: argparse.Namespace) -> int:
    if args.demo:
        records = build_demo_trace()
    elif args.trace:
        records = load_trace(args.trace)
    else:
        raise SystemExit("Pass a trace JSON/JSONL file path or --demo.")

    fixed_records, changes = fix_trace(
        records,
        provider=args.provider,
        add_cache_control=args.add_cache_control,
        hoist_volatile=not args.no_hoist_volatile,
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in fixed_records) + "\n",
            encoding="utf-8",
        )

    if args.verify:
        before_rep, after_rep = verify_fix(records, fixed_records)
        if args.format == "json":
            print(
                json.dumps(
                    {
                        "requests_modified": len(changes),
                        "before": before_rep.to_dict(),
                        "after": after_rep.to_dict(),
                    },
                    indent=2,
                )
            )
        else:
            print("KVBytePack Fix Verification")
            print(f"Modified requests: {len(changes)} / {len(records)}")
            print(
                f"Hit rate: {before_rep.observed_hit_rate * 100:.2f}% -> "
                f"{after_rep.observed_hit_rate * 100:.2f}%"
            )
            print(
                f"Trace cost: ${before_rep.observed_cost_usd:.4f} -> "
                f"${after_rep.observed_cost_usd:.4f} "
                f"(saved ${max(0.0, before_rep.observed_cost_usd - after_rep.observed_cost_usd):.4f})"
            )
            print(
                f"Remaining breaks: {sum(after_rep.break_counts.values())}"
            )
        return 0

    if args.format == "json":
        print(json.dumps({"requests_modified": len(changes), "changes": changes}, indent=2))
    else:
        print(f"Stabilized {len(changes)} of {len(records)} request(s).")
        if args.out:
            print(f"Wrote fixed trace to {args.out}")
        elif not args.demo:
            for rec in fixed_records:
                print(json.dumps(rec, ensure_ascii=False))
    return 0


def _cmd_roi(args: argparse.Namespace) -> int:
    res = calculate_roi(
        model=args.model,
        gpu=args.gpu,
        tier=args.tier,
        bandwidth_gbps=args.bandwidth_gbps,
        context_tokens=args.context_tokens,
        concurrency=args.concurrency,
        dtype=args.dtype,
    )
    if args.format == "json":
        print(format_roi_json(res))
    elif args.format == "yaml":
        print(format_roi_yaml(res))
    else:
        print(format_roi_text(res))
    return 0


def _cmd_proxy(args: argparse.Namespace) -> int:
    server = KVProxyServer(
        host=args.host,
        port=args.port,
        upstream_url=args.upstream,
        auto_fix=args.auto_fix,
        db_path=args.db,
        max_sessions=args.max_sessions,
        record_trace_path=args.record_trace,
    )
    print(
        f"KVBytePack proxy listening on http://{server.host}:{server.port} "
        f"(upstream={args.upstream}, auto_fix={args.auto_fix})"
    )
    print(f"Dashboard: http://{server.host}:{server.port}/_kvbytepack")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvbytepack",
        description="Prompt-cache audit, prefix stabilization, and KV offload ROI CLI.",
    )
    sub = parser.add_subparsers(dest="command")

    p_audit = sub.add_parser("audit", help="Audit an LLM trace for prefix cache breaks and USD waste.")
    p_audit.add_argument("trace", nargs="?", help="Path to JSONL, JSON, Langfuse, or LiteLLM trace file.")
    p_audit.add_argument("--demo", action="store_true", help="Run against the built-in 10-turn agent trace.")
    p_audit.add_argument("--input-format", choices=("auto", "jsonl", "langfuse", "litellm"), default="auto")
    p_audit.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    p_audit.add_argument("--daily-requests", type=int, default=None, help="Scale monthly waste estimate to fleet volume.")
    p_audit.add_argument("--fail-under-hit-rate", type=float, default=None, help="Exit 2 if observed hit rate is below threshold (0..1).")
    p_audit.add_argument("--fail-on-breaks", action="store_true", help="Exit 2 if any prefix breaks are detected.")
    p_audit.add_argument("--webhook-url", default=None, help="POST Slack, Feishu, or JSON regression alert when policy fails.")
    p_audit.add_argument("--webhook-provider", choices=VALID_WEBHOOK_PROVIDERS, default="auto")
    p_audit.add_argument("--project", default="kvbytepack", help="Project name attached to webhook alerts.")

    p_fix = sub.add_parser("fix", help="Deterministically stabilize request prefixes and tool ordering.")
    p_fix.add_argument("trace", nargs="?", help="Path to JSONL or JSON trace file.")
    p_fix.add_argument("--demo", action="store_true", help="Run against the built-in 10-turn agent trace.")
    p_fix.add_argument("-o", "--out", default=None, help="Write fixed JSONL trace to path.")
    p_fix.add_argument("--provider", choices=("auto", "anthropic", "openai_chat", "openai_responses"), default="auto")
    p_fix.add_argument("--add-cache-control", action="store_true", help="Always add Anthropic cache_control breakpoints.")
    p_fix.add_argument("--no-hoist-volatile", action="store_true", help="Do not relocate volatile timestamp/ID lines from system.")
    p_fix.add_argument("--verify", action="store_true", help="Simulate before/after hit rates and USD savings.")
    p_fix.add_argument("--format", choices=("text", "json"), default="text")

    p_roi = sub.add_parser("roi", help="Calculate self-hosted KV offload and compression ROI.")
    p_roi.add_argument("--model", default="qwen2.5-72b", help="Model geometry preset (e.g. qwen2.5-72b, deepseek-v3).")
    p_roi.add_argument("--gpu", default="h100-80gb", help="GPU preset (e.g. h100-80gb, a100-80gb, l40s-48gb).")
    p_roi.add_argument("--tier", default="s3", choices=("dram", "rdma", "nvme", "s3"), help="Offload storage tier.")
    p_roi.add_argument("--bandwidth-gbps", type=float, default=None, help="Override storage link bandwidth in GB/s.")
    p_roi.add_argument("--context-tokens", type=int, default=32768, help="Average context length per request.")
    p_roi.add_argument("--concurrency", type=int, default=16, help="Concurrent cached sessions.")
    p_roi.add_argument("--dtype", default="bf16", choices=("bf16", "fp8"), help="KV tensor dtype.")
    p_roi.add_argument("--format", choices=("text", "json", "yaml"), default="text")

    p_proxy = sub.add_parser("proxy", help="Run a local dev HTTP proxy with live cache telemetry, trace capture, and auto-fix.")
    p_proxy.add_argument("--host", default="127.0.0.1")
    p_proxy.add_argument("--port", type=int, default=8787)
    p_proxy.add_argument("--upstream", default="https://api.openai.com", help="Upstream OpenAI/Anthropic/vLLM base URL.")
    p_proxy.add_argument("--auto-fix", action="store_true", help="Stabilize prefixes and tool order before forwarding.")
    p_proxy.add_argument("--db", default=".kvbytepack-proxy.db", help="SQLite telemetry file path.")
    p_proxy.add_argument("--record-trace", default=None, help="Optional JSONL path to record forwarded requests and usage.")
    p_proxy.add_argument("--max-sessions", type=int, default=2048, help="Max session prefixes kept in memory (LRU).")

    sub.add_parser("smoke", help="Run the byte-exact CPU codec smoke check.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "audit":
        return _cmd_audit(args)
    if args.command == "fix":
        return _cmd_fix(args)
    if args.command == "roi":
        return _cmd_roi(args)
    if args.command == "proxy":
        return _cmd_proxy(args)
    if args.command == "smoke":
        return run_smoke()
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
