"""Trace file loaders and observability adapters (JSONL, Langfuse, LiteLLM)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

VALID_TRACE_FORMATS = ("auto", "jsonl", "langfuse", "litellm")
_WRAPPER_KEYS = ("data", "records", "traces", "events", "items")


def load_trace(path: str | Path, *, fmt: str = "auto") -> List[Dict[str, Any]]:
    """Load JSONL, JSON array, wrapped JSON export, or single-object trace from disk."""
    if fmt not in VALID_TRACE_FORMATS:
        raise ValueError(f"Unsupported trace format '{fmt}'. Choose from: {', '.join(VALID_TRACE_FORMATS)}")

    raw = Path(path).read_text(encoding="utf-8").strip()
    if not raw:
        return []

    if raw.startswith("["):
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            raise ValueError("JSON trace root must be a list of objects")
        return [item for item in parsed if isinstance(item, dict)]

    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            for key in _WRAPPER_KEYS:
                val = parsed.get(key)
                if isinstance(val, list):
                    return [item for item in val if isinstance(item, dict)]
            return [parsed]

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


def _extract_cached_tokens(usage: Dict[str, Any]) -> int:
    for key in ("cachedInput", "cached_input", "cache_read_input_tokens", "cached_tokens"):
        val = usage.get(key)
        if val is not None:
            return int(val or 0)
    for detail_key in ("prompt_tokens_details", "input_tokens_details"):
        details = usage.get(detail_key)
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            return int(details.get("cached_tokens") or 0)
    return 0


def _normalize_usage(raw_usage: Any) -> Dict[str, Any]:
    if not isinstance(raw_usage, dict) or not raw_usage:
        return {}
    if "input_tokens" in raw_usage or "prompt_tokens" in raw_usage:
        return raw_usage

    if "input" in raw_usage:
        total_in = int(raw_usage.get("input") or 0)
        cached = _extract_cached_tokens(raw_usage)
        write = int(raw_usage.get("cacheCreationInput") or raw_usage.get("cache_creation_input_tokens") or 0)
        if write > 0 or (cached > 0 and total_in < cached):
            return {
                "input_tokens": max(0, total_in - cached - write) if total_in >= cached + write else total_in,
                "cache_read_input_tokens": cached,
                "cache_creation_input_tokens": write,
            }
        return {
            "prompt_tokens": total_in,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
    return raw_usage


def _normalize_langfuse(record: Dict[str, Any], index: int) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    session_id = str(
        record.get("sessionId")
        or record.get("session_id")
        or record.get("traceId")
        or record.get("trace_id")
        or f"langfuse-{index}"
    )
    raw_input = record.get("input")
    if isinstance(raw_input, dict):
        payload = dict(raw_input)
    elif isinstance(raw_input, list):
        if any(isinstance(item, dict) and "role" in item for item in raw_input):
            payload = {"messages": list(raw_input)}
        else:
            payload = {"input": list(raw_input)}
    elif raw_input is not None:
        payload = {"input": raw_input}
    else:
        payload = {}

    if "model" not in payload and record.get("model"):
        payload["model"] = record["model"]
    if "system" not in payload and record.get("system") is not None:
        payload["system"] = record["system"]

    if "tools" not in payload:
        params = record.get("modelParameters")
        meta = record.get("metadata")
        for candidate in (
            record.get("tools"),
            params.get("tools") if isinstance(params, dict) else None,
            meta.get("tools") if isinstance(meta, dict) else None,
        ):
            if isinstance(candidate, list):
                payload["tools"] = candidate
                break

    raw_usage = record.get("usageDetails") or record.get("usage")
    return session_id, payload, _normalize_usage(raw_usage)


def _normalize_litellm(record: Dict[str, Any], index: int) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    session_id = str(
        meta.get("session_id")
        or meta.get("trace_id")
        or record.get("session_id")
        or record.get("end_user")
        or record.get("call_id")
        or f"litellm-{index}"
    )

    psr = record.get("proxy_server_request")
    if isinstance(psr, dict):
        payload = dict(psr)
    else:
        payload = {}
        for key in ("model", "messages", "system", "tools", "input", "instructions"):
            if key in record:
                payload[key] = record[key]
        opts = record.get("optional_params")
        if isinstance(opts, dict):
            if "tools" not in payload and isinstance(opts.get("tools"), list):
                payload["tools"] = opts["tools"]
            if "system" not in payload and opts.get("system") is not None:
                payload["system"] = opts["system"]

    usage: Dict[str, Any] = {}
    if isinstance(record.get("usage"), dict):
        usage = _normalize_usage(record["usage"])
    elif isinstance(record.get("response"), dict) and isinstance(record["response"].get("usage"), dict):
        usage = _normalize_usage(record["response"]["usage"])
    elif any(k in record for k in ("prompt_tokens", "input_tokens", "cache_read_input_tokens")):
        usage = _normalize_usage(
            {
                k: record[k]
                for k in (
                    "prompt_tokens",
                    "input_tokens",
                    "cache_read_input_tokens",
                    "cache_creation_input_tokens",
                    "prompt_tokens_details",
                    "input_tokens_details",
                )
                if k in record
            }
        )
    return session_id, payload, usage


def normalize_record(
    record: Dict[str, Any], index: int, *, fmt: str = "auto"
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Extract (session_id, request_payload, usage_dict) from raw or observability records."""
    if fmt not in VALID_TRACE_FORMATS:
        raise ValueError(f"Unsupported trace format '{fmt}'. Choose from: {', '.join(VALID_TRACE_FORMATS)}")

    if fmt == "langfuse" or (
        fmt == "auto"
        and "request" not in record
        and "messages" not in record
        and ("traceId" in record or "trace_id" in record or "usageDetails" in record)
        and "input" in record
    ):
        return _normalize_langfuse(record, index)

    if fmt == "litellm" or (
        fmt == "auto"
        and "request" not in record
        and (
            "proxy_server_request" in record
            or ("call_id" in record and ("messages" in record or "optional_params" in record))
        )
    ):
        return _normalize_litellm(record, index)

    payload = record["request"] if isinstance(record.get("request"), dict) else record
    session_id = str(
        record.get("session_id")
        or payload.get("session_id")
        or record.get("conversation_id")
        or "default"
    )
    usage: Dict[str, Any] = {}
    if isinstance(record.get("usage"), dict):
        usage = record["usage"]
    elif isinstance(record.get("response"), dict) and isinstance(record["response"].get("usage"), dict):
        usage = record["response"]["usage"]
    return session_id or f"session-{index}", payload, usage


__all__ = ["VALID_TRACE_FORMATS", "load_trace", "normalize_record"]
