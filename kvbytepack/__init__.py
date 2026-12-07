"""KVBytePack public API for prompt-cache auditing, client stabilization, ROI, and KV codec."""
from __future__ import annotations

from typing import Any, List

from ._canonical import stabilize_tools
from .adapters import load_trace, normalize_record
from .audit import (
    AuditReport,
    PrefixBreak,
    TurnFinding,
    audit_file,
    audit_records,
    format_json,
    format_markdown,
    format_text,
)
from .fix import fix_trace, stabilize_request, verify_fix
from .pricing import ModelPricing, resolve_pricing
from .proxy import KVProxyServer
from .roi import RoiResult, calculate_roi
from .sdk import TraceRecorder, wrap_anthropic, wrap_openai

__version__ = "0.4.1"

_CODEC_EXPORTS = {
    "available_methods": ".codec",
    "decode": ".codec",
    "encode": ".codec",
    "payload_size": ".codec",
    "unzip_tensor": ".tensor",
    "zip_tensor": ".tensor",
}

__all__ = [
    "__version__",
    # Audit & trace adapters
    "AuditReport",
    "PrefixBreak",
    "TurnFinding",
    "audit_file",
    "audit_records",
    "format_json",
    "format_markdown",
    "format_text",
    "load_trace",
    "normalize_record",
    # Deterministic prefix stabilization
    "fix_trace",
    "stabilize_request",
    "stabilize_tools",
    "verify_fix",
    # Python SDK wrappers & recorder
    "TraceRecorder",
    "wrap_anthropic",
    "wrap_openai",
    # Local development proxy
    "KVProxyServer",
    # Pricing & self-hosted KV offload ROI
    "ModelPricing",
    "RoiResult",
    "calculate_roi",
    "resolve_pricing",
    # Optional byte-exact KV tensor codec (requires kvbytepack[codec])
    "available_methods",
    "decode",
    "encode",
    "payload_size",
    "unzip_tensor",
    "zip_tensor",
]


def __getattr__(name: str) -> Any:
    module_rel = _CODEC_EXPORTS.get(name)
    if module_rel is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    try:
        mod = import_module(module_rel, __name__)
    except ImportError as exc:
        raise ImportError(
            "KVBytePack byte-exact tensor codec requires optional dependencies: "
            "pip install 'kvbytepack[codec]'"
        ) from exc
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> List[str]:
    return sorted(__all__)
