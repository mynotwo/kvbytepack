"""Zero-dependency client wrappers and trace recorder for OpenAI and Anthropic SDKs."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from .audit import AuditReport, audit_records
from .fix import stabilize_request

_PROMPT_KEYS = ("model", "system", "instructions", "messages", "input", "tools")
_USAGE_ATTRS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "prompt_tokens_details",
    "input_tokens_details",
)
FixCallback = Callable[[List[Dict[str, Any]]], None]


def _is_sentinel(value: Any) -> bool:
    return type(value).__name__ in ("NotGiven", "Omit", "NotGivenType", "OmitType")


def _coerce_plain(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _coerce_plain(value.model_dump())
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _coerce_plain(value.to_dict())
    if isinstance(value, dict):
        return {
            str(k): _coerce_plain(v)
            for k, v in value.items()
            if not _is_sentinel(v)
        }
    if isinstance(value, (list, tuple)):
        return [_coerce_plain(item) for item in value if not _is_sentinel(item)]
    return value


def _extract_usage_dict(response: Any, explicit_usage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if isinstance(explicit_usage, dict):
        return dict(_coerce_plain(explicit_usage))
    if response is None:
        return {}
    raw_usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    if raw_usage is None:
        return {}
    if isinstance(raw_usage, dict):
        return dict(_coerce_plain(raw_usage))
    if hasattr(raw_usage, "model_dump") and callable(raw_usage.model_dump):
        dumped = raw_usage.model_dump()
        if isinstance(dumped, dict):
            return dict(_coerce_plain(dumped))
    if hasattr(raw_usage, "to_dict") and callable(raw_usage.to_dict):
        dumped = raw_usage.to_dict()
        if isinstance(dumped, dict):
            return dict(_coerce_plain(dumped))
    extracted: Dict[str, Any] = {}
    for attr in _USAGE_ATTRS:
        if hasattr(raw_usage, attr):
            val = getattr(raw_usage, attr)
            if val is not None:
                extracted[attr] = _coerce_plain(val)
    return extracted


class TraceRecorder:
    """Thread-safe in-memory trace recorder with bounded ring buffer and audit/save helpers."""

    def __init__(self, *, max_records: Optional[int] = 10_000) -> None:
        if max_records is not None and max_records < 1:
            raise ValueError("max_records must be >= 1 or None")
        self.max_records = max_records
        self._lock = threading.Lock()
        self._records: List[Dict[str, Any]] = []

    def record(
        self,
        request_payload: Dict[str, Any],
        response: Any = None,
        *,
        session_id: str = "default",
        usage: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        entry = {
            "session_id": str(session_id or "default"),
            "request": _coerce_plain(request_payload),
            "usage": _extract_usage_dict(response, usage),
        }
        with self._lock:
            self._records.append(entry)
            if self.max_records is not None and len(self._records) > self.max_records:
                overflow = len(self._records) - self.max_records
                del self._records[:overflow]
        return entry

    @property
    def records(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()

    def audit(self, *, daily_requests: Optional[int] = None) -> AuditReport:
        return audit_records(self.records, daily_requests=daily_requests)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        snapshot = self.records
        lines = [json.dumps(rec, ensure_ascii=False, default=str) for rec in snapshot]
        out.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        return out


def _prepare_kwargs(
    kwargs: Dict[str, Any],
    *,
    provider: str,
    auto_fix: bool,
    add_cache_control: bool,
    hoist_volatile: bool,
    on_fix: Optional[FixCallback],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    prompt_payload: Dict[str, Any] = {}
    for key in _PROMPT_KEYS:
        if key in kwargs and not _is_sentinel(kwargs[key]):
            prompt_payload[key] = _coerce_plain(kwargs[key])

    if not auto_fix or not prompt_payload:
        return kwargs, prompt_payload

    fixed_payload, changes = stabilize_request(
        prompt_payload,
        provider=provider,
        add_cache_control=add_cache_control,
        hoist_volatile=hoist_volatile,
    )
    if not changes:
        return kwargs, prompt_payload

    updated = dict(kwargs)
    for key in _PROMPT_KEYS:
        if key in fixed_payload:
            updated[key] = fixed_payload[key]
    if on_fix is not None:
        on_fix(changes)
    return updated, fixed_payload


def _wrap_create(
    orig_fn: Callable[..., Any],
    *,
    provider: str,
    auto_fix: bool,
    add_cache_control: bool,
    hoist_volatile: bool,
    recorder: TraceRecorder,
    session_id: str,
    on_fix: Optional[FixCallback],
    is_stream_cm: bool = False,
) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(orig_fn):
        async def _async_wrapper(*args: Any, **kwargs: Any) -> Any:
            call_kwargs, recorded = _prepare_kwargs(
                kwargs,
                provider=provider,
                auto_fix=auto_fix,
                add_cache_control=add_cache_control,
                hoist_volatile=hoist_volatile,
                on_fix=on_fix,
            )
            response = await orig_fn(*args, **call_kwargs)
            if is_stream_cm or call_kwargs.get("stream") is True:
                recorder.record(recorded, None, session_id=session_id)
            else:
                recorder.record(recorded, response, session_id=session_id)
            return response

        return _async_wrapper

    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        call_kwargs, recorded = _prepare_kwargs(
            kwargs,
            provider=provider,
            auto_fix=auto_fix,
            add_cache_control=add_cache_control,
            hoist_volatile=hoist_volatile,
            on_fix=on_fix,
        )
        result = orig_fn(*args, **call_kwargs)
        if inspect.isawaitable(result):
            async def _await_and_record() -> Any:
                response = await result
                if is_stream_cm or call_kwargs.get("stream") is True:
                    recorder.record(recorded, None, session_id=session_id)
                else:
                    recorder.record(recorded, response, session_id=session_id)
                return response

            return _await_and_record()

        if is_stream_cm or call_kwargs.get("stream") is True:
            recorder.record(recorded, None, session_id=session_id)
        else:
            recorder.record(recorded, result, session_id=session_id)
        return result

    return _wrapper


class _NamespaceProxy:
    """Thin proxy forwarding unknown attributes to the wrapped SDK object."""

    def __init__(self, target: Any, overrides: Dict[str, Any]) -> None:
        self._kvbp_target = target
        self._kvbp_overrides = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._kvbp_overrides:
            return self._kvbp_overrides[name]
        return getattr(self._kvbp_target, name)


class _ClientProxy(_NamespaceProxy):
    """Non-destructive wrapper preserving context manager hooks and unwrap()."""

    def __init__(self, client: Any, overrides: Dict[str, Any], recorder: TraceRecorder) -> None:
        super().__init__(client, overrides)
        self.kvbytepack_recorder = recorder

    def unwrap(self) -> Any:
        return self._kvbp_target

    def __enter__(self) -> Any:
        entered = self._kvbp_target.__enter__()
        return self if entered is self._kvbp_target else entered

    def __exit__(self, *args: Any) -> Any:
        return self._kvbp_target.__exit__(*args)

    async def __aenter__(self) -> Any:
        entered = await self._kvbp_target.__aenter__()
        return self if entered is self._kvbp_target else entered

    async def __aexit__(self, *args: Any) -> Any:
        return await self._kvbp_target.__aexit__(*args)


def wrap_openai(
    client: Any,
    *,
    auto_fix: bool = True,
    recorder: Optional[TraceRecorder] = None,
    session_id: str = "default",
    hoist_volatile: bool = True,
    on_fix: Optional[FixCallback] = None,
) -> Any:
    """Wrap an OpenAI or AsyncOpenAI client to stabilize prompts and record cache traces."""
    active_recorder = recorder or TraceRecorder()
    overrides: Dict[str, Any] = {}

    chat = getattr(client, "chat", None)
    completions = getattr(chat, "completions", None) if chat is not None else None
    if completions is not None and callable(getattr(completions, "create", None)):
        wrapped_create = _wrap_create(
            completions.create,
            provider="openai_chat",
            auto_fix=auto_fix,
            add_cache_control=False,
            hoist_volatile=hoist_volatile,
            recorder=active_recorder,
            session_id=session_id,
            on_fix=on_fix,
        )
        completions_proxy = _NamespaceProxy(completions, {"create": wrapped_create})
        overrides["chat"] = _NamespaceProxy(chat, {"completions": completions_proxy})

    responses = getattr(client, "responses", None)
    if responses is not None and callable(getattr(responses, "create", None)):
        wrapped_resp = _wrap_create(
            responses.create,
            provider="openai_responses",
            auto_fix=auto_fix,
            add_cache_control=False,
            hoist_volatile=hoist_volatile,
            recorder=active_recorder,
            session_id=session_id,
            on_fix=on_fix,
        )
        overrides["responses"] = _NamespaceProxy(responses, {"create": wrapped_resp})

    return _ClientProxy(client, overrides, active_recorder)


def wrap_anthropic(
    client: Any,
    *,
    auto_fix: bool = True,
    add_cache_control: bool = True,
    recorder: Optional[TraceRecorder] = None,
    session_id: str = "default",
    hoist_volatile: bool = True,
    on_fix: Optional[FixCallback] = None,
) -> Any:
    """Wrap an Anthropic or AsyncAnthropic client to stabilize prompts and inject cache_control."""
    active_recorder = recorder or TraceRecorder()
    overrides: Dict[str, Any] = {}

    messages = getattr(client, "messages", None)
    if messages is not None:
        msg_overrides: Dict[str, Any] = {}
        if callable(getattr(messages, "create", None)):
            msg_overrides["create"] = _wrap_create(
                messages.create,
                provider="anthropic",
                auto_fix=auto_fix,
                add_cache_control=add_cache_control,
                hoist_volatile=hoist_volatile,
                recorder=active_recorder,
                session_id=session_id,
                on_fix=on_fix,
            )
        if callable(getattr(messages, "stream", None)):
            msg_overrides["stream"] = _wrap_create(
                messages.stream,
                provider="anthropic",
                auto_fix=auto_fix,
                add_cache_control=add_cache_control,
                hoist_volatile=hoist_volatile,
                recorder=active_recorder,
                session_id=session_id,
                on_fix=on_fix,
                is_stream_cm=True,
            )
        if msg_overrides:
            overrides["messages"] = _NamespaceProxy(messages, msg_overrides)

    return _ClientProxy(client, overrides, active_recorder)


__all__ = ["TraceRecorder", "wrap_anthropic", "wrap_openai"]
