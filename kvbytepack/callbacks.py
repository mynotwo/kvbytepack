"""Zero-dependency framework callbacks for LiteLLM and LangChain / LangGraph."""
from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .alerts import AlertNotifier
from .audit import AuditReport
from .sdk import TraceRecorder, _coerce_plain, _extract_usage_dict, _prepare_kwargs

_ROLE_MAP = {
    "human": "user",
    "HumanMessage": "user",
    "ai": "assistant",
    "AIMessage": "assistant",
    "system": "system",
    "SystemMessage": "system",
    "tool": "tool",
    "ToolMessage": "tool",
    "developer": "developer",
    "function": "tool",
}


def _store_pending(
    pending: "OrderedDict[str, Tuple[str, Dict[str, Any]]]",
    key: str,
    session_id: str,
    payload: Dict[str, Any],
    max_pending: int,
) -> None:
    pending[key] = (session_id, payload)
    pending.move_to_end(key)
    while len(pending) > max_pending:
        pending.popitem(last=False)


class KVBytePackLiteLLMCallback:
    """Duck-typed LiteLLM CustomLogger / callback for auditing and optional auto-fix."""

    def __init__(
        self,
        *,
        recorder: Optional[TraceRecorder] = None,
        auto_fix: bool = False,
        hoist_volatile: bool = True,
        add_cache_control: bool = False,
        session_id: str = "default",
        notifier: Optional[AlertNotifier] = None,
        audit_every: int = 1,
        max_pending: int = 1024,
    ) -> None:
        if audit_every < 1:
            raise ValueError("audit_every must be >= 1")
        if max_pending < 1:
            raise ValueError("max_pending must be >= 1")
        self.recorder = recorder or TraceRecorder()
        self.auto_fix = auto_fix
        self.hoist_volatile = hoist_volatile
        self.add_cache_control = add_cache_control
        self.session_id = session_id
        self.notifier = notifier
        self.audit_every = audit_every
        self.max_pending = max_pending
        self._lock = threading.Lock()
        self._pending: "OrderedDict[str, Tuple[str, Dict[str, Any]]]" = OrderedDict()
        self._success_count = 0

    def pre_call_hook(self, data: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        """Stabilize tools and prefixes before LiteLLM dispatches upstream."""
        if not self.auto_fix or not isinstance(data, dict):
            return data
        provider = "anthropic" if "claude" in str(data.get("model") or "").lower() else "auto"
        updated, _ = _prepare_kwargs(
            data,
            provider=provider,
            auto_fix=True,
            add_cache_control=self.add_cache_control,
            hoist_volatile=self.hoist_volatile,
            on_fix=None,
        )
        return updated

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any = None,
        cache: Any = None,
        data: Optional[Dict[str, Any]] = None,
        call_type: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        target = user_api_key_dict if (data is None and isinstance(user_api_key_dict, dict)) else data
        if not isinstance(target, dict):
            return data
        return self.pre_call_hook(target, **kwargs)

    def _build_payload(self, model: Optional[str], messages: Any, call_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        resolved_model = model or call_kwargs.get("model")
        if resolved_model:
            payload["model"] = str(resolved_model)
        opts = call_kwargs.get("optional_params") if isinstance(call_kwargs.get("optional_params"), dict) else {}
        sys_val = call_kwargs.get("system") if "system" in call_kwargs else opts.get("system")
        if sys_val is not None:
            payload["system"] = _coerce_plain(sys_val)
        resolved_messages = messages if messages is not None else call_kwargs.get("messages")
        if resolved_messages is not None:
            payload["messages"] = _coerce_plain(resolved_messages)
        if "input" in call_kwargs and "messages" not in payload:
            payload["input"] = _coerce_plain(call_kwargs["input"])
        tools = call_kwargs.get("tools") if "tools" in call_kwargs else opts.get("tools")
        if isinstance(tools, list):
            payload["tools"] = _coerce_plain(tools)
        return payload

    def _resolve_session_id(self, call_kwargs: Dict[str, Any]) -> str:
        opts = call_kwargs.get("optional_params") if isinstance(call_kwargs.get("optional_params"), dict) else {}
        meta = call_kwargs.get("metadata") or opts.get("metadata")
        litellm_params = call_kwargs.get("litellm_params")
        if not isinstance(meta, dict) and isinstance(litellm_params, dict):
            meta = litellm_params.get("metadata")
        if isinstance(meta, dict):
            for key in ("session_id", "thread_id", "trace_id", "conversation_id"):
                if meta.get(key):
                    return str(meta[key])
        for key in ("session_id", "user"):
            if call_kwargs.get(key):
                return str(call_kwargs[key])
        return self.session_id

    def log_pre_api_call(self, model: str, messages: Any, kwargs: Dict[str, Any]) -> None:
        call_id = kwargs.get("litellm_call_id")
        if not call_id:
            return
        payload = self._build_payload(model, messages, kwargs)
        sid = self._resolve_session_id(kwargs)
        with self._lock:
            _store_pending(self._pending, str(call_id), sid, payload, self.max_pending)

    def log_success_event(
        self,
        kwargs: Dict[str, Any],
        response_obj: Any,
        start_time: Any = None,
        end_time: Any = None,
    ) -> None:
        call_id = kwargs.get("litellm_call_id")
        sid: Optional[str] = None
        payload: Optional[Dict[str, Any]] = None
        if call_id:
            with self._lock:
                found = self._pending.pop(str(call_id), None)
                if found is not None:
                    sid, payload = found
        if payload is None:
            payload = self._build_payload(kwargs.get("model"), kwargs.get("messages"), kwargs)
        if sid is None:
            sid = self._resolve_session_id(kwargs)
        self.recorder.record(payload, response_obj, session_id=sid)

        should_notify = False
        with self._lock:
            self._success_count += 1
            if self.notifier is not None and (self._success_count % self.audit_every == 0):
                should_notify = True
        if should_notify and self.notifier is not None:
            self.notifier.notify_if_needed(self.recorder.audit())

    async def async_log_success_event(
        self,
        kwargs: Dict[str, Any],
        response_obj: Any,
        start_time: Any = None,
        end_time: Any = None,
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)

    def audit(self, *, daily_requests: Optional[int] = None) -> AuditReport:
        return self.recorder.audit(daily_requests=daily_requests)


def _lc_message_to_dict(msg: Any) -> Dict[str, Any]:
    if isinstance(msg, dict):
        return dict(_coerce_plain(msg))
    msg_type = getattr(msg, "type", None) or type(msg).__name__
    role = _ROLE_MAP.get(str(msg_type), "user")
    out: Dict[str, Any] = {"role": role, "content": _coerce_plain(getattr(msg, "content", ""))}
    tool_calls = getattr(msg, "tool_calls", None)
    if isinstance(tool_calls, list) and tool_calls:
        out["tool_calls"] = _coerce_plain(tool_calls)
    tool_call_id = getattr(msg, "tool_call_id", None)
    if tool_call_id:
        out["tool_call_id"] = str(tool_call_id)
    return out


def _extract_lc_usage(response: Any, model: str) -> Dict[str, Any]:
    llm_output = response.get("llm_output") if isinstance(response, dict) else getattr(response, "llm_output", None)
    if isinstance(llm_output, dict):
        for key in ("token_usage", "usage"):
            if isinstance(llm_output.get(key), dict):
                return _extract_usage_dict(None, llm_output[key])

    gens = response.get("generations") if isinstance(response, dict) else getattr(response, "generations", None)
    if isinstance(gens, Sequence) and gens and isinstance(gens[0], Sequence) and gens[0]:
        first = gens[0][0]
        msg = first.get("message") if isinstance(first, dict) else getattr(first, "message", None)
        meta = msg.get("usage_metadata") if isinstance(msg, dict) else getattr(msg, "usage_metadata", None)
        if isinstance(meta, dict):
            total_in = int(meta.get("input_tokens") or 0)
            details = meta.get("input_token_details") if isinstance(meta.get("input_token_details"), dict) else {}
            cache_read = int(details.get("cache_read") or 0)
            cache_write = int(details.get("cache_creation") or 0)
            if "claude" in model.lower() or cache_write > 0:
                return {
                    "input_tokens": max(0, total_in - cache_read - cache_write),
                    "cache_read_input_tokens": cache_read,
                    "cache_creation_input_tokens": cache_write,
                }
            return {
                "prompt_tokens": total_in,
                "prompt_tokens_details": {"cached_tokens": cache_read},
            }
    return _extract_usage_dict(response)


class KVBytePackLangChainHandler:
    """Duck-typed LangChain / LangGraph callback handler recording model prefixes and cache hits."""

    ignore_llm = False
    ignore_chat_model = False
    ignore_chain = True
    ignore_agent = True
    ignore_tool = True
    ignore_retriever = True
    raise_error = False

    def __init__(
        self,
        *,
        recorder: Optional[TraceRecorder] = None,
        session_id: str = "default",
        notifier: Optional[AlertNotifier] = None,
        audit_every: int = 1,
        max_pending: int = 1024,
    ) -> None:
        if audit_every < 1:
            raise ValueError("audit_every must be >= 1")
        if max_pending < 1:
            raise ValueError("max_pending must be >= 1")
        self.recorder = recorder or TraceRecorder()
        self.session_id = session_id
        self.notifier = notifier
        self.audit_every = audit_every
        self.max_pending = max_pending
        self._lock = threading.Lock()
        self._pending: "OrderedDict[str, Tuple[str, Dict[str, Any]]]" = OrderedDict()
        self._end_count = 0

    def _resolve_session(self, metadata: Any) -> str:
        if isinstance(metadata, dict):
            for key in ("thread_id", "session_id", "conversation_id", "trace_id"):
                if metadata.get(key):
                    return str(metadata[key])
        return self.session_id

    def _resolve_model(self, serialized: Any, invocation_params: Any, metadata: Any) -> str:
        for src in (invocation_params, serialized.get("kwargs") if isinstance(serialized, dict) else None, metadata):
            if isinstance(src, dict):
                for key in ("model", "model_name", "ls_model_name"):
                    if src.get(key):
                        return str(src[key])
        return ""

    def on_chat_model_start(
        self,
        serialized: Optional[Dict[str, Any]],
        messages: Sequence[Any],
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
        invocation_params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        batch = messages[0] if (messages and isinstance(messages[0], (list, tuple))) else messages
        payload: Dict[str, Any] = {
            "messages": [_lc_message_to_dict(m) for m in (batch or [])],
        }
        model = self._resolve_model(serialized, invocation_params, metadata)
        if model:
            payload["model"] = model
        tools = (invocation_params or {}).get("tools") or kwargs.get("tools")
        if isinstance(tools, list):
            payload["tools"] = _coerce_plain(tools)
        key = str(run_id or "default")
        with self._lock:
            _store_pending(self._pending, key, self._resolve_session(metadata), payload, self.max_pending)

    def on_llm_start(
        self,
        serialized: Optional[Dict[str, Any]],
        prompts: Sequence[str],
        *,
        run_id: Any = None,
        parent_run_id: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
        invocation_params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        payload: Dict[str, Any] = {
            "messages": [{"role": "user", "content": str(prompts[0]) if prompts else ""}],
        }
        model = self._resolve_model(serialized, invocation_params, metadata)
        if model:
            payload["model"] = model
        key = str(run_id or "default")
        with self._lock:
            _store_pending(self._pending, key, self._resolve_session(metadata), payload, self.max_pending)

    def on_llm_end(self, response: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        key = str(run_id or "default")
        with self._lock:
            entry = self._pending.pop(key, None)
        if entry is None:
            return
        sid, payload = entry
        usage = _extract_lc_usage(response, str(payload.get("model") or ""))
        self.recorder.record(payload, session_id=sid, usage=usage)

        should_notify = False
        with self._lock:
            self._end_count += 1
            if self.notifier is not None and (self._end_count % self.audit_every == 0):
                should_notify = True
        if should_notify and self.notifier is not None:
            self.notifier.notify_if_needed(self.recorder.audit())

    def on_llm_error(self, error: BaseException, *, run_id: Any = None, **kwargs: Any) -> None:
        key = str(run_id or "default")
        with self._lock:
            self._pending.pop(key, None)

    def audit(self, *, daily_requests: Optional[int] = None) -> AuditReport:
        return self.recorder.audit(daily_requests=daily_requests)


__all__ = ["KVBytePackLangChainHandler", "KVBytePackLiteLLMCallback"]
