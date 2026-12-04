"""Zero-dependency local HTTP proxy with real-time prefix audit and auto-fix."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from .audit import (
    RequestView,
    _achievable_prefix_tokens,
    _detect_breaks_for_turn,
    _extract_usage_tokens,
    extract_request_view,
)
from .fix import stabilize_request
from .pricing import calculate_input_cost_usd, resolve_pricing

_HOP_HEADERS = frozenset(
    {"host", "content-length", "connection", "transfer-encoding", "accept-encoding", "keep-alive"}
)


class TelemetryStore:
    """Thread-safe SQLite store for proxy cache audit and savings metrics."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                session_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                prefix_hash TEXT NOT NULL,
                break_codes TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                observed_cached_tokens INTEGER NOT NULL,
                achievable_cached_tokens INTEGER NOT NULL,
                wasted_usd REAL NOT NULL,
                saved_usd REAL NOT NULL,
                auto_fixed INTEGER NOT NULL,
                diff_excerpt TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def record_event(
        self,
        *,
        session_id: str,
        provider: str,
        model: str,
        prefix_hash: str,
        break_codes: List[str],
        input_tokens: int,
        observed_cached_tokens: int,
        achievable_cached_tokens: int,
        wasted_usd: float,
        saved_usd: float,
        auto_fixed: bool,
        diff_excerpt: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO events (
                    created_at, session_id, provider, model, prefix_hash, break_codes,
                    input_tokens, observed_cached_tokens, achievable_cached_tokens,
                    wasted_usd, saved_usd, auto_fixed, diff_excerpt
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    session_id,
                    provider,
                    model,
                    prefix_hash,
                    json.dumps(break_codes),
                    int(input_tokens),
                    int(observed_cached_tokens),
                    int(achievable_cached_tokens),
                    float(wasted_usd),
                    float(saved_usd),
                    1 if auto_fixed else 0,
                    diff_excerpt,
                ),
            )
            self._conn.commit()

    def summary(self, limit: int = 20) -> Dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT created_at, session_id, provider, model, prefix_hash, break_codes,
                       input_tokens, observed_cached_tokens, achievable_cached_tokens,
                       wasted_usd, saved_usd, auto_fixed, diff_excerpt
                FROM events ORDER BY id DESC
                """
            ).fetchall()

        total_requests = len(rows)
        total_input = sum(r[6] for r in rows)
        obs_cached = sum(r[7] for r in rows)
        ach_cached = sum(r[8] for r in rows)
        wasted_usd = sum(r[9] for r in rows)
        saved_usd = sum(r[10] for r in rows)
        break_counts: Dict[str, int] = Counter()
        recent: List[Dict[str, Any]] = []

        for idx, r in enumerate(rows):
            codes = json.loads(r[5])
            for c in codes:
                break_counts[c] += 1
            if idx < limit:
                recent.append(
                    {
                        "created_at": r[0],
                        "session_id": r[1],
                        "provider": r[2],
                        "model": r[3],
                        "prefix_hash": r[4],
                        "break_codes": codes,
                        "input_tokens": r[6],
                        "observed_cached_tokens": r[7],
                        "achievable_cached_tokens": r[8],
                        "wasted_usd": round(r[9], 6),
                        "saved_usd": round(r[10], 6),
                        "auto_fixed": bool(r[11]),
                        "diff_excerpt": r[12],
                    }
                )

        return {
            "total_requests": total_requests,
            "total_input_tokens": total_input,
            "observed_cached_tokens": obs_cached,
            "achievable_cached_tokens": ach_cached,
            "observed_hit_rate": round(obs_cached / total_input, 6) if total_input else 0.0,
            "achievable_hit_rate": round(ach_cached / total_input, 6) if total_input else 0.0,
            "wasted_usd": round(wasted_usd, 6),
            "saved_usd": round(saved_usd, 6),
            "break_counts": dict(sorted(break_counts.items())),
            "recent_events": recent,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>KVBytePack Proxy Dashboard</title>
<style>
  body { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; margin: 24px; color: #111827; background: #f9fafb; }
  h1 { font-size: 20px; margin-bottom: 4px; }
  .sub { color: #4b5563; font-size: 13px; margin-bottom: 20px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 20px; }
  .card { background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px 14px; }
  .label { font-size: 12px; color: #6b7280; }
  .value { font-size: 22px; font-weight: 600; margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #e5e7eb; }
  th { background: #f3f4f6; font-weight: 600; }
  code { background: #f3f4f6; padding: 1px 4px; border-radius: 4px; font-size: 12px; }
</style>
</head>
<body>
  <h1>KVBytePack Cache Proxy</h1>
  <div class="sub">Local prefix-stability telemetry and cost savings</div>
  <div class="grid" id="cards"></div>
  <table>
    <thead><tr><th>Time (UTC)</th><th>Session</th><th>Model</th><th>Cached / Input</th><th>Breaks</th><th>Wasted</th><th>Saved</th></tr></thead>
    <tbody id="rows"></tbody>
  </table>
<script>
async function refresh() {
  const res = await fetch('/_kvbytepack/api/stats');
  const d = await res.json();
  document.getElementById('cards').innerHTML = [
    ['Requests', d.total_requests],
    ['Observed Hit Rate', (d.observed_hit_rate * 100).toFixed(1) + '%'],
    ['Achievable Hit Rate', (d.achievable_hit_rate * 100).toFixed(1) + '%'],
    ['Wasted (USD)', '$' + d.wasted_usd.toFixed(4)],
    ['Saved (USD)', '$' + d.saved_usd.toFixed(4)]
  ].map(([k, v]) => `<div class="card"><div class="label">${k}</div><div class="value">${v}</div></div>`).join('');
  document.getElementById('rows').innerHTML = d.recent_events.map(e =>
    `<tr><td>${e.created_at.slice(11,19)}</td><td>${e.session_id}</td><td>${e.model}</td>` +
    `<td>${e.observed_cached_tokens} / ${e.input_tokens}</td>` +
    `<td>${(e.break_codes || []).map(c => '<code>' + c + '</code>').join(' ') || '-'}</td>` +
    `<td>$${e.wasted_usd.toFixed(4)}</td><td>$${e.saved_usd.toFixed(4)}</td></tr>`
  ).join('');
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


def _parse_sse_usage(raw_bytes: bytes) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for line in raw_bytes.decode("utf-8", errors="ignore").splitlines():
        if not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            continue
        try:
            evt = json.loads(payload_str)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        if isinstance(evt.get("usage"), dict):
            merged.update(evt["usage"])
        msg = evt.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
            merged.update(msg["usage"])
    return merged


def _extract_session_id(headers: Any, payload: Dict[str, Any]) -> str:
    hdr = headers.get("X-KVBytePack-Session")
    if hdr:
        return str(hdr)
    if payload.get("session_id"):
        return str(payload["session_id"])
    meta = payload.get("metadata")
    if isinstance(meta, dict) and meta.get("user_id"):
        return str(meta["user_id"])
    if payload.get("user"):
        return str(payload["user"])
    return "default"


def _prefix_hash(view: RequestView) -> str:
    h = hashlib.sha256()
    h.update(view.system_text.encode("utf-8"))
    h.update(b"\x00")
    h.update(view.tools_text.encode("utf-8"))
    return h.hexdigest()[:12]


class _ProxyState:
    def __init__(self, upstream_url: str, auto_fix: bool, store: TelemetryStore) -> None:
        self.upstream_url = upstream_url
        self.parsed_upstream = urlsplit(upstream_url)
        self.auto_fix = auto_fix
        self.store = store
        self._lock = threading.Lock()
        self._prev_raw_by_session: Dict[str, RequestView] = {}

    def inspect_and_prepare(
        self, headers: Any, raw_body: bytes
    ) -> Tuple[bytes, Dict[str, Any]]:
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return raw_body, {}
        if not isinstance(payload, dict):
            return raw_body, {}

        session_id = _extract_session_id(headers, payload)
        raw_view = extract_request_view(payload)
        with self._lock:
            prev_raw = self._prev_raw_by_session.get(session_id)
            self._prev_raw_by_session[session_id] = raw_view

        breaks = _detect_breaks_for_turn(prev_raw, raw_view)
        break_codes = [b.code for b in breaks]
        diff_excerpt = ""
        if breaks:
            b0 = breaks[0]
            diff_excerpt = f"{b0.segment}@{b0.offset}: {b0.before_excerpt} -> {b0.after_excerpt}"

        forwarded_payload = payload
        changes: List[Dict[str, Any]] = []
        if self.auto_fix:
            forwarded_payload, changes = stabilize_request(payload)

        fwd_view = extract_request_view(forwarded_payload) if changes else raw_view
        fwd_body = (
            json.dumps(forwarded_payload, ensure_ascii=False).encode("utf-8")
            if changes
            else raw_body
        )
        ctx = {
            "session_id": session_id,
            "prev_raw": prev_raw,
            "raw_view": raw_view,
            "fwd_view": fwd_view,
            "break_codes": break_codes,
            "diff_excerpt": diff_excerpt,
            "fixed": bool(changes),
        }
        return fwd_body, ctx


def _make_handler(state: _ProxyState) -> type[BaseHTTPRequestHandler]:
    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, data: Any) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/_kvbytepack/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path == "/_kvbytepack/api/stats":
                self._send_json(200, state.store.summary())
                return
            if self.path in ("/_kvbytepack", "/_kvbytepack/"):
                body = _DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._forward("GET")

        def do_POST(self) -> None:
            self._forward("POST")

        def _forward(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b""
            fwd_body, ctx = state.inspect_and_prepare(self.headers, raw_body) if raw_body else (b"", {})

            parsed = state.parsed_upstream
            if parsed.scheme == "https":
                conn: http.client.HTTPConnection = http.client.HTTPSConnection(parsed.netloc, timeout=120)
            else:
                conn = http.client.HTTPConnection(parsed.netloc, timeout=120)

            base_path = parsed.path.rstrip("/")
            target_path = f"{base_path}{self.path}" if base_path else self.path
            out_headers = {
                k: v for k, v in self.headers.items() if k.lower() not in _HOP_HEADERS
            }
            out_headers["Accept-Encoding"] = "identity"
            if method == "POST":
                out_headers["Content-Length"] = str(len(fwd_body))

            try:
                conn.request(method, target_path, body=fwd_body if method == "POST" else None, headers=out_headers)
                resp = conn.getresponse()
                ctype = (resp.getheader("Content-Type") or "").lower()
                is_sse = "text/event-stream" in ctype

                self.send_response(resp.status)
                for h_name, h_val in resp.getheaders():
                    if h_name.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(h_name, h_val)

                if is_sse:
                    self.send_header("Connection", "close")
                    self.end_headers()
                    chunks: List[bytes] = []
                    while True:
                        chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                        if not chunk:
                            break
                        chunks.append(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    self.close_connection = True
                    usage = _parse_sse_usage(b"".join(chunks))
                else:
                    resp_body = resp.read()
                    self.send_header("Content-Length", str(len(resp_body)))
                    self.end_headers()
                    self.wfile.write(resp_body)
                    usage = {}
                    if "application/json" in ctype and resp_body:
                        try:
                            parsed_resp = json.loads(resp_body.decode("utf-8"))
                            if isinstance(parsed_resp, dict) and isinstance(parsed_resp.get("usage"), dict):
                                usage = parsed_resp["usage"]
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            pass

                if ctx:
                    self._record(ctx, usage)
            finally:
                conn.close()

        def _record(self, ctx: Dict[str, Any], usage: Dict[str, Any]) -> None:
            raw_view: RequestView = ctx["raw_view"]
            fwd_view: RequestView = ctx["fwd_view"]
            prev_raw: Optional[RequestView] = ctx["prev_raw"]
            in_tok, obs_cached, obs_write, _ = _extract_usage_tokens(fwd_view, usage, fwd_view.provider)
            ach_cached = _achievable_prefix_tokens(prev_raw, raw_view, in_tok, obs_cached)
            pricing = resolve_pricing(fwd_view.model)
            obs_cost = calculate_input_cost_usd(max(0, in_tok - obs_cached - obs_write), obs_cached, obs_write, pricing)
            opt_cost = calculate_input_cost_usd(max(0, in_tok - ach_cached), ach_cached, 0, pricing)
            wasted = max(0.0, obs_cost - opt_cost)
            saved = 0.0
            if ctx["fixed"] and prev_raw is not None:
                # Savings = reduction between uncached achievable prefix and cached read rate
                saved = max(
                    0.0,
                    calculate_input_cost_usd(ach_cached, 0, 0, pricing)
                    - calculate_input_cost_usd(0, ach_cached, 0, pricing),
                )
            state.store.record_event(
                session_id=ctx["session_id"],
                provider=fwd_view.provider,
                model=fwd_view.model or pricing.model,
                prefix_hash=_prefix_hash(fwd_view),
                break_codes=ctx["break_codes"],
                input_tokens=in_tok,
                observed_cached_tokens=obs_cached,
                achievable_cached_tokens=ach_cached,
                wasted_usd=wasted,
                saved_usd=saved,
                auto_fixed=ctx["fixed"],
                diff_excerpt=ctx["diff_excerpt"],
            )

    return ProxyHandler


class KVProxyServer:
    """Managed local HTTP proxy server for auditing and stabilizing live LLM traffic."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8787,
        upstream_url: str = "https://api.openai.com",
        auto_fix: bool = False,
        db_path: str | Path = ".kvbytepack-proxy.db",
    ) -> None:
        self.store = TelemetryStore(db_path)
        self.state = _ProxyState(upstream_url=upstream_url, auto_fix=auto_fix, store=self.store)
        self._httpd = ThreadingHTTPServer((host, port), _make_handler(self.state))
        self.host = host
        self.port = int(self._httpd.server_address[1])

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self.store.close()
