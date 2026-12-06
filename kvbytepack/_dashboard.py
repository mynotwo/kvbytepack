"""Embedded HTML dashboard served at /_kvbytepack by the local dev proxy."""
from __future__ import annotations

_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>KVBytePack Local Proxy Dashboard</title>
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
  <div class="sub">Local development prefix-stability telemetry and cost savings</div>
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
