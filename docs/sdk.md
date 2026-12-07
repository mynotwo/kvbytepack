# KVBytePack Python SDK & Adapters

The core package requires only the Python 3.9+ standard library (`dependencies = []`). No `openai`, `anthropic`, `numpy`, or `zstandard` dependencies are required to embed KVBytePack inside an agent runtime.

## Wrap OpenAI (`OpenAI`, `AsyncOpenAI`)

`wrap_openai` stabilizes `chat.completions.create` and `responses.create` prompts before dispatch (canonical tool order, canonical tool JSON keys, volatile timestamp/ID hoisting) and records every call into a thread-safe `TraceRecorder`.

```python
from openai import OpenAI
from kvbytepack import TraceRecorder, wrap_openai

recorder = TraceRecorder(max_records=5000)
client = wrap_openai(
    OpenAI(),
    recorder=recorder,
    session_id="worker-42",
    on_fix=lambda changes: print("Stabilized:", changes),
)

resp = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "system", "content": "Request ID: req_123\nYou are helpful."}],
    tools=tools,
    timeout=30.0,  # non-prompt kwargs pass through untouched
)

report = recorder.audit()
print(report.observed_hit_rate, report.break_counts)
recorder.save("traces/session.jsonl")
```

To get back the underlying SDK client, call `client.unwrap()`. Both sync and async context managers (`with wrap_openai(...) as c:` / `async with wrap_openai(...) as c:`) are preserved.

## Wrap Anthropic (`Anthropic`, `AsyncAnthropic`)

`wrap_anthropic` wraps `messages.create` and `messages.stream`, stabilizes system/tool/history prefixes, and injects `cache_control: {"type": "ephemeral"}` on static prefixes while respecting Anthropic's 4-breakpoint limit and skipping `thinking` / `redacted_thinking` blocks.

```python
from anthropic import Anthropic
from kvbytepack import wrap_anthropic

client = wrap_anthropic(Anthropic(), session_id="claude-agent")
msg = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    system=long_static_guide,
    messages=[{"role": "user", "content": "Summarize the diff."}],
)
```

## Audit files, Langfuse exports, and LiteLLM logs

`audit_file` and `load_trace` natively parse JSONL, JSON arrays, wrapped exports (`{"data": [...]}`), Langfuse generation exports (`traceId`, `input`, `usageDetails`), and LiteLLM proxy/spend records (`proxy_server_request`, `optional_params`, `call_id`).

```python
from kvbytepack import audit_file, format_markdown

report = audit_file("langfuse_generations.json", fmt="langfuse", daily_requests=25000)
print(report.projected_monthly_waste_usd)
```

You can also stabilize individual payloads directly with `stabilize_request(payload, provider="anthropic", add_cache_control=True)`, or deterministically sort and canonicalize MCP / LangGraph tool catalogs before registering them with an agent:

```python
from kvbytepack import stabilize_tools

stable_tools = stabilize_tools(mcp_tools)
```

## LiteLLM & LangChain / LangGraph callbacks + Slack/Feishu alerts

Drop duck-typed zero-dependency callbacks directly into LiteLLM (`KVBytePackLiteLLMCallback`) or LangChain / LangGraph (`KVBytePackLangChainHandler`), optionally paired with `AlertNotifier` for Slack, Feishu/Lark, or generic JSON webhook alerts when cache hits drop below policy:

```python
from kvbytepack import (
    AlertNotifier,
    AlertPolicy,
    KVBytePackLangChainHandler,
    KVBytePackLiteLLMCallback,
)

notifier = AlertNotifier(
    "https://hooks.slack.com/services/T000/B000/XXXX",  # or open.feishu.cn webhook
    policy=AlertPolicy(min_hit_rate=0.70, cooldown_seconds=300),
    project="support-agent",
)

litellm_cb = KVBytePackLiteLLMCallback(auto_fix=True, notifier=notifier)
lc_handler = KVBytePackLangChainHandler(notifier=notifier)
```

## Local development proxy with trace capture

For agents you do not want to modify in code, point `OPENAI_BASE_URL` or `ANTHROPIC_BASE_URL` at the local dev proxy and capture a replayable JSONL file:

```python
from kvbytepack import KVProxyServer

with KVProxyServer(
    port=8787,
    upstream_url="https://api.openai.com",
    auto_fix=True,
    record_trace_path="captured.jsonl",
) as proxy:
    proxy.serve_forever()
```

Note: `KVProxyServer` uses Python's `ThreadingHTTPServer` and opens one upstream HTTP connection per request with an unauthenticated dashboard at `/_kvbytepack`. Use it in local development, staging shadow tests, or CI replay rather than as an internet-facing production gateway.
