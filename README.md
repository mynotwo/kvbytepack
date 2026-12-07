# KVBytePack

**Find, fix, and prevent the exact bytes breaking your LLM prompt cache.**

Agent loops resend the same system instructions, tool schemas, and message prefixes on every step. A single moving timestamp, per-request UUID, shuffled tool list, or missing `cache_control` marker drops prompt-cache hit rates from 90% to 0% and inflates token bills.

KVBytePack gives you a **zero-dependency** Python library, CLI, local dev proxy, and CI gate to diagnose and eliminate prompt-cache breaks, plus an optional byte-exact KV tensor compression codec for self-hosted inference.

## Install

Core package (Python 3.9+, zero third-party runtime dependencies):

```bash
pip install git+https://github.com/mynotwo/kvbytepack.git
```

Optional extras for the byte-exact tensor codec (`kvbytepack[codec]` includes `numpy` and `zstandard`):

```bash
pip install "kvbytepack[codec] @ git+https://github.com/mynotwo/kvbytepack.git"
```

## Two-line Python SDK integration

Wrap your `OpenAI` / `AsyncOpenAI` or `Anthropic` / `AsyncAnthropic` client to sort tools deterministically, hoist volatile timestamp/UUID lines out of the static prefix, inject Anthropic `cache_control` breakpoints safely (respecting the 4-breakpoint limit), and record traces for offline auditing:

```python
from openai import OpenAI
from kvbytepack import wrap_openai

client = wrap_openai(OpenAI(), session_id="agent-run-1")
resp = client.chat.completions.create(model="gpt-4o", messages=messages, tools=tools)

report = client.kvbytepack_recorder.audit()
print(f"Observed hit: {report.observed_hit_rate:.1%}, breaks: {report.break_counts}")
```

For Anthropic (`wrap_anthropic` sets `add_cache_control=True` by default), LiteLLM/LangChain framework callbacks (`KVBytePackLiteLLMCallback`, `KVBytePackLangChainHandler`), Slack/Feishu/JSON regression alerts (`AlertNotifier`), or `stabilize_request` / `audit_file` usage, see [`docs/sdk.md`](docs/sdk.md).

## 30-second CLI quickstart

Audit the built-in 10-turn coding-agent trace (`claude-sonnet-4`, 27,162 input tokens):

```bash
kvbytepack audit --demo
```

```text
Observed cache hit rate:     0.00% (0 tokens)
Achievable cache hit rate:  90.50% (24,581 tokens)
Observed input cost:  $0.0815
Optimized input cost: $0.0171
Wasted in trace:      $0.0644
Detected cache breaks:
  - DYNAMIC_TIMESTAMP_IN_PREFIX: 9
  - MISSING_ANTHROPIC_CACHE_CONTROL: 10
  - UNSTABLE_TOOL_ORDER: 9
  - VOLATILE_ID_IN_PREFIX: 9
```

Fix the trace deterministically and verify simulated hits:

```bash
kvbytepack fix --demo --verify
```

```text
Modified requests: 10 / 10
Hit rate: 0.00% -> 87.71%
Trace cost: $0.0815 -> $0.0204 (saved $0.0610)
Remaining breaks: 0
```

## Core commands

### 1. Audit traces (`kvbytepack audit`)

Reads JSONL, JSON arrays, wrapped exports (`{"data": [...]}`), Langfuse generation exports, and LiteLLM proxy logs. Reports exact byte offsets and diff excerpts for seven break types: `DYNAMIC_TIMESTAMP_IN_PREFIX`, `VOLATILE_ID_IN_PREFIX`, `UNSTABLE_TOOL_ORDER`, `UNSTABLE_JSON_KEY_ORDER`, `UNSTABLE_CONTENT_BLOCK_SHAPE`, `MUTATED_HISTORY_PREFIX`, and `MISSING_ANTHROPIC_CACHE_CONTROL`.

```bash
kvbytepack audit trace.jsonl --daily-requests 20000
kvbytepack audit langfuse_export.json --input-format langfuse --format markdown --fail-on-breaks
kvbytepack audit trace.jsonl --fail-under-hit-rate 0.70 --webhook-url "$SLACK_OR_FEISHU_WEBHOOK" --project my-agent
```

### 2. Stabilize requests (`kvbytepack fix`)

Canonicalizes tool order and nested JSON keys, moves volatile timestamp/UUID lines into a trailing `[Volatile Context]` block in the latest user message, and adds Anthropic `cache_control` breakpoints up to the 4-breakpoint limit while skipping `thinking` blocks.

```bash
kvbytepack fix raw_trace.jsonl -o fixed_trace.jsonl --verify
```

### 3. Local dev & trace-capture proxy (`kvbytepack proxy`)

Local HTTP development proxy (`ThreadingHTTPServer`) for inspecting live agent loops, capturing JSONL traces for offline audits, and testing `--auto-fix` locally with a SQLite dashboard at `/_kvbytepack` (not intended as an internet-facing production gateway).

```bash
kvbytepack proxy --port 8787 --upstream https://api.openai.com --auto-fix --record-trace captured.jsonl
```

### 4. Self-hosted KV offload ROI (`kvbytepack roi`)

Models per-request KV bytes, VRAM savings, break-even bandwidths, and restore latency across storage tiers (`dram`, `rdma`, `nvme`, `s3`), grounded in measured CPU and H100 nvCOMP baselines.

```bash
kvbytepack roi --model qwen2.5-72b --gpu h100-80gb --tier s3 --context-tokens 32768 --concurrency 16
```

### 5. GitHub Action CI gate

Add `uses: mynotwo/kvbytepack@v0.5.0` (see [`action.yml`](action.yml)) to fail pull requests or post Slack/Feishu/JSON regression webhooks when prompt edits or tool reordering drop cache hit rates below threshold.

## Repository layout

| Path | Purpose |
|---|---|
| `kvbytepack/` | Core zero-dependency package (`audit`, `fix`, `adapters`, `sdk`, `callbacks`, `alerts`, `proxy`, `roi`, `cli`, `stabilize_tools`) + optional C/Zstd tensor codec |
| `docs/sdk.md` | Python SDK wrappers, LiteLLM/LangChain callbacks, Slack/Feishu alerts, `stabilize_tools`, trace adapters, and local proxy guide |
| `docs/case-studies/real-world-cache-bugs.md` | Six real-world agent and server prompt-cache failure reproductions |
| `examples/cache_audit/` | Runnable trace & 6-pattern reproduction script (`repro_real_patterns.py`) |
| `bench/`, `results/`, `kvzip/` | Reproducible `v0.2-research` KV-tensor compression benchmark archive and legacy `kvzip` compatibility shim |

## Open-core editions & services

| Tier | What is included | Pricing |
|---|---|---|
| **Open Source (Apache-2.0)** | Zero-dep Python SDK (`wrap_openai`, `wrap_anthropic`), `kvbytepack` CLI, GitHub Action, CPU byte-exact KV codec | Free |
| **Pro / Team Cloud** | Hosted multi-project cache dashboard, Slack/webhook regression alerts, policy packs | $49–$249 / month |
| **GPU `.kvpack` Engine (Enterprise)** | CUDA 12/13 nvCOMP batch decompression + byte-merge wheels for vLLM / SGLang / LMCache | From $2,000 / month |
| **Prompt & KV Cache Audit Sprint** | 5-day trace audit, fix PR, and vLLM/SGLang/LMCache tuning (free if < 3x annualized ROI) | $2,000–$5,000 flat |

- [Live calculator and product page](https://mynotwo.github.io/kvbytepack/)
- [Six real-world prompt-cache failure reproductions](docs/case-studies/real-world-cache-bugs.md)
- [Commercial scope, 3x ROI guarantee, and licensing](docs/commercial.md)

## Research archive (`v0.2-research`)

All prior KV-tensor layout experiments, public BF16 payloads, and reproducible CPU measurements remain intact and pinned at tag `v0.2-research`. When installed with `kvbytepack[codec]`, `python -m kvbytepack` runs the weight-free 16-bit byte-exactness smoke check (`byte_exact: true`, `checks: 8`, `sha256: f097ddb619e8f3f09aae9f836e858bff1e948b647a9a6c2075526e1cb2a412b3`), and `kvzip` imports stay 100% compatible with existing `KVZ1` blobs. Licensed under [Apache-2.0](LICENSE).
