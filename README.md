# KVBytePack

[![CI](https://github.com/mynotwo/kvbytepack/actions/workflows/test.yml/badge.svg)](https://github.com/mynotwo/kvbytepack/actions/workflows/test.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Find, fix, and prevent the exact bytes breaking your LLM prompt cache.**

Agent loops resend the same system instructions, tool schemas, and message prefixes on every turn. A single moving timestamp, per-request UUID, Postgres `jsonb` key reorder, shuffled tool list, or missing Anthropic `cache_control` marker drops prompt-cache hit rates from 90% to 0% without throwing an error.

KVBytePack is a **zero-dependency** Python SDK, CLI, local dev proxy, and GitHub Action that pinpoints the exact byte offset where your prefix diverges and fixes it deterministically.

[Technical Report (PDF)](https://mynotwo.github.io/assets/pdfs/kvbytepack.pdf) ·
[Interactive Waste Calculator](https://mynotwo.github.io/kvbytepack/) ·
[Python SDK & Callbacks](docs/sdk.md) ·
[6 Real-World Bug Reproductions](docs/case-studies/real-world-cache-bugs.md) ·
[Audit Services & Licensing](docs/commercial.md)

## Install

Requires Python 3.9+ with zero third-party runtime dependencies:

```bash
pip install git+https://github.com/mynotwo/kvbytepack.git
```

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

Fix the trace deterministically and verify simulated cache hits:

```bash
kvbytepack fix --demo --verify
```

```text
Modified requests: 10 / 10
Hit rate: 0.00% -> 87.71%
Trace cost: $0.0815 -> $0.0204 (saved $0.0610)
Remaining breaks: 0
```

## What it catches (6 real-world bug patterns)

Runnable synthetic multi-turn reproductions modeled on open GitHub issues (`python examples/cache_audit/repro_real_patterns.py`; full writeups in [`docs/case-studies/real-world-cache-bugs.md`](docs/case-studies/real-world-cache-bugs.md)):

| Upstream issue pattern | Root cause | Observed hit | Post-fix hit | Break code |
|---|---|---:|---:|---|
| [vercel/ai#25698](https://github.com/vercel/ai/issues/25698) | Postgres `jsonb` / DynamoDB reloads scramble tool JSON keys | 45.75% | 75.81% | `UNSTABLE_JSON_KEY_ORDER` |
| [yc-software/qm#4327](https://github.com/yc-software/qm/issues/4327) | Sliding-window trimming shifts every history index | 73.29% | 79.28% | `MUTATED_HISTORY_PREFIX` |
| [Urcra/silt#562](https://github.com/Urcra/silt/issues/562) | Attribution header and timestamp at byte 0 | 0.00% | 85.63% | `DYNAMIC_TIMESTAMP_IN_PREFIX`, `VOLATILE_ID_IN_PREFIX` |
| [solidcraft#26168](https://github.com/tangency-labs/solidcraft/issues/26168) | Long static Anthropic prompt sent without `cache_control` | 0.00% | 86.88% | `MISSING_ANTHROPIC_CACHE_CONTROL` |
| [agno-agi/agno#9094](https://github.com/agno-agi/agno/issues/9094) | Microsecond `datetime.now()` inside cached system prompt | 0.00% | 85.71% | `DYNAMIC_TIMESTAMP_IN_PREFIX` |
| [llama.cpp#33934](https://github.com/ggml-org/llama.cpp/issues/33934) | Lone text-block array vs plain string flip across turns | 66.14% | 84.88% | `UNSTABLE_CONTENT_BLOCK_SHAPE` |

## Two-line Python SDK integration

Wrap your `OpenAI` / `AsyncOpenAI` or `Anthropic` / `AsyncAnthropic` client to sort tool definitions deterministically, hoist volatile timestamp and UUID lines out of static prefixes, inject Anthropic `cache_control` breakpoints safely (up to the 4-breakpoint limit while skipping `thinking` blocks), and record traces for offline auditing:

```python
from openai import OpenAI
from kvbytepack import wrap_openai

client = wrap_openai(OpenAI(), session_id="agent-run-1")
resp = client.chat.completions.create(model="gpt-4o", messages=messages, tools=tools)
report = client.kvbytepack_recorder.audit()
```

```python
from anthropic import Anthropic
from kvbytepack import wrap_anthropic

# add_cache_control=True by default (respects the 4-breakpoint ceiling)
client = wrap_anthropic(Anthropic(), session_id="agent-run-1")
resp = client.messages.create(model="claude-sonnet-4", max_tokens=1024, system=sys_prompt, messages=messages)
```

For LiteLLM and LangChain/LangGraph callbacks (`KVBytePackLiteLLMCallback`, `KVBytePackLangChainHandler`), Slack/Feishu/JSON regression alerts (`AlertNotifier`), `stabilize_tools`, and `audit_file`, see [`docs/sdk.md`](docs/sdk.md).

## Core commands

### 1. Audit your own traces (`kvbytepack audit`)

Reads JSONL, JSON arrays, wrapped exports (`{"data": [...]}`), Langfuse generation exports, and LiteLLM proxy logs. Reports exact byte offsets and diff excerpts for all seven break codes.

```bash
kvbytepack audit trace.jsonl --daily-requests 20000
kvbytepack audit langfuse_export.json --input-format langfuse --format markdown --fail-on-breaks
kvbytepack audit trace.jsonl --fail-under-hit-rate 0.70 --webhook-url "$SLACK_OR_FEISHU_WEBHOOK" --project my-agent
```

### 2. Stabilize requests (`kvbytepack fix`)

Canonicalizes tool order and nested JSON keys, collapses lone unmarked text-block arrays, moves volatile timestamp/UUID lines into a trailing `[Volatile Context]` block in the latest user message, and adds Anthropic `cache_control` breakpoints safely.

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
| `kvbytepack/` | Zero-dependency package (`audit`, `fix`, `adapters`, `sdk`, `callbacks`, `alerts`, `proxy`, `roi`, `cli`, `stabilize_tools`) + optional tensor codec |
| `docs/sdk.md` | Python SDK wrappers, LiteLLM/LangChain callbacks, Slack/Feishu alerts, `stabilize_tools`, trace adapters, and local proxy guide |
| `docs/case-studies/real-world-cache-bugs.md` | Six real-world agent and server prompt-cache failure reproductions |
| `examples/cache_audit/` | Runnable trace & 6-pattern reproduction script (`repro_real_patterns.py`) |
| `bench/`, `results/`, `kvzip/` | Reproducible `v0.2-research` KV-tensor compression benchmark archive and legacy `kvzip` compatibility shim |

## Optional byte-exact KV tensor codec (`v0.2-research`)

KVBytePack also includes a byte-exact 16-bit KV-cache tensor compressor for self-hosted inference research (`numpy` + `zstandard` installed only when you opt into the `[codec]` extra):

```bash
pip install "kvbytepack[codec] @ git+https://github.com/mynotwo/kvbytepack.git"
python -m kvbytepack
```

`python -m kvbytepack` runs the weight-free 16-bit byte-exactness smoke check (`byte_exact: true`, `checks: 8`, `sha256: f097ddb619e8f3f09aae9f836e858bff1e948b647a9a6c2075526e1cb2a412b3`). Prior KV-tensor layout experiments and public BF16 measurements remain pinned at tag `v0.2-research`, and `kvzip` imports stay 100% compatible with existing `KVZ1` blobs.

## Citation

If you use KVBytePack in your research or benchmarking, please cite our [technical report (PDF)](https://mynotwo.github.io/assets/pdfs/kvbytepack.pdf) ([repository copy](paper/main.pdf)):

```bibtex
@misc{mao2026kvbytepack,
  title        = {{KVBytePack}: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact {KV}-Cache Compression},
  author       = {Mao, Yu},
  year         = {2026},
  month        = dec,
  howpublished = {Technical Report},
  url          = {https://mynotwo.github.io/assets/pdfs/kvbytepack.pdf}
}
```

## Support, audits & enterprise licensing

| Offering | What is included | Terms |
|---|---|---|
| **Open Source (Apache-2.0)** | Zero-dep SDK (`wrap_openai`, `wrap_anthropic`), LiteLLM/LangChain callbacks, Slack/Feishu/JSON alerts, CLI (`audit`, `fix`, `proxy`, `roi`), GitHub Action, CPU byte-exact codec | Free |
| **Prompt & KV Cache Audit Sprint** | 5-business-day trace audit, direct fix PR, and vLLM/SGLang/LMCache tuning (free if < 3x annualized ROI) | $2,000–$5,000 flat |
| **GPU `.kvpack` Engine (Enterprise)** | CUDA 12/13 nvCOMP batch decompression + byte-merge wheels for vLLM / SGLang / LMCache | From $2,000 / month |

Chasing a stubborn prompt-cache miss? [Open an issue](https://github.com/mynotwo/kvbytepack/issues) with a redacted trace, or email 10 redacted turns to [mephistiya@gmail.com](mailto:mephistiya@gmail.com) for a free diagnostic. Full commercial scope and licensing details live in [`docs/commercial.md`](docs/commercial.md). Licensed under [Apache-2.0](LICENSE).
