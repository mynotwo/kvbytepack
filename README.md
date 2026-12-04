# KVBytePack

**Stop paying full prefill price on cached LLM prompts and KV blocks.**

Agent loops resend the same system instructions, tool schemas, and conversation prefixes dozens of times per task. A single changing timestamp, per-request UUID, shuffled tool list, or missing `cache_control` marker turns a 90% prompt-cache hit rate into 0% and inflates token bills.

KVBytePack gives you four zero-GPU tools to find, fix, and prevent those losses, backed by byte-exact KV-cache compression and hardware cost models.

## 30-second quickstart

Install locally (Python 3.9+, only `numpy` and `zstandard` required):

```bash
git clone https://github.com/mynotwo/kvbytepack.git
cd kvbytepack
pip install .
```

Run the built-in 10-turn coding-agent audit:

```bash
kvbytepack audit --demo
```

Output on the built-in 10-turn trace (`claude-sonnet-4`, 27,162 input tokens):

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

Output:

```text
Modified requests: 10 / 10
Hit rate: 0.00% -> 86.90%
Trace cost: $0.0815 -> $0.0211 (saved $0.0604)
Remaining breaks: 0
```

## Core commands

### 1. Audit traces with `kvbytepack audit`

Reads JSONL or JSON traces (OpenAI Chat Completions, OpenAI Responses API, Anthropic Messages API, or `{session_id, request, response}` logs). Identifies the exact byte offset and diff excerpt for six break types: `DYNAMIC_TIMESTAMP_IN_PREFIX`, `VOLATILE_ID_IN_PREFIX`, `UNSTABLE_TOOL_ORDER`, `UNSTABLE_JSON_KEY_ORDER`, `MUTATED_HISTORY_PREFIX`, and `MISSING_ANTHROPIC_CACHE_CONTROL`.

```bash
kvbytepack audit path/to/trace.jsonl --daily-requests 20000
kvbytepack audit path/to/trace.jsonl --format markdown --fail-under-hit-rate 0.70 --fail-on-breaks
```

### 2. Stabilize prefixes with `kvbytepack fix`

Sorts tools deterministically by name and canonical JSON key order, moves volatile timestamp/UUID lines out of the system prompt into a tagged `[Volatile Context]` block at the end of the last user message, and adds Anthropic `cache_control` breakpoints on static prefixes.

```bash
kvbytepack fix raw_trace.jsonl -o fixed_trace.jsonl --verify
```

### 3. Monitor and auto-fix live traffic with `kvbytepack proxy`

Sits between your agent and OpenAI, Anthropic, or self-hosted vLLM/SGLang endpoints. Streams SSE responses without buffering stalls, tracks hit rates and wasted/saved USD in SQLite, and serves a live dashboard at `/_kvbytepack`.

```bash
kvbytepack proxy --port 8787 --upstream https://api.openai.com --auto-fix
```

### 4. Model self-hosted offload savings with `kvbytepack roi`

Models per-request KV bytes, GPU VRAM savings, break-even bandwidths, and restore latency across vLLM/LMCache storage tiers (`dram`, `rdma`, `nvme`, `s3`), grounded in KVBytePack's measured CPU and H100 nvCOMP baselines.

```bash
kvbytepack roi --model qwen2.5-72b --gpu h100-80gb --tier s3 --context-tokens 32768 --concurrency 16
```

### 5. GitHub Action CI gate

Add `uses: mynotwo/kvbytepack@v0.3.0` (see [`action.yml`](action.yml)) to fail pull requests when prompt edits or tool reordering drop cache hit rates below threshold.

## Open-core editions & services

| Tier | What is included | Pricing |
|---|---|---|
| **Open Source (Apache-2.0)** | `kvbytepack` CLI (`audit`, `fix`, `proxy`, `roi`), GitHub Action, CPU byte-exact KV codec | Free |
| **Pro / Team Cloud** | Hosted multi-project cache dashboard, Slack/webhook regression alerts, policy packs | $49–$249 / month |
| **GPU `.kvpack` Engine (Enterprise)** | CUDA 12/13 nvCOMP batch decompression + byte-merge wheels for vLLM / SGLang / LMCache | From $2,000 / month |
| **Prompt & KV Cache Audit Sprint** | 5-day trace audit, fix PR, and vLLM/SGLang/LMCache tuning (free if < 3x annualized ROI) | $2,000–$5,000 flat |

- [Live calculator and product page](https://mynotwo.github.io/kvbytepack/)
- [Four real-world prompt-cache failure reproductions](docs/case-studies/real-world-cache-bugs.md)
- [Commercial scope, 3x ROI guarantee, and licensing](docs/commercial.md)
- [30-day launch roadmap](docs/roadmap-30d.md)

## Research and byte-exact codec (`v0.2-research`)

All prior KV-tensor layout experiments, public BF16 payloads, and reproducible CPU measurements remain intact and pinned at tag `v0.2-research`.

```bash
python -m kvbytepack
```

This runs the weight-free 16-bit byte-exactness smoke check (`byte_exact: true`, `checks: 8`, `sha256: f097ddb619e8f3f09aae9f836e858bff1e948b647a9a6c2075526e1cb2a412b3`).

- [Public BF16 records and AIBrix layout study](docs/aibrix-layout.md)
- [CPU decode study, memory accounting, and break-even protocol](docs/cpu-decode.md)
- [Context reuse study](docs/cpu-context-reuse.md)
- [Independent evaluation guide](docs/independent-evaluation.md)
- [Reproduction guide](docs/reproduce.md)

The CPU codec (`kvbytepack.zip_tensor`, `kvbytepack.unzip_tensor`, `kvbytepack.encode`, `kvbytepack.decode`) and legacy `kvzip` imports remain 100% compatible with existing `KVZ1` blobs. Licensed under [Apache-2.0](LICENSE).
