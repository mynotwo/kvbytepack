# Commercial Services and Licensing

KVBytePack is Apache-2.0 open source. The zero-dependency Python SDK (`wrap_openai`, `wrap_anthropic`), LiteLLM and LangChain/LangGraph callbacks, Slack/Feishu/JSON regression alerts, CLI (`audit`, `fix`, `proxy`, `roi`), GitHub Action, local SQLite dashboard, and CPU byte-exact codec are free for commercial and non-commercial use.

Paid engagements fund hands-on inference cost audits and enterprise CUDA decompression runtimes.

## 1. Fixed-Price Prompt & KV Cache Audit Sprint ($2,000–$5,000)

A 5-business-day engagement for teams running multi-turn API agents or self-hosted vLLM/SGLang clusters who want immediate bill reduction without pulling internal infra engineers off roadmap work.

Guarantee: if the audit and fix PR fail to identify at least 3x the engagement fee in annualized savings, the sprint is free.

### Deliverable checklist
1. Prefix stability audit across production OpenAI, Anthropic, or vLLM request logs with exact break-site diffs.
2. Direct fix PR (canonicalizing tool definitions, Postgres/DynamoDB JSON history serialization, volatile headers, and Anthropic cache breakpoints).
3. Storage-tier bandwidth and VRAM sizing analysis using `kvbytepack roi` calibrated against the client's model geometry and concurrency.
4. Ready-to-deploy `vLLM` / `SGLang` / `LMCache` configuration patch and CI regression gate (`action.yml`).
5. Before/after TTFT, prefix hit rate, and monthly GPU/API spend comparison report.

Booking contact: [mephistiya@gmail.com](mailto:mephistiya@gmail.com?subject=KVBytePack%20Cache%20Audit) (send 10 redacted turns for a free diagnostic).

## 2. Enterprise GPU `.kvpack` Runtime (From $2,000 / month)

Commercial license for teams offloading large KV volumes to NVMe, S3, or tiered object storage where CPU decompression bottlenecks restore latency.

### Scope and licensing terms
- Pre-built Linux x86_64/arm64 wheels targeting CUDA 12 and CUDA 13 with batched nvCOMP Zstd decompression and GPU byte-merge kernels.
- Drop-in adapter support for `.kvpack` complete-record framing with header/payload CRC verification and lease-safe destination writes.
- Node-based or cluster-tier annual licensing with commercial support SLA; evaluation benchmarks are available under mutual NDA.
- Validation boundary: published open-source measurements cover CPU BF16 records on Qwen models and isolated H100 component/MP prototypes; customer target hardware and FP8/BF16 workloads are validated during onboarding.

Enterprise inquiries: [mephistiya@gmail.com](mailto:mephistiya@gmail.com?subject=KVBytePack%20Enterprise%20GPU%20Runtime).
