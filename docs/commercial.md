# Commercial Tiers and Licensing

KVBytePack follows an open-core model. The diagnostic CLI, local proxy, ROI calculator, GitHub Action, and CPU byte-exact codec remain Apache-2.0 open source. Paid tiers fund hosted team workflows, enterprise GPU decompression runtimes, and hands-on inference cost audits.

## 1. Self-Serve Tiers

| Plan | Price | Included |
|---|---|---|
| Open Source | $0 | Full CLI (`audit`, `fix`, `proxy`, `roi`), local SQLite dashboard, GitHub Action, Apache-2.0 CPU codec |
| Pro (Individual / Small Team) | $49 / month | Hosted telemetry sink for up to 5 agents, daily waste digest, policy presets, email support |
| Team | $249 / month | Unlimited projects, Slack/webhook cache-regression alerts, PR bot annotations, shared team baselines |

Payment link: [TODO: insert Stripe checkout link]
Support contact: [mephistiya@gmail.com](mailto:mephistiya@gmail.com)

## 2. Fixed-Price Prompt & KV Cache Audit Sprint ($2,000–$5,000)

A 5-business-day engagement for teams running multi-turn API agents or self-hosted vLLM/SGLang clusters who want immediate bill reduction without dedicating internal infra engineers.

Guarantee: if the audit and fix PR fail to identify at least 3x the engagement fee in annualized savings, the sprint is free.

### Deliverable checklist
1. Prefix stability audit across production OpenAI, Anthropic, or vLLM request logs with exact break-site diffs.
2. Direct fix PR (canonicalizing tool definitions, Postgres/DynamoDB JSON history serialization, volatile headers, and cache breakpoints).
3. Storage-tier bandwidth and VRAM sizing analysis using `kvbytepack roi` calibrated against the client's model geometry and concurrency.
4. Ready-to-deploy `vLLM` / `SGLang` / `LMCache` configuration patch and CI regression gate (`action.yml`).
5. Before/after TTFT, prefix hit rate, and monthly GPU/API spend comparison report.

Booking contact: [mephistiya@gmail.com](mailto:mephistiya@gmail.com?subject=KVBytePack%20Cache%20Audit) (send 10 redacted turns for a free diagnostic)

## 3. Enterprise GPU `.kvpack` Runtime (From $2,000 / month)

Commercial license for teams offloading large KV volumes to NVMe, S3, or tiered object storage where CPU decompression bottlenecks restore latency.

### Scope and licensing terms
- Pre-built Linux x86_64/arm64 wheels targeting CUDA 12 and CUDA 13 with batched nvCOMP Zstd decompression and GPU byte-merge kernels.
- Drop-in adapter support for `.kvpack` complete-record framing with header/payload CRC verification and lease-safe destination writes.
- Node-based or cluster-tier annual licensing with commercial support SLA; evaluation benchmarks are available under mutual NDA.
- Note on current validation boundary: published open-source measurements cover CPU BF16 records on Qwen models and isolated H100 component/MP prototypes; customer target hardware and FP8/BF16 workloads are validated during onboarding.

Enterprise inquiries: [mephistiya@gmail.com](mailto:mephistiya@gmail.com?subject=KVBytePack%20Enterprise%20GPU%20Runtime)
