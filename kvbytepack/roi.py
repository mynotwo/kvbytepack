"""Self-hosted KV cache offload and compression ROI calculator."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Dict

# Grounded constants from KVBytePack's public and H100 measurements:
# - CPU serial break-even: 0.054-0.100 GB/s (Qwen2.5-0.5B complete records, README.md)
# - Measured BF16 compression ratio: 1.44x (LMCache 3-record H100 study) to 1.60x (50-cell archive)
# - Measured H100 nvCOMP restore: 7.864 MB in 2.574 ms (~3.055 GB/s vs CPU 0.583 GB/s, 5.24x)
MEASURED_BF16_RATIO = 1.44
MODELED_FP8_RATIO = 1.35
MEASURED_CPU_DECODE_GBPS = 0.583
MEASURED_GPU_NVCOMP_DECODE_GBPS = 3.055
MEASURED_CPU_BREAKEVEN_GBPS = 0.100


@dataclass(frozen=True)
class ModelGeometry:
    name: str
    layers: int
    kv_heads: int
    head_dim: int
    is_mla: bool = False
    mla_dim: int = 0
    prefill_tok_per_s_h100: float = 18_000.0

    def bytes_per_token(self, dtype: str) -> int:
        bpe = 2 if dtype == "bf16" else 1
        if self.is_mla:
            return self.layers * self.mla_dim * bpe
        return 2 * self.layers * self.kv_heads * self.head_dim * bpe


@dataclass(frozen=True)
class GpuSpec:
    name: str
    vram_gb: float
    hourly_usd: float
    weight_reserve_ratio: float = 0.55


MODELS: Dict[str, ModelGeometry] = {
    "qwen2.5-7b": ModelGeometry("qwen2.5-7b", 28, 4, 128, prefill_tok_per_s_h100=48_000.0),
    "qwen2.5-32b": ModelGeometry("qwen2.5-32b", 64, 8, 128, prefill_tok_per_s_h100=19_000.0),
    "qwen2.5-72b": ModelGeometry("qwen2.5-72b", 80, 8, 128, prefill_tok_per_s_h100=9_500.0),
    "llama-3.1-8b": ModelGeometry("llama-3.1-8b", 32, 8, 128, prefill_tok_per_s_h100=44_000.0),
    "llama-3.1-70b": ModelGeometry("llama-3.1-70b", 80, 8, 128, prefill_tok_per_s_h100=9_800.0),
    "qwen3-8b": ModelGeometry("qwen3-8b", 36, 8, 128, prefill_tok_per_s_h100=40_000.0),
    "qwen3-32b": ModelGeometry("qwen3-32b", 64, 8, 128, prefill_tok_per_s_h100=18_500.0),
    "deepseek-v3": ModelGeometry(
        "deepseek-v3", 61, 1, 576, is_mla=True, mla_dim=576, prefill_tok_per_s_h100=12_000.0
    ),
}

GPUS: Dict[str, GpuSpec] = {
    "h100-80gb": GpuSpec("h100-80gb", 80.0, 2.90),
    "h200-141gb": GpuSpec("h200-141gb", 141.0, 3.95),
    "a100-80gb": GpuSpec("a100-80gb", 80.0, 1.65),
    "l40s-48gb": GpuSpec("l40s-48gb", 48.0, 1.15),
    "rtx-5090-32gb": GpuSpec("rtx-5090-32gb", 32.0, 0.65),
}

STORAGE_TIERS_GBPS: Dict[str, float] = {
    "dram": 40.0,
    "rdma": 25.0,
    "nvme": 5.0,
    "s3": 0.30,
}


@dataclass(frozen=True)
class RoiResult:
    model: str
    gpu: str
    tier: str
    dtype: str
    context_tokens: int
    concurrency: int
    bandwidth_gbps: float
    kv_gb_per_request: float
    total_kv_gb: float
    compressed_kv_gb: float
    compression_ratio: float
    ratio_basis: str
    usable_kv_vram_per_gpu_gb: float
    gpus_without_offload: int
    gpus_with_offload: int
    monthly_gpu_savings_usd: float
    cpu_breakeven_gbps: float
    gpu_nvcomp_breakeven_gbps: float
    raw_transfer_ms_per_req: float
    cpu_zstd_restore_ms_per_req: float
    gpu_nvcomp_restore_ms_per_req: float
    prefill_recompute_ms_per_req: float
    verdict: str
    verdict_reason: str
    vllm_lmcache_snippet: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def calculate_roi(
    *,
    model: str = "qwen2.5-72b",
    gpu: str = "h100-80gb",
    tier: str = "s3",
    bandwidth_gbps: float | None = None,
    context_tokens: int = 32768,
    concurrency: int = 16,
    dtype: str = "bf16",
) -> RoiResult:
    """Compute KV offload & compression ROI for a self-hosted serving topology."""
    model_key = model.lower()
    gpu_key = gpu.lower()
    tier_key = tier.lower()
    dtype_key = dtype.lower()

    if model_key not in MODELS:
        raise ValueError(f"Unsupported model '{model}'. Choose from: {', '.join(sorted(MODELS))}")
    if gpu_key not in GPUS:
        raise ValueError(f"Unsupported gpu '{gpu}'. Choose from: {', '.join(sorted(GPUS))}")
    if tier_key not in STORAGE_TIERS_GBPS and bandwidth_gbps is None:
        raise ValueError(f"Unsupported tier '{tier}'. Choose from: {', '.join(sorted(STORAGE_TIERS_GBPS))}")
    if dtype_key not in ("bf16", "fp8"):
        raise ValueError("dtype must be 'bf16' or 'fp8'")
    if context_tokens <= 0 or concurrency <= 0:
        raise ValueError("context_tokens and concurrency must be positive")

    geom = MODELS[model_key]
    gpu_spec = GPUS[gpu_key]
    bw_gbps = float(bandwidth_gbps) if bandwidth_gbps is not None else STORAGE_TIERS_GBPS[tier_key]
    if bw_gbps <= 0:
        raise ValueError("bandwidth_gbps must be positive")

    ratio = MEASURED_BF16_RATIO if dtype_key == "bf16" else MODELED_FP8_RATIO
    ratio_basis = (
        "measured BF16 complete-record conservative baseline (1.44x; 50-cell median 1.60x)"
        if dtype_key == "bf16"
        else "modeled FP8 baseline (1.35x; external E4M3/E5M2 reports 1.20x-1.71x)"
    )

    kv_bytes_req = geom.bytes_per_token(dtype_key) * context_tokens
    kv_gb_req = kv_bytes_req / 1e9
    total_kv_gb = kv_gb_req * concurrency
    compressed_kv_gb = total_kv_gb / ratio

    usable_vram_gb = gpu_spec.vram_gb * (1.0 - gpu_spec.weight_reserve_ratio)
    # Without offloading, active+idle concurrent KV must fit in GPU VRAM.
    gpus_no_offload = max(1, int(-(-total_kv_gb // usable_vram_gb)))
    # With KV offloading, GPU VRAM only needs active decoding working set (assume 25% active simultaneously).
    active_kv_gb = max(kv_gb_req, total_kv_gb * 0.25)
    gpus_with_offload = max(1, int(-(-active_kv_gb // usable_vram_gb)))
    gpus_saved = max(0, gpus_no_offload - gpus_with_offload)
    monthly_savings = gpus_saved * gpu_spec.hourly_usd * 24.0 * 30.0

    # Serial restore latency per request (seconds -> ms)
    raw_transfer_ms = (kv_gb_req / bw_gbps) * 1000.0
    comp_gb_req = kv_gb_req / ratio
    cpu_zstd_ms = ((comp_gb_req / bw_gbps) + (kv_gb_req / MEASURED_CPU_DECODE_GBPS)) * 1000.0
    gpu_nvcomp_ms = ((comp_gb_req / bw_gbps) + (kv_gb_req / MEASURED_GPU_NVCOMP_DECODE_GBPS)) * 1000.0
    prefill_ms = (context_tokens / geom.prefill_tok_per_s_h100) * 1000.0

    # Break-even bandwidth where (kv - kv/ratio)/bw > kv/decode_rate
    saving_frac = 1.0 - (1.0 / ratio)
    gpu_breakeven_gbps = saving_frac * MEASURED_GPU_NVCOMP_DECODE_GBPS

    if bw_gbps <= MEASURED_CPU_BREAKEVEN_GBPS:
        verdict = "USE_CPU_OR_GPU_COMPRESSION"
        verdict_reason = (
            f"Link bandwidth ({bw_gbps:.2f} GB/s) is at or below the CPU break-even (~{MEASURED_CPU_BREAKEVEN_GBPS:.2f} GB/s) "
            f"and well below GPU nvCOMP break-even (~{gpu_breakeven_gbps:.2f} GB/s). Compression reduces both storage bytes and restore latency."
        )
    elif gpu_nvcomp_ms < raw_transfer_ms:
        verdict = "USE_GPU_KVPACK"
        verdict_reason = (
            f"At {bw_gbps:.2f} GB/s, CPU Zstd ({cpu_zstd_ms:.1f} ms) is slower than raw transfer ({raw_transfer_ms:.1f} ms), "
            f"while GPU nvCOMP ({gpu_nvcomp_ms:.1f} ms) beats raw transfer and saves {(1 - 1/ratio)*100:.0f}% storage/egress."
        )
    else:
        verdict = "USE_UNCOMPRESSED_OFFLOAD_FOR_LATENCY"
        verdict_reason = (
            f"At {bw_gbps:.2f} GB/s, raw transfer ({raw_transfer_ms:.1f} ms) is faster than single-stream decode. "
            f"Skip compression for latency; enable GPU .kvpack only if RAM/SSD capacity is the bottleneck."
        )

    enable_comp = verdict != "USE_UNCOMPRESSED_OFFLOAD_FOR_LATENCY"
    snippet = (
        "# vLLM + LMCache KV offloading config generated by kvbytepack roi\n"
        "chunk_size: 256\n"
        "local_cpu: true\n"
        f"max_local_cpu_size: {max(16, int(compressed_kv_gb * 1.5))}\n"
        f"kv_transfer_tier: {tier_key}\n"
        f"enable_kv_compression: {'true' if enable_comp else 'false'}\n"
        + ("compression_codec: kvbytepack-nvcomp-zstd\n" if verdict == "USE_GPU_KVPACK" else "")
    ).rstrip()

    return RoiResult(
        model=model_key,
        gpu=gpu_key,
        tier=tier_key,
        dtype=dtype_key,
        context_tokens=context_tokens,
        concurrency=concurrency,
        bandwidth_gbps=round(bw_gbps, 4),
        kv_gb_per_request=round(kv_gb_req, 4),
        total_kv_gb=round(total_kv_gb, 3),
        compressed_kv_gb=round(compressed_kv_gb, 3),
        compression_ratio=ratio,
        ratio_basis=ratio_basis,
        usable_kv_vram_per_gpu_gb=round(usable_vram_gb, 2),
        gpus_without_offload=gpus_no_offload,
        gpus_with_offload=gpus_with_offload,
        monthly_gpu_savings_usd=round(monthly_savings, 2),
        cpu_breakeven_gbps=MEASURED_CPU_BREAKEVEN_GBPS,
        gpu_nvcomp_breakeven_gbps=round(gpu_breakeven_gbps, 3),
        raw_transfer_ms_per_req=round(raw_transfer_ms, 2),
        cpu_zstd_restore_ms_per_req=round(cpu_zstd_ms, 2),
        gpu_nvcomp_restore_ms_per_req=round(gpu_nvcomp_ms, 2),
        prefill_recompute_ms_per_req=round(prefill_ms, 2),
        verdict=verdict,
        verdict_reason=verdict_reason,
        vllm_lmcache_snippet=snippet,
    )


def format_roi_text(res: RoiResult) -> str:
    lines = [
        "KVBytePack Offload & Compression ROI",
        f"Topology: model={res.model} ({res.dtype}) | gpu={res.gpu} | tier={res.tier} ({res.bandwidth_gbps} GB/s)",
        f"Workload: ctx={res.context_tokens:,} tokens | concurrency={res.concurrency}",
        "",
        "Memory footprint:",
        f"  KV per request:        {res.kv_gb_per_request:.3f} GB",
        f"  Total concurrent KV:   {res.total_kv_gb:.2f} GB",
        f"  Compressed KV ({res.compression_ratio:.2f}x):  {res.compressed_kv_gb:.2f} GB [{res.ratio_basis}]",
        f"  GPUs (no offload vs offload): {res.gpus_without_offload} -> {res.gpus_with_offload} (~${res.monthly_gpu_savings_usd:,.2f}/mo saved)",
        "",
        "Single-request restore latency vs prefill recompute:",
        f"  Prefill recompute (H100 ref): {res.prefill_recompute_ms_per_req:8.1f} ms",
        f"  Raw uncompressed transfer:    {res.raw_transfer_ms_per_req:8.1f} ms",
        f"  CPU Zstd + byte-split:        {res.cpu_zstd_restore_ms_per_req:8.1f} ms (measured break-even <= {res.cpu_breakeven_gbps:.2f} GB/s)",
        f"  GPU nvCOMP + byte-merge:      {res.gpu_nvcomp_restore_ms_per_req:8.1f} ms (modeled break-even <= {res.gpu_nvcomp_breakeven_gbps:.2f} GB/s, H100 3.06 GB/s)",
        "",
        f"Verdict: {res.verdict}",
        f"  {res.verdict_reason}",
        "",
        "Suggested config:",
        *(f"  {line}" for line in res.vllm_lmcache_snippet.splitlines()),
    ]
    return "\n".join(lines)


def format_roi_json(res: RoiResult) -> str:
    return json.dumps(res.to_dict(), indent=2)


def format_roi_yaml(res: RoiResult) -> str:
    data = res.to_dict()
    lines = []
    for key, val in data.items():
        if key == "vllm_lmcache_snippet":
            lines.append(f"{key}: |")
            for sub in str(val).splitlines():
                lines.append(f"  {sub}")
        elif isinstance(val, str):
            escaped = val.replace('"', '\\"')
            lines.append(f'{key}: "{escaped}"')
        else:
            lines.append(f"{key}: {val}")
    return "\n".join(lines)
