import json
import pytest

from kvbytepack.roi import calculate_roi, format_roi_json, format_roi_text, format_roi_yaml


def test_roi_s3_recommends_gpu_kvpack():
    res = calculate_roi(model="qwen2.5-72b", gpu="h100-80gb", tier="s3", context_tokens=32768, concurrency=16)
    assert res.verdict == "USE_GPU_KVPACK"
    assert res.gpu_nvcomp_restore_ms_per_req < res.raw_transfer_ms_per_req
    assert res.gpus_with_offload < res.gpus_without_offload
    assert res.monthly_gpu_savings_usd > 0
    assert "compression_codec: kvbytepack-nvcomp-zstd" in res.vllm_lmcache_snippet


def test_roi_dram_prefers_uncompressed_for_latency():
    res = calculate_roi(model="deepseek-v3", gpu="h100-80gb", tier="dram", context_tokens=16384, concurrency=8)
    assert res.verdict == "USE_UNCOMPRESSED_OFFLOAD_FOR_LATENCY"
    assert res.raw_transfer_ms_per_req < res.cpu_zstd_restore_ms_per_req


def test_roi_formatters_and_validation():
    res = calculate_roi(model="llama-3.1-8b", gpu="a100-80gb", bandwidth_gbps=0.05, dtype="fp8")
    assert res.verdict == "USE_CPU_OR_GPU_COMPRESSION"
    assert "KVBytePack Offload & Compression ROI" in format_roi_text(res)
    assert json.loads(format_roi_json(res))["model"] == "llama-3.1-8b"
    assert 'model: "llama-3.1-8b"' in format_roi_yaml(res)

    with pytest.raises(ValueError):
        calculate_roi(model="nonexistent-model")
    with pytest.raises(ValueError):
        calculate_roi(bandwidth_gbps=0)
