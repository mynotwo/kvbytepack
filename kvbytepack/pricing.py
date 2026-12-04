"""Model pricing table and zero-dependency token estimation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ModelPricing:
    """USD per 1M tokens for standard input, cache read, cache write, and output."""

    model: str
    provider: str
    input_per_m: float
    cache_read_per_m: float
    cache_write_per_m: float
    output_per_m: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


PRICING_TABLE: Tuple[ModelPricing, ...] = (
    # Anthropic (prompt cache read = 0.1x input, 5-min cache write = 1.25x input)
    ModelPricing("claude-opus-4", "anthropic", 15.00, 1.50, 18.75, 75.00),
    ModelPricing("claude-sonnet-4", "anthropic", 3.00, 0.30, 3.75, 15.00),
    ModelPricing("claude-3.5-sonnet", "anthropic", 3.00, 0.30, 3.75, 15.00),
    ModelPricing("claude-3.5-haiku", "anthropic", 0.80, 0.08, 1.00, 4.00),
    # OpenAI (automatic prefix caching: cache read = 0.5x or 0.25x depending on model; write = 1.0x)
    ModelPricing("gpt-5", "openai", 1.25, 0.125, 1.25, 10.00),
    ModelPricing("gpt-4.1", "openai", 2.00, 0.50, 2.00, 8.00),
    ModelPricing("gpt-4o-mini", "openai", 0.15, 0.075, 0.15, 0.60),
    ModelPricing("gpt-4o", "openai", 2.50, 1.25, 2.50, 10.00),
    ModelPricing("o4-mini", "openai", 1.10, 0.275, 1.10, 4.40),
    ModelPricing("o3", "openai", 2.00, 0.50, 2.00, 8.00),
    # DeepSeek
    ModelPricing("deepseek-reasoner", "deepseek", 0.55, 0.14, 0.55, 2.19),
    ModelPricing("deepseek-chat", "deepseek", 0.27, 0.07, 0.27, 1.10),
    # Self-hosted reference effective costs (prefill GPU compute vs cached KV restore)
    ModelPricing("vllm-h100-70b", "self-hosted", 0.45, 0.04, 0.45, 1.80),
    ModelPricing("vllm-h100-8b", "self-hosted", 0.10, 0.01, 0.10, 0.35),
)

_BY_NAME: Dict[str, ModelPricing] = {item.model: item for item in PRICING_TABLE}

DEFAULT_PRICING = ModelPricing("default-sonnet-class", "generic", 3.00, 0.30, 3.75, 15.00)

_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("claude-opus-4", "claude-opus-4"),
    ("claude-4-opus", "claude-opus-4"),
    ("claude-sonnet-4", "claude-sonnet-4"),
    ("claude-4-sonnet", "claude-sonnet-4"),
    ("claude-3-5-sonnet", "claude-3.5-sonnet"),
    ("claude-3.5-sonnet", "claude-3.5-sonnet"),
    ("claude-3-5-haiku", "claude-3.5-haiku"),
    ("claude-3.5-haiku", "claude-3.5-haiku"),
    ("gpt-5", "gpt-5"),
    ("gpt-4.1", "gpt-4.1"),
    ("gpt-4o-mini", "gpt-4o-mini"),
    ("gpt-4o", "gpt-4o"),
    ("o4-mini", "o4-mini"),
    ("o3", "o3"),
    ("deepseek-reasoner", "deepseek-reasoner"),
    ("deepseek-r1", "deepseek-reasoner"),
    ("deepseek-chat", "deepseek-chat"),
    ("deepseek-v3", "deepseek-chat"),
    ("vllm-h100-70b", "vllm-h100-70b"),
    ("vllm-h100-8b", "vllm-h100-8b"),
)


def resolve_pricing(model: str | None) -> ModelPricing:
    """Resolve a model identifier to its pricing entry with prefix fallback."""
    if not model:
        return DEFAULT_PRICING
    normalized = model.strip().lower()
    for prefix in ("anthropic/", "openai/", "deepseek/", "vllm/", "sglang/"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):]
            break
    if normalized in _BY_NAME:
        return _BY_NAME[normalized]
    for alias, target in _ALIASES:
        if normalized == alias or normalized.startswith(alias + "-"):
            return _BY_NAME[target]
    if "claude" in normalized and "haiku" in normalized:
        return _BY_NAME["claude-3.5-haiku"]
    if "claude" in normalized and "opus" in normalized:
        return _BY_NAME["claude-opus-4"]
    if "claude" in normalized:
        return _BY_NAME["claude-sonnet-4"]
    if "70b" in normalized or "72b" in normalized:
        return _BY_NAME["vllm-h100-70b"]
    if "8b" in normalized or "7b" in normalized:
        return _BY_NAME["vllm-h100-8b"]
    return DEFAULT_PRICING


def estimate_tokens(text: str) -> int:
    """Deterministic character-based token estimate without external tokenizers."""
    if not text:
        return 0
    return max(1, round(len(text) / 3.8))


def calculate_input_cost_usd(
    uncached_input_tokens: int,
    cached_read_tokens: int,
    cache_write_tokens: int,
    pricing: ModelPricing,
) -> float:
    """Calculate USD cost for the input portion of an LLM call."""
    return (
        max(0, uncached_input_tokens) * pricing.input_per_m
        + max(0, cached_read_tokens) * pricing.cache_read_per_m
        + max(0, cache_write_tokens) * pricing.cache_write_per_m
    ) / 1_000_000.0
