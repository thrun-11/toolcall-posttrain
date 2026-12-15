"""Throughput/latency benchmark for tool-calling generation.

`summarize_benchmark` is pure and unit-testable; `benchmark_throughput` runs a
single generation pass per ticket (dispatching through the same generation
helper as the eval loop) and records tokens/s, p50/p95 latency and peak memory.
"""

from __future__ import annotations

import math
import time
from typing import Any, Iterable

from posttrain.format import build_prompt
from posttrain.predict import _count_tokens, _generate_text


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (p / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def summarize_benchmark(
    latencies_ms: list[float],
    generated_tokens: int,
    wall_s: float,
    peak_memory_mb: float | None = None,
    *,
    n: int | None = None,
    prompt_tokens: int | None = None,
    max_new_tokens: int | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Compute tokens/s, mean/p50/p95 latency and memory summary stats."""
    count = n if n is not None else len(latencies_ms)
    tokens_per_s = (
        (generated_tokens / wall_s) if wall_s and wall_s > 0 else 0.0
    )
    summary: dict[str, Any] = {
        "n": int(count),
        "generated_tokens": int(generated_tokens),
        "wall_s": round(float(wall_s), 4),
        "tokens_per_s": round(float(tokens_per_s), 3),
        "mean_ms": (
            round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else None
        ),
        "p50_ms": (
            round(_percentile(latencies_ms, 50), 3) if latencies_ms else None
        ),
        "p95_ms": (
            round(_percentile(latencies_ms, 95), 3) if latencies_ms else None
        ),
        "peak_memory_mb": (
            round(float(peak_memory_mb), 2) if peak_memory_mb is not None else None
        ),
    }
    if prompt_tokens is not None:
        summary["prompt_tokens"] = int(prompt_tokens)
    if max_new_tokens is not None:
        summary["max_new_tokens"] = int(max_new_tokens)
    if device is not None:
        summary["device"] = device
    return summary


def _cuda_peak_memory_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


def reset_cuda_peak_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _device_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "unknown"


def benchmark_throughput(
    model: Any,
    tokenizer: Any,
    tickets: Iterable[dict[str, Any]],
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Time one greedy generation pass per ticket and return throughput stats."""
    reset_cuda_peak_memory()
    latencies_ms: list[float] = []
    generated = 0
    prompt_total = 0
    wall_start = time.perf_counter()
    items = list(tickets)
    for ticket in items:
        prompt = build_prompt(ticket, tokenizer)
        prompt_total += _count_tokens(tokenizer, prompt)
        start = time.perf_counter()
        text = _generate_text(model, tokenizer, prompt, max_new_tokens)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        generated += _count_tokens(tokenizer, text)
    wall_s = time.perf_counter() - wall_start
    return summarize_benchmark(
        latencies_ms,
        generated,
        wall_s,
        _cuda_peak_memory_mb(),
        n=len(items),
        prompt_tokens=prompt_total,
        max_new_tokens=max_new_tokens,
        device=_device_name(),
    )
