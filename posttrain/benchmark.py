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
    **extra: Any,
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
    for key, value in extra.items():
        if value is not None:
            summary[key] = value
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
    batch_size: int = 0,
) -> dict[str, Any]:
    """Time greedy generation and return single-request + batched throughput stats.

    Top-level tokens/s, p50_ms and p95_ms are the single-request (batch-1)
    measurements for backward compatibility. `single_request` repeats them and
    `batched` (when batch_size > 1 and the model is a HF model) reports batch
    throughput and amortized per-request latency.
    """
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
    single = summarize_benchmark(
        latencies_ms,
        generated,
        wall_s,
        _cuda_peak_memory_mb(),
        n=len(items),
        prompt_tokens=prompt_total,
        max_new_tokens=max_new_tokens,
        device=_device_name(),
        batch_size=1,
    )
    result = dict(single)
    result["single_request"] = dict(single)
    result["batched"] = None
    if batch_size and batch_size > 1 and hasattr(model, "generate") and items:
        batched = _benchmark_batched(
            model, tokenizer, items, max_new_tokens, int(batch_size)
        )
        result["batched"] = batched
    return result


def _benchmark_batched(
    model: Any,
    tokenizer: Any,
    tickets: list[dict[str, Any]],
    max_new_tokens: int,
    batch_size: int,
) -> dict[str, Any]:
    import torch

    reset_cuda_peak_memory()
    prompts = [build_prompt(ticket, tokenizer) for ticket in tickets]
    prompt_total = sum(_count_tokens(tokenizer, prompt) for prompt in prompts)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    old_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    device = getattr(model, "device", None)
    latencies_ms: list[float] = []
    generated = 0
    wall_start = time.perf_counter()
    try:
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            encoded = tokenizer(batch, return_tensors="pt", padding=True)
            if device is not None:
                encoded = {k: v.to(device) for k, v in encoded.items()}
            input_len = encoded["input_ids"].shape[1]
            t0 = time.perf_counter()
            with torch.no_grad():
                output = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            sequences = getattr(output, "sequences", output)
            if hasattr(sequences, "detach"):
                sequences = sequences.detach().cpu()
            if hasattr(sequences, "tolist"):
                sequences = sequences.tolist()
            for row_ids in sequences:
                text = tokenizer.decode(row_ids[input_len:], skip_special_tokens=True)
                generated += _count_tokens(tokenizer, text)
                latencies_ms.append(elapsed_ms / max(1, len(batch)))
    finally:
        tokenizer.padding_side = old_side
    wall_s = time.perf_counter() - wall_start
    summary = summarize_benchmark(
        latencies_ms,
        generated,
        wall_s,
        _cuda_peak_memory_mb(),
        n=len(tickets),
        prompt_tokens=prompt_total,
        max_new_tokens=max_new_tokens,
        device=_device_name(),
        batch_size=batch_size,
    )
    summary["amortized_p50_ms"] = summary.get("p50_ms")
    summary["amortized_p95_ms"] = summary.get("p95_ms")
    summary["requests_per_s"] = round(len(tickets) / wall_s, 4) if wall_s > 0 else 0.0
    return summary
