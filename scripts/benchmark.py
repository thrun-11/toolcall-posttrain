#!/usr/bin/env python3
"""Throughput / latency / peak-memory benchmark for one model.

Example:
    python scripts/benchmark.py --model-id artifacts/sft_dpo_grpo/final_model \\
        --quantize-4bit --limit 50 --max-new-tokens 128 --out reports/bench_quantized.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from posttrain.benchmark import benchmark_throughput  # noqa: E402
from scripts.eval_stage import DEFAULT_TICKETS, load_eval_model, load_tickets  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="quantized")
    parser.add_argument("--model-id", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--tickets", default=str(DEFAULT_TICKETS))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--quantize-4bit", action="store_true")
    parser.add_argument(
        "--quant-method",
        choices=["none", "nf4", "int8"],
        default=None,
        help="quantization backend (default: nf4 if --quantize-4bit else none)",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="batch size for batched throughput; 0 disables")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    tickets_path = Path(args.tickets)
    if not tickets_path.is_absolute():
        tickets_path = ROOT / tickets_path
    out_path = (
        Path(args.out)
        if args.out
        else ROOT / "reports" / f"benchmark_{args.stage}.json"
    )
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    try:
        tickets = load_tickets(tickets_path)
        if args.limit is not None:
            tickets = tickets[: int(args.limit)]
        t0 = time.perf_counter()
        method = args.quant_method or ("nf4" if args.quantize_4bit else "none")
        model, tokenizer = load_eval_model(
            args.model_id,
            quantize_4bit=args.quantize_4bit,
            quant_method=None if method == "none" else method,
        )
        load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        metrics = benchmark_throughput(
            model,
            tokenizer,
            tickets,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"BENCHMARK_ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    report = {
        "stage": args.stage,
        "model_id": args.model_id,
        "quant_method": args.quant_method or ("nf4" if args.quantize_4bit else "none"),
        "quantize_4bit": bool(args.quantize_4bit or args.quant_method == "nf4"),
        "limit": len(tickets),
        "load_time_ms": load_ms,
        "metrics": metrics,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("BENCHMARK_RESULT " + json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
