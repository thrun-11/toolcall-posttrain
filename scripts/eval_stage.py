#!/usr/bin/env python3
"""Generate predictions for one stage and score them with Project A's harness.

Examples:
    python scripts/eval_stage.py --stage base --model-id Qwen/Qwen3-1.7B \\
        --predictions artifacts/eval/predictions_base.jsonl --out reports/base.json
    python scripts/eval_stage.py --stage sft --model-id artifacts/sft/final_model \\
        --batch-size 8 --out reports/sft.json

Exit codes: 0 success, 2 coverage/validation errors, 1 other errors.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.report import CoverageError  # noqa: E402
from posttrain.format import SYSTEM_PROMPT, build_prompt, render_messages  # noqa: E402
from posttrain.parser import parse_generation  # noqa: E402
from posttrain.predict import (  # noqa: E402
    _count_tokens,
    _tool_message_pair,
    run_generate,
    score_predictions,
    write_prediction_row,
)
from posttrain.tools import run_tool  # noqa: E402

DEFAULT_TICKETS = ROOT / "data" / "tickets" / "eval.jsonl"


def load_tickets(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_eval_model(
    model_id: str,
    quantize_4bit: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    quant_method: str | None = None,
):
    """Load a tiny, local or HF model for evaluation (eval mode).

    quant_method: "nf4" (4-bit), "int8" (8-bit LLM.int8), or None. The legacy
    `quantize_4bit=True` flag maps to "nf4" when quant_method is omitted.
    """
    method = quant_method or ("nf4" if quantize_4bit else None)
    if method == "int8":
        from posttrain.quantize import quantize_bnb

        model = quantize_bnb(model_id, load_in_4bit=False)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        if hasattr(model, "eval"):
            model.eval()
        return model, tokenizer
    if method and method not in ("nf4", "none", "fp16", "bf16"):
        raise ValueError(f"unsupported quant_method: {method}")
    from posttrain.model import load_model_and_tokenizer

    model, tokenizer = load_model_and_tokenizer(
        model_id,
        quantize_4bit=bool(method == "nf4"),
        lora=False,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )
    if hasattr(model, "eval"):
        model.eval()
    return model, tokenizer


def _generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    batch_size: int,
) -> tuple[list[str], list[float]]:
    """Batched greedy HF generation; returns texts and per-batch amortized ms."""
    import torch

    texts: list[str] = []
    batch_ms: list[float] = []
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    old_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    device = getattr(model, "device", None)
    try:
        batches = list(range(0, len(prompts), batch_size))
        wall_start = time.perf_counter()
        for batch_index, start in enumerate(batches):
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
                texts.append(
                    tokenizer.decode(row_ids[input_len:], skip_special_tokens=True)
                )
                batch_ms.append(elapsed_ms / max(1, len(batch)))
            done = batch_index + 1
            if done % 10 == 0 or done == len(batches):
                print(
                    f"EVAL_PROGRESS batch {done}/{len(batches)} "
                    f"elapsed_s={time.perf_counter() - wall_start:.1f}",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        tokenizer.padding_side = old_side
    return texts, batch_ms


def run_generate_batched(
    model: Any,
    tokenizer: Any,
    tickets: list[dict[str, Any]],
    config_name: str,
    max_new_tokens: int = 256,
    max_tool_calls: int = 3,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Two-turn tool loop with batched HF generation.

    `latency_ms` is the per-ticket amortized wall time of its generation batch
    (batch wall time / batch size, summed over turns); see the dedicated
    sequential `scripts/benchmark.py` for single-request p50/p95 latency.
    """
    if not tickets:
        return []
    prompts: list[str] = []
    prompt_tokens: list[int] = []
    for ticket in tickets:
        prompt = build_prompt(ticket, tokenizer)
        prompts.append(prompt)
        prompt_tokens.append(_count_tokens(tokenizer, prompt))

    gen1_texts, gen1_ms = _generate_batch(
        model, tokenizer, prompts, max_new_tokens, batch_size
    )

    rows: list[dict[str, Any]] = []
    phase2_indices: list[int] = []
    phase2_prompts: list[str] = []
    prepared: list[dict[str, Any]] = []
    for index, ticket in enumerate(tickets):
        ticket_id = str(ticket.get("id", ""))
        try:
            gen1 = gen1_texts[index]
            response_tokens = _count_tokens(tokenizer, gen1)
            parsed1 = parse_generation(gen1)
            calls = parsed1["tool_calls"][:max_tool_calls]
            errors: list[str] = []
            if parsed1["parse_error"]:
                errors.append(parsed1["parse_error"])
            item = {
                "ticket_id": ticket_id,
                "prompt_tokens": prompt_tokens[index],
                "response_tokens": response_tokens,
                "calls": calls,
                "errors": errors,
                "reply": parsed1["reply"],
                "latency_ms": gen1_ms[index],
                "phase2": False,
            }
            if calls:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ticket.get("message", "")},
                ]
                for call in calls:
                    result = run_tool(call["name"], call["arguments"])
                    messages.extend(_tool_message_pair(call, result))
                prompt2 = render_messages(messages, tokenizer, add_generation_prompt=True)
                item["prompt_tokens"] += _count_tokens(tokenizer, prompt2)
                item["phase2"] = True
                item["phase2_pos"] = len(phase2_prompts)
                phase2_indices.append(index)
                phase2_prompts.append(prompt2)
            prepared.append(item)
        except Exception as exc:  # noqa: BLE001 - per-ticket failure row
            prepared.append(
                {
                    "ticket_id": ticket_id,
                    "prompt_tokens": prompt_tokens[index],
                    "response_tokens": 0,
                    "calls": [],
                    "errors": [f"{type(exc).__name__}: {exc}"],
                    "reply": "",
                    "latency_ms": gen1_ms[index],
                    "phase2": False,
                    "fatal": True,
                }
            )

    gen2_texts: list[str] = []
    gen2_ms: list[float] = []
    if phase2_prompts:
        gen2_texts, gen2_ms = _generate_batch(
            model, tokenizer, phase2_prompts, max_new_tokens, batch_size
        )

    for item in prepared:
        if item.get("fatal"):
            rows.append(
                write_prediction_row(
                    item["ticket_id"],
                    config_name,
                    {"tool_calls": [], "reply": ""},
                    "",
                    {
                        "latency_ms": None,
                        "prompt_tokens": item["prompt_tokens"],
                        "response_tokens": None,
                        "error": "; ".join(item["errors"]),
                    },
                )
            )
            continue
        reply = item["reply"]
        latency_ms = item["latency_ms"]
        response_tokens = item["response_tokens"]
        if item["phase2"]:
            pos = item["phase2_pos"]
            gen2 = gen2_texts[pos]
            response_tokens += _count_tokens(tokenizer, gen2)
            parsed2 = parse_generation(gen2)
            reply = parsed2["reply"]
            if parsed2["parse_error"]:
                item["errors"].append(parsed2["parse_error"])
            latency_ms += gen2_ms[pos]
        rows.append(
            write_prediction_row(
                item["ticket_id"],
                config_name,
                {"tool_calls": item["calls"], "reply": reply},
                reply,
                {
                    "latency_ms": round(latency_ms, 3),
                    "prompt_tokens": item["prompt_tokens"],
                    "response_tokens": response_tokens,
                    "error": "; ".join(item["errors"]) if item["errors"] else None,
                },
            )
        )
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def evaluate_stage(
    stage: str,
    model_id: str,
    tickets_path: Path,
    predictions_path: Path,
    report_out: Path,
    *,
    limit: int | None = None,
    max_new_tokens: int = 256,
    batch_size: int = 1,
    quantize_4bit: bool = False,
    markdown: bool = True,
    model: Any = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Run generation + scoring for one stage, writing predictions and report."""
    tickets = load_tickets(tickets_path)
    if limit is not None:
        tickets = tickets[: int(limit)]
    if not tickets:
        raise ValueError("no tickets to evaluate")
    if model is None or tokenizer is None:
        model, tokenizer = load_eval_model(model_id, quantize_4bit=quantize_4bit)

    if batch_size and batch_size > 1:
        rows = run_generate_batched(
            model,
            tokenizer,
            tickets,
            stage,
            max_new_tokens=max_new_tokens,
            max_tool_calls=3,
            batch_size=batch_size,
        )
        scoring_tickets = predictions_path.parent / (
            f"tickets_{stage}_{len(tickets)}.jsonl"
        )
        write_jsonl(scoring_tickets, tickets)
    else:
        rows = run_generate(
            model, tokenizer, tickets, stage, max_new_tokens=max_new_tokens
        )
        scoring_tickets = (
            tickets_path if limit is None else predictions_path.parent / f"tickets_{stage}_{len(tickets)}.jsonl"
        )
        if limit is not None:
            write_jsonl(scoring_tickets, tickets)

    write_jsonl(predictions_path, rows)
    summary = score_predictions(
        scoring_tickets, predictions_path, report_out, markdown=markdown
    )
    summary = dict(summary)
    summary["stage"] = stage
    summary["model_id"] = model_id
    summary["limit"] = len(tickets)
    summary["batch_size"] = batch_size
    summary["max_new_tokens"] = max_new_tokens
    summary["quantize_4bit"] = bool(quantize_4bit)
    report_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, help="stage name (base, sft, ...)")
    parser.add_argument("--model-id", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--tickets", default=str(DEFAULT_TICKETS))
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--quantize-4bit", action="store_true")
    parser.add_argument("--no-markdown", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tickets_path = Path(args.tickets)
    if not tickets_path.is_absolute():
        tickets_path = ROOT / tickets_path
    predictions_path = (
        Path(args.predictions)
        if args.predictions
        else ROOT / "reports" / "predictions" / f"{args.stage}.jsonl"
    )
    if not predictions_path.is_absolute():
        predictions_path = ROOT / predictions_path
    report_out = (
        Path(args.out) if args.out else ROOT / "reports" / f"{args.stage}.json"
    )
    if not report_out.is_absolute():
        report_out = ROOT / report_out
    try:
        summary = evaluate_stage(
            args.stage,
            args.model_id,
            tickets_path,
            predictions_path,
            report_out,
            limit=args.limit,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            quantize_4bit=args.quantize_4bit,
            markdown=not args.no_markdown,
        )
    except (CoverageError, ValueError) as exc:
        print(f"EVAL_STAGE_ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"EVAL_STAGE_ERROR FileNotFoundError: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"EVAL_STAGE_ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    payload = {
        "status": "ok",
        "stage": args.stage,
        "n": summary.get("n"),
        "success_rate": summary.get("success_rate"),
        "tool_selection_accuracy": summary.get("tool_selection_accuracy"),
        "report": str(report_out),
        "predictions": str(predictions_path),
    }
    print("EVAL_STAGE_RESULT " + json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
