"""Generation loop, prediction row schema and eval-report integration."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

from eval.report import build_summary, format_markdown
from tools.fixtures import canonical_json

from posttrain.format import SYSTEM_PROMPT, build_prompt, render_messages
from posttrain.parser import parse_generation
from posttrain.tools import run_tool

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORDERS_PATH = ROOT / "data" / "fixtures" / "orders.json"

PREDICTION_KEYS = (
    "ticket_id",
    "config",
    "reply",
    "tool_calls",
    "latency_ms",
    "prompt_tokens",
    "response_tokens",
    "error",
)


def write_prediction_row(
    ticket_id: str,
    config: str,
    parsed: dict[str, Any] | list[dict[str, Any]] | None,
    reply: str | None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create one Project A-schema prediction row."""
    meta = meta or {}
    if isinstance(parsed, list):
        parsed_calls = parsed
        parsed_reply = ""
    elif isinstance(parsed, dict):
        parsed_calls = parsed.get("tool_calls") or []
        parsed_reply = parsed.get("reply") or ""
    else:
        parsed_calls = []
        parsed_reply = ""
    calls = []
    for call in parsed_calls:
        if isinstance(call, dict):
            calls.append(
                {
                    "name": call.get("name"),
                    "arguments": call.get("arguments", {}),
                }
            )
    final_reply = reply if reply is not None else parsed_reply
    return {
        "ticket_id": ticket_id,
        "config": config,
        "reply": final_reply,
        "tool_calls": calls,
        "latency_ms": meta.get("latency_ms"),
        "prompt_tokens": meta.get("prompt_tokens"),
        "response_tokens": meta.get("response_tokens"),
        "error": meta.get("error"),
    }


def _count_tokens(tokenizer: Any, text: str) -> int:
    if tokenizer is None:
        return len(text.split())
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return len(ids)
    except Exception:
        return len(text.split())


def _extract_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        return str(output.get("text", ""))
    if isinstance(output, tuple) and output:
        return _extract_text(output[0])
    sequences = getattr(output, "sequences", output)
    if hasattr(sequences, "detach"):
        sequences = sequences.detach().cpu()
    if hasattr(sequences, "tolist"):
        sequences = sequences.tolist()
    if isinstance(sequences, list) and sequences:
        first = sequences[0]
        if isinstance(first, list):
            return first
    return ""


def _generate_text(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
) -> str:
    """Generate continuation text from a HF model or a plain callable fake."""
    import torch

    is_torch_module = isinstance(model, torch.nn.Module) or hasattr(model, "config")
    if is_torch_module and hasattr(model, "generate"):
        inputs = tokenizer(prompt, return_tensors="pt")
        device = getattr(model, "device", None)
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        sequences = getattr(output, "sequences", output)
        if hasattr(sequences, "detach"):
            sequences = sequences.detach().cpu()
        if hasattr(sequences, "tolist"):
            sequences = sequences.tolist()
        if isinstance(sequences, list) and sequences and isinstance(sequences[0], list):
            input_len = inputs["input_ids"].shape[1]
            new_ids = sequences[0][input_len:]
            return tokenizer.decode(new_ids, skip_special_tokens=True)
        return _extract_text(output)
    if callable(model):
        try:
            output = model(prompt, max_new_tokens=max_new_tokens)
        except TypeError:
            output = model(prompt)
        text = _extract_text(output)
        return text if isinstance(text, str) else str(text)
    raise TypeError(f"unsupported model type: {type(model)!r}")


def _tool_message_pair(call: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"name": call.get("name"), "arguments": call.get("arguments", {})}
            ],
        },
        {
            "role": "tool",
            "name": call.get("name"),
            "content": canonical_json(result),
        },
    ]


def run_generate(
    model: Any,
    tokenizer: Any,
    tickets: Iterable[dict[str, Any]],
    config_name: str,
    max_new_tokens: int = 64,
    max_tool_calls: int = 3,
    **_: Any,
) -> list[dict[str, Any]]:
    """Run a max-2-turn tool-calling loop over tickets and return rows."""
    rows: list[dict[str, Any]] = []
    for ticket in tickets:
        ticket_id = str(ticket.get("id", ""))
        start = time.perf_counter()
        try:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ticket.get("message", "")},
            ]
            prompt = build_prompt(ticket, tokenizer)
            prompt_tokens = _count_tokens(tokenizer, prompt)
            response_tokens = 0

            gen1 = _generate_text(model, tokenizer, prompt, max_new_tokens)
            response_tokens += _count_tokens(tokenizer, gen1)
            parsed1 = parse_generation(gen1)
            calls = parsed1["tool_calls"][:max_tool_calls]
            errors: list[str] = []
            if parsed1["parse_error"]:
                errors.append(parsed1["parse_error"])

            if calls:
                for call in calls:
                    result = run_tool(call["name"], call["arguments"])
                    messages.extend(_tool_message_pair(call, result))
                prompt2 = render_messages(messages, tokenizer, add_generation_prompt=True)
                prompt_tokens += _count_tokens(tokenizer, prompt2)
                gen2 = _generate_text(model, tokenizer, prompt2, max_new_tokens)
                response_tokens += _count_tokens(tokenizer, gen2)
                parsed2 = parse_generation(gen2)
                reply = parsed2["reply"]
                if parsed2["parse_error"]:
                    errors.append(parsed2["parse_error"])
            else:
                reply = parsed1["reply"]

            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            meta = {
                "latency_ms": latency_ms,
                "prompt_tokens": prompt_tokens,
                "response_tokens": response_tokens,
                "error": "; ".join(errors) if errors else None,
            }
            rows.append(
                write_prediction_row(
                    ticket_id,
                    config_name,
                    {"tool_calls": calls, "reply": reply},
                    reply,
                    meta,
                )
            )
        except Exception as exc:  # noqa: BLE001 - eval rows capture failures
            meta = {
                "latency_ms": None,
                "prompt_tokens": None,
                "response_tokens": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
            rows.append(
                write_prediction_row(
                    ticket_id,
                    config_name,
                    {"tool_calls": [], "reply": ""},
                    "",
                    meta,
                )
            )
    return rows


def score_predictions(
    tickets_path: str | Path,
    predictions_path: str | Path,
    report_out: str | Path,
    markdown: bool = True,
    orders_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score predictions with Project A's harness and write the report."""
    orders = DEFAULT_ORDERS_PATH if orders_path is None else orders_path
    summary = build_summary(tickets_path, predictions_path, orders)
    out_path = Path(report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    markdown_dir = out_path.parent
    markdown_text = None
    if markdown:
        run_name = out_path.stem or "run"
        markdown_text = format_markdown({run_name: summary})
        out_path.with_suffix(".md").write_text(markdown_text, encoding="utf-8")
    summary = dict(summary)
    summary["report_path"] = str(out_path)
    if markdown_text is not None:
        summary["markdown_path"] = str(out_path.with_suffix(".md"))
    return summary
