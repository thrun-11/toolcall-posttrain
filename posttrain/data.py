"""Dataset builders for SFT, DPO and GRPO with leakage guards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from datasets import Dataset

from posttrain.format import (
    _load_rows,
    assert_disjoint,
    build_prompt,
    build_sft_trace,
    render_messages,
)
from posttrain.reward import build_dpo_pairs

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "data" / "tickets" / "eval.jsonl"


def _guard_train_rows(rows: list[dict[str, Any]], source: Any = None) -> None:
    if isinstance(source, (str, Path)):
        name = Path(source).name
        if name in ("eval.jsonl", "unlabeled.jsonl"):
            raise ValueError(f"refusing to build training data from {name}")
    for row in rows:
        if row.get("split") == "eval" or str(row.get("id", "")).startswith("t-eval-"):
            raise ValueError(f"refusing to use eval ticket {row.get('id')}")
        if row.get("gold") is None:
            raise ValueError(f"ticket {row.get('id')} has no gold label")
    if EVAL_PATH.exists() and rows:
        assert_disjoint(rows, EVAL_PATH)


def _select_rows(
    rows: list[dict[str, Any]],
    limit: int | None,
    max_message_chars: int | None,
) -> list[dict[str, Any]]:
    selected = rows
    if max_message_chars is not None:
        selected = [
            row for row in selected if len(str(row.get("message", ""))) <= max_message_chars
        ]
    if limit is not None:
        selected = selected[: int(limit)]
    return selected


def make_sft_dataset(
    path: str | Path,
    tokenizer: Any,
    limit: int | None = None,
    max_message_chars: int | None = None,
) -> Dataset:
    """Build rendered SFT traces (text column) from train tickets."""
    rows = _load_rows(path)
    _guard_train_rows(rows, path)
    selected = _select_rows(rows, limit, max_message_chars)
    ids: list[str] = []
    texts: list[str] = []
    for ticket in selected:
        trace = build_sft_trace(ticket, tokenizer)
        texts.append(render_messages(trace["messages"], tokenizer))
        ids.append(str(ticket.get("id", "")))
    return Dataset.from_dict({"id": ids, "text": texts})


def make_dpo_dataset(
    tickets: Iterable[dict[str, Any]] | str | Path,
    tokenizer: Any,
    seed: int = 0,
    limit: int | None = None,
    max_tickets: int | None = None,
) -> Dataset:
    """Build a preference dataset with prompt/chosen/rejected text columns."""
    rows = _load_rows(tickets)
    _guard_train_rows(rows, tickets if isinstance(tickets, (str, Path)) else None)
    if max_tickets is not None:
        rows = rows[: int(max_tickets)]
    pairs = build_dpo_pairs(rows, tokenizer, seed=seed)
    if limit is not None:
        pairs = pairs[: int(limit)]
    return Dataset.from_list(
        [
            {"prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]}
            for p in pairs
        ]
    )


def make_grpo_dataset(
    path: str | Path,
    tokenizer: Any,
    limit: int | None = None,
    max_message_chars: int | None = None,
) -> Dataset:
    """Build prompt-only GRPO rows; extra ticket_json feeds the reward fn."""
    rows = _load_rows(path)
    _guard_train_rows(rows, path)
    selected = _select_rows(rows, limit, max_message_chars)
    prompts: list[str] = []
    ticket_jsons: list[str] = []
    ids: list[str] = []
    for ticket in selected:
        prompts.append(build_prompt(ticket, tokenizer))
        ticket_jsons.append(json.dumps(ticket, sort_keys=True))
        ids.append(str(ticket.get("id", "")))
    return Dataset.from_dict(
        {"id": ids, "prompt": prompts, "ticket_json": ticket_jsons}
    )
