"""Chat-format builders for SFT traces and eval prompts.

All rendering goes through the tokenizer's own `apply_chat_template` so the
training format and the inference prompt stay in lockstep.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

from tools.fixtures import canonical_json

from posttrain.tools import TOOL_SCHEMAS, run_tool

SYSTEM_PROMPT = (
    "You are a helpful customer support assistant. Use the provided tools to "
    "resolve the customer's request, then answer using the tool results."
)

EMPTY_THINK_STUB = "<think>\n\n</think>\n\n"
_ASSISTANT_WITHOUT_THINK_RE = re.compile(r"<\|im_start\|>assistant\n(?!<think>)")


def _normalize_qwen3_non_thinking(rendered: str, tokenizer: Any) -> str:
    """Insert Qwen3's empty think stub after every assistant header when missing.

    With enable_thinking=False, Qwen3's chat template emits `<think>\\n\\n</think>\\n\\n`
    on generation prompts and the final assistant turn, but omits it on intermediate
    tool-call turns. Normalizing keeps SFT, DPO, GRPO and eval prompts in lockstep.
    """
    template = getattr(tokenizer, "chat_template", "")
    if isinstance(template, str) and "enable_thinking" in template:
        return _ASSISTANT_WITHOUT_THINK_RE.sub(
            f"<|im_start|>assistant\n{EMPTY_THINK_STUB}", rendered
        )
    return rendered


def _system_message() -> dict[str, Any]:
    return {"role": "system", "content": SYSTEM_PROMPT}


def final_answer_text(ticket: dict[str, Any]) -> str:
    """Deterministic final assistant reply containing every gold fact."""
    gold = ticket.get("gold") or {}
    facts = [f for f in (gold.get("final_answer_facts") or []) if isinstance(f, str)]
    if facts:
        return "Here is what I found for your request: " + "; ".join(facts) + "."
    if gold.get("should_abstain"):
        return "I have escalated your request to a human support agent for further help."
    return "I have completed your request using the available tools."


def build_sft_trace(ticket: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    """Build a complete multi-turn SFT trace for one train ticket."""
    gold = ticket.get("gold") or {}
    calls = gold.get("tool_calls") or []
    messages: list[dict[str, Any]] = [
        _system_message(),
        {"role": "user", "content": ticket.get("message", "")},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"name": call["name"], "arguments": call["arguments"]}
                for call in calls
            ],
        },
    ]
    for call in calls:
        result = run_tool(call["name"], call["arguments"])
        messages.append(
            {
                "role": "tool",
                "name": call["name"],
                "content": canonical_json(result),
            }
        )
    messages.append({"role": "assistant", "content": final_answer_text(ticket)})
    return {"id": ticket.get("id"), "messages": messages, "gold": gold}


def _hf_messages(messages: list[dict[str, Any]], wrap_function: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        calls = item.get("tool_calls")
        if calls:
            normalized = []
            for call in calls:
                if not isinstance(call, dict):
                    continue
                if wrap_function and "function" not in call:
                    normalized.append(
                        {
                            "type": "function",
                            "function": {
                                "name": call.get("name"),
                                "arguments": call.get("arguments", {}),
                            },
                        }
                    )
                else:
                    normalized.append(call)
            item["tool_calls"] = normalized
        out.append(item)
    return out


def render_messages(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    tools: list[dict[str, Any]] | None = TOOL_SCHEMAS,
    add_generation_prompt: bool = False,
) -> str:
    """Render messages with the tokenizer's chat template (tools included)."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if tools:
        kwargs["tools"] = tools
    template = getattr(tokenizer, "chat_template", "")
    if isinstance(template, str) and "enable_thinking" in template:
        # Qwen3 templates support this flag; keep prompts in non-thinking mode.
        kwargs["enable_thinking"] = False
    try:
        rendered = tokenizer.apply_chat_template(
            _hf_messages(messages, wrap_function=False), **kwargs
        )
        return _normalize_qwen3_non_thinking(rendered, tokenizer)
    except Exception:
        if not any(m.get("tool_calls") for m in messages):
            raise
        # Some templates expect OpenAI-style {"function": {"name", "arguments"}}.
        wrapped = _hf_messages(messages, wrap_function=True)
        try:
            rendered = tokenizer.apply_chat_template(wrapped, **kwargs)
        except Exception:
            if "enable_thinking" not in kwargs:
                raise
            kwargs.pop("enable_thinking", None)
            rendered = tokenizer.apply_chat_template(wrapped, **kwargs)
        return _normalize_qwen3_non_thinking(rendered, tokenizer)


def build_prompt(ticket: dict[str, Any], tokenizer: Any) -> str:
    messages = [
        _system_message(),
        {"role": "user", "content": ticket.get("message", "")},
    ]
    return render_messages(messages, tokenizer, add_generation_prompt=True)


def _load_rows(data: Iterable[dict[str, Any]] | str | Path) -> list[dict[str, Any]]:
    if isinstance(data, (str, Path)):
        rows = []
        with Path(data).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    return list(data)


def _message_hash(message: Any) -> str:
    text = message if isinstance(message, str) else json.dumps(message, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assert_disjoint(
    train: Iterable[dict[str, Any]] | str | Path,
    eval_rows: Iterable[dict[str, Any]] | str | Path,
) -> None:
    """Assert train/eval share neither ticket ids nor message hashes."""
    train_rows = _load_rows(train)
    eval_rows = _load_rows(eval_rows)
    train_ids = {row.get("id") for row in train_rows}
    eval_ids = {row.get("id") for row in eval_rows}
    shared_ids = sorted(i for i in train_ids & eval_ids if i is not None)
    if shared_ids:
        raise AssertionError(f"train/eval shared ticket ids: {shared_ids[:10]}")
    train_hashes = {_message_hash(row.get("message", "")) for row in train_rows}
    eval_hashes = {_message_hash(row.get("message", "")) for row in eval_rows}
    if train_hashes & eval_hashes:
        raise AssertionError("train/eval share message hashes")
