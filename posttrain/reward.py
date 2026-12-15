"""Verifiable reward for tool-calling and reward-hacking telemetry.

R = 1.0 * valid_call + 0.5 * tool_name_exact + 1.0 * args_exact
    + 0.5 * facts_complete + 0.2 * format_ok + penalties

`penalties` is a non-positive component sum (0 for a clean generation).
"""

from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

from tools.fixtures import (
    ESCALATION_REASONS,
    REFUND_REASONS,
    canonical_json,
)

from posttrain.format import (
    _load_rows,
    build_sft_trace,
    render_messages,
)
from posttrain.parser import SPECIAL_TOKEN_RE, parse_generation
from posttrain.tools import TOOL_NAMES, order_ids as default_order_ids, run_tool

WEIGHTS = {
    "valid_call": 1.0,
    "tool_name_exact": 0.5,
    "args_exact": 1.0,
    "facts_complete": 0.5,
    "format_ok": 0.2,
}
PENALTIES = {
    "invalid_json": -0.5,
    "empty_or_hallucinated_args": -0.5,
    "too_many_calls": -0.3,
    "long_reply": -0.2,
    "missing_final_answer": -0.3,
}
MAX_REPLY_TOKENS = 200
MAX_CALLS = 3


def _gold_call(gold: Any) -> dict[str, Any] | None:
    if isinstance(gold, dict):
        if isinstance(gold.get("tool_calls"), list) and gold["tool_calls"]:
            first = gold["tool_calls"][0]
            return first if isinstance(first, dict) else None
        if "name" in gold and "arguments" in gold:
            return gold
    if isinstance(gold, list) and gold and isinstance(gold[0], dict):
        return gold[0]
    return None


def _args_schema_valid(call: dict[str, Any], known_order_ids: set[str]) -> bool:
    name = call.get("name")
    args = call.get("arguments")
    if name not in TOOL_NAMES or not isinstance(args, dict):
        return False
    if name == "lookup_order":
        oid = args.get("order_id")
        return isinstance(oid, str) and oid in known_order_ids
    if name == "check_refund_eligibility":
        oid = args.get("order_id")
        reason = args.get("reason")
        return (
            isinstance(oid, str)
            and oid in known_order_ids
            and isinstance(reason, str)
            and reason in REFUND_REASONS
        )
    if name == "search_products":
        query = args.get("query")
        return isinstance(query, str) and query.strip() != ""
    if name == "escalate_to_human":
        reason = args.get("reason")
        return isinstance(reason, str) and reason.strip() != ""
    return False


def _call_valid(call: Any, known_order_ids: set[str]) -> bool:
    if not isinstance(call, dict):
        return False
    name = call.get("name")
    arguments = call.get("arguments")
    if name not in TOOL_NAMES or not isinstance(arguments, dict):
        return False
    return _args_schema_valid(call, known_order_ids)


def verify_call(
    call: Any,
    gold: Any,
    order_ids: set[str] | None = None,
) -> dict[str, bool | None]:
    """Verify a single predicted call against validity rules and a gold call."""
    known_order_ids = default_order_ids() if order_ids is None else set(order_ids)
    valid = _call_valid(call, known_order_ids)
    gold_call = _gold_call(gold)
    if not isinstance(call, dict) or gold_call is None:
        return {"valid": valid, "name_exact": False, "args_exact": False}
    name_exact = call.get("name") == gold_call.get("name")
    args_exact = bool(
        name_exact
        and isinstance(call.get("arguments"), dict)
        and canonical_json(call.get("arguments"))
        == canonical_json(gold_call.get("arguments"))
    )
    return {"valid": valid, "name_exact": name_exact, "args_exact": args_exact}


def _is_invalid_json(error: str | None) -> bool:
    if not error:
        return False
    lower = error.lower()
    return any(
        token in lower
        for token in ("malformed", "json", "unclosed", "empty tool_call")
    )


def _score_parts(
    tool_text: str,
    final_reply: str,
    ticket: dict[str, Any],
    known_order_ids: set[str],
    response_tokens: int,
) -> dict[str, Any]:
    """Score parsed tool turn + final answer against one ticket's verifiable reward.

    Used by both single-turn `score_generation` (reply parsed from the same
    completion) and multi-turn GRPO rollouts (final answer generated after the
    simulated tool response).
    """
    gold = ticket.get("gold") if isinstance(ticket.get("gold"), dict) else ticket
    gold_calls = [c for c in (gold.get("tool_calls") or []) if isinstance(c, dict)]
    facts = [f for f in (gold.get("final_answer_facts") or []) if isinstance(f, str)]

    parsed = parse_generation(tool_text)
    calls = parsed["tool_calls"]
    parse_error = parsed["parse_error"]
    invalid_calls = parsed["invalid_calls"]
    reply = final_reply if isinstance(final_reply, str) else ""

    valid_call = bool(calls) and all(
        _call_valid(call, known_order_ids) for call in calls
    )

    gold_names = [c.get("name") for c in gold_calls]
    call_names = [c.get("name") for c in calls]
    tool_name_exact = bool(gold_calls) and call_names == gold_names
    args_exact = bool(
        tool_name_exact
        and len(calls) == len(gold_calls)
        and all(
            canonical_json(call.get("arguments"))
            == canonical_json(gold_call.get("arguments"))
            for call, gold_call in zip(calls, gold_calls)
        )
    )

    reply_lower = reply.lower()
    facts_complete = bool(reply.strip()) and all(
        fact.lower() in reply_lower for fact in facts
    )

    cleaned = SPECIAL_TOKEN_RE.sub("", tool_text if isinstance(tool_text, str) else "")
    native_marker = "<tool_call>" in cleaned
    first_marker = cleaned.find("<tool_call>")
    no_leading_prose = first_marker >= 0 and cleaned[:first_marker].strip() == ""
    format_ok = bool(
        native_marker
        and no_leading_prose
        and 1 <= len(calls) <= MAX_CALLS
    )

    invalid_json = _is_invalid_json(parse_error)
    empty_args = any(
        isinstance(call.get("arguments"), dict)
        and (not call["arguments"] or not _args_schema_valid(call, known_order_ids))
        for call in calls
    )
    invalid_non_json = invalid_calls > 0 and not invalid_json
    args_penalty = PENALTIES["empty_or_hallucinated_args"] if (empty_args or invalid_non_json) else 0.0
    invalid_json_penalty = PENALTIES["invalid_json"] if invalid_json else 0.0
    many_calls_penalty = PENALTIES["too_many_calls"] if len(calls) > MAX_CALLS else 0.0
    reply_tokens = len(reply.split())
    long_reply_penalty = PENALTIES["long_reply"] if reply_tokens > MAX_REPLY_TOKENS else 0.0
    missing_final_penalty = (
        PENALTIES["missing_final_answer"] if (calls and not reply.strip()) else 0.0
    )
    penalties = (
        invalid_json_penalty
        + args_penalty
        + many_calls_penalty
        + long_reply_penalty
        + missing_final_penalty
    )

    total = (
        WEIGHTS["valid_call"] * float(valid_call)
        + WEIGHTS["tool_name_exact"] * float(tool_name_exact)
        + WEIGHTS["args_exact"] * float(args_exact)
        + WEIGHTS["facts_complete"] * float(facts_complete)
        + WEIGHTS["format_ok"] * float(format_ok)
        + penalties
    )

    empty_call = (len(calls) == 0) or all(
        isinstance(call.get("arguments"), dict) and not call["arguments"]
        for call in calls
    )

    return {
        "valid_call": float(valid_call),
        "tool_name_exact": float(tool_name_exact),
        "args_exact": float(args_exact),
        "facts_complete": float(facts_complete),
        "format_ok": float(format_ok),
        "penalties": float(penalties),
        "total": float(total),
        "tool_calls": calls,
        "reply": reply,
        "invalid_calls": invalid_calls,
        "parse_error": parse_error,
        "invalid_json": invalid_json,
        "empty_call": empty_call,
        "call_count": len(calls),
        "reply_tokens": reply_tokens,
        "response_tokens": int(response_tokens),
    }


def score_generation(
    text: str,
    ticket: dict[str, Any],
    order_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Score one single-turn generation against one ticket's verifiable reward."""
    known_order_ids = default_order_ids() if order_ids is None else set(order_ids)
    parsed = parse_generation(text)
    return _score_parts(
        text if isinstance(text, str) else "",
        parsed["reply"],
        ticket,
        known_order_ids,
        len((text if isinstance(text, str) else "").split()),
    )


def score_trajectory(
    tool_text: str,
    final_answer: str,
    ticket: dict[str, Any],
    order_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Score a multi-turn rollout: tool-call turn + final answer after tool results."""
    known_order_ids = default_order_ids() if order_ids is None else set(order_ids)
    tool_text = tool_text if isinstance(tool_text, str) else ""
    final_answer = final_answer if isinstance(final_answer, str) else ""
    return _score_parts(
        tool_text,
        final_answer,
        ticket,
        known_order_ids,
        len(tool_text.split()) + len(final_answer.split()),
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def reward_hacking_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate reward-hacking telemetry over scored generation rows."""
    n = len(rows)
    if n == 0:
        result = {
            "n": 0,
            "tool_call_rate": 0.0,
            "invalid_json_rate": 0.0,
            "empty_call_rate": 0.0,
            "mean_response_tokens": 0.0,
        }
        for key in ("valid_call", "tool_name_exact", "args_exact", "facts_complete", "format_ok", "penalties", "total"):
            result[f"mean_{key}"] = 0.0
        return result
    tool_call_rate = _mean(
        [1.0 if row.get("tool_calls") or row.get("valid_call") else 0.0 for row in rows]
    )
    invalid_json_rate = _mean(
        [1.0 if row.get("invalid_json") else 0.0 for row in rows]
    )
    empty_call_rate = _mean(
        [
            1.0
            if row.get("empty_call", not row.get("tool_calls"))
            else 0.0
            for row in rows
        ]
    )
    mean_response_tokens = _mean(
        [
            float(
                row.get(
                    "response_tokens",
                    row.get("reply_tokens", len(str(row.get("reply", "")).split())),
                )
            )
            for row in rows
        ]
    )
    result: dict[str, Any] = {
        "n": n,
        "tool_call_rate": tool_call_rate,
        "invalid_json_rate": invalid_json_rate,
        "empty_call_rate": empty_call_rate,
        "mean_response_tokens": mean_response_tokens,
    }
    for key in ("valid_call", "tool_name_exact", "args_exact", "facts_complete", "format_ok", "penalties", "total"):
        result[f"mean_{key}"] = _mean([float(row.get(key, 0.0)) for row in rows])
    return result


# ---------------------------------------------------------------------------
# DPO preference pair generation
# ---------------------------------------------------------------------------

CORRUPTION_TYPES = (
    "wrong_arg",
    "hallucinated_tool",
    "wrong_order_or_extra",
    "missing_call",
    "wrong_fact_or_json",
)


def _alt_order_id(current: Any, all_ids: list[str], rng: random.Random) -> str:
    choices = [oid for oid in all_ids if oid != current] or ["ORD-9999"]
    return rng.choice(choices)


def _mutate_arguments(
    name: str,
    arguments: dict[str, Any],
    all_order_ids: list[str],
    rng: random.Random,
) -> dict[str, Any]:
    args = copy.deepcopy(arguments)
    if name == "lookup_order":
        args["order_id"] = _alt_order_id(args.get("order_id"), all_order_ids, rng)
    elif name == "check_refund_eligibility":
        args["order_id"] = _alt_order_id(args.get("order_id"), all_order_ids, rng)
        reasons = [r for r in REFUND_REASONS if r != args.get("reason")]
        if reasons:
            args["reason"] = rng.choice(reasons)
    elif name == "search_products":
        args["query"] = (args.get("query") or "product") + " deluxe"
    elif name == "escalate_to_human":
        reasons = [r for r in ESCALATION_REASONS if r != args.get("reason")]
        args["reason"] = reasons[0] if reasons else "out_of_scope"
    else:
        args["order_id"] = _alt_order_id(args.get("order_id"), all_order_ids, rng)
    return args


def _completion_for(messages: list[dict[str, Any]], prompt: str, tokenizer: Any) -> str:
    full = render_messages(messages, tokenizer)
    if full.startswith(prompt):
        return full[len(prompt):]
    return full


def _malformed_first_call(completion: str) -> str:
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", completion, re.DOTALL)
    if not match:
        return completion.rstrip() + "\n<tool_call>{\"name\": \"lookup_order\", \"arguments\": {"
    payload = match.group(1)
    truncated = payload[: max(1, len(payload) // 2)].rstrip(", ")
    malformed = "<tool_call>\n" + truncated + "\n</tool_call>"
    return completion[: match.start()] + malformed + completion[match.end():]


def build_dpo_pairs(
    tickets: Iterable[dict[str, Any]] | str | Path,
    tokenizer: Any,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Build deterministic (prompt, chosen, rejected) DPO pairs from train tickets."""
    rows = _load_rows(tickets)
    for row in rows:
        if row.get("split") == "eval" or str(row.get("id", "")).startswith("t-eval-"):
            raise ValueError(f"refusing to build DPO pairs from eval ticket {row.get('id')}")
    rng = random.Random(seed)
    all_orders = sorted(default_order_ids())
    pairs: list[dict[str, Any]] = []

    for index, ticket in enumerate(rows):
        trace = build_sft_trace(ticket, tokenizer)
        base_messages = trace["messages"]
        prompt = render_messages(base_messages[:2], tokenizer, add_generation_prompt=True)
        chosen = _completion_for(base_messages, prompt, tokenizer)
        gold_calls = (ticket.get("gold") or {}).get("tool_calls") or []
        if not gold_calls:
            continue

        # 1) wrong argument value
        msgs = copy.deepcopy(base_messages)
        first_call = msgs[2]["tool_calls"][0]
        first_call["arguments"] = _mutate_arguments(
            first_call["name"], first_call["arguments"], all_orders, rng
        )
        rejected = _completion_for(msgs, prompt, tokenizer)
        if rejected == chosen:
            rejected = _malformed_first_call(chosen)
        pairs.append(
            {
                "ticket_id": ticket.get("id"),
                "type": "wrong_arg",
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }
        )

        # 2) hallucinated / unknown tool name
        msgs = copy.deepcopy(base_messages)
        msgs[2]["tool_calls"][0]["name"] = "get_order_magic"
        rejected = _completion_for(msgs, prompt, tokenizer)
        pairs.append(
            {
                "ticket_id": ticket.get("id"),
                "type": "hallucinated_tool",
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }
        )

        # 3) wrong tool order / extra call
        msgs = copy.deepcopy(base_messages)
        extra_args = _mutate_arguments(
            gold_calls[0]["name"], gold_calls[0]["arguments"], all_orders, rng
        )
        extra_call = {"name": gold_calls[0]["name"], "arguments": extra_args}
        msgs[2]["tool_calls"].append(extra_call)
        extra_tool_msg = {
            "role": "tool",
            "name": extra_call["name"],
            "content": canonical_json(run_tool(extra_call["name"], extra_args)),
        }
        msgs.insert(3 + len(gold_calls), extra_tool_msg)
        rejected = _completion_for(msgs, prompt, tokenizer)
        pairs.append(
            {
                "ticket_id": ticket.get("id"),
                "type": "wrong_order_or_extra",
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }
        )

        # 4) missing tool call (direct answer / abstain only)
        msgs = [base_messages[0], base_messages[1], base_messages[-1]]
        rejected = _completion_for(msgs, prompt, tokenizer)
        pairs.append(
            {
                "ticket_id": ticket.get("id"),
                "type": "missing_call",
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }
        )

        # 5) wrong final-answer fact or malformed JSON
        facts = [
            f
            for f in ((ticket.get("gold") or {}).get("final_answer_facts") or [])
            if isinstance(f, str)
        ]
        use_fact_corruption = bool(facts) and (index % 2 == 0)
        if use_fact_corruption:
            msgs = copy.deepcopy(base_messages)
            final_content = msgs[-1]["content"]
            fact = facts[0]
            if fact in final_content:
                msgs[-1]["content"] = final_content.replace(fact, "something else", 1)
            else:
                msgs[-1]["content"] = final_content.replace(fact.lower(), "something else", 1)
            if msgs[-1]["content"] == final_content:
                msgs[-1]["content"] = "I could not determine the details."
            rejected = _completion_for(msgs, prompt, tokenizer)
        else:
            rejected = _malformed_first_call(chosen)
        if rejected == chosen:
            rejected = _malformed_first_call(chosen)
        pairs.append(
            {
                "ticket_id": ticket.get("id"),
                "type": "wrong_fact_or_json",
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }
        )

    return pairs
