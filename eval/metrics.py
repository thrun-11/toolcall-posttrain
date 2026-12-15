"""Pure per-item scoring and aggregate metrics for support-agent eval runs."""

from __future__ import annotations

import math
from typing import Any

CATEGORIES = [
    "order_status",
    "refund_eligibility",
    "product_search",
    "escalation",
    "unanswerable",
]
TOOLS = {
    "lookup_order",
    "check_refund_eligibility",
    "search_products",
    "escalate_to_human",
}
REFUND_REASONS = {
    "damaged",
    "wrong_item",
    "late_delivery",
    "changed_mind",
}
ABSTAIN_CATEGORIES = {"escalation", "unanswerable"}


def _pred_tool_calls(pred: dict) -> list:
    calls = pred.get("tool_calls")
    return calls if isinstance(calls, list) else []


def _call_name(call: Any) -> Any:
    return call.get("name") if isinstance(call, dict) else None


def _call_arguments(call: Any) -> Any:
    return call.get("arguments") if isinstance(call, dict) else None


def _is_hallucinated_call(call: Any, order_ids: set[str]) -> bool:
    """True when a call is malformed: unknown tool, missing/invalid required arg,
    unknown order id, invalid refund reason, or empty query/reason."""
    if not isinstance(call, dict):
        return True
    name = call.get("name")
    args = call.get("arguments")
    if name not in TOOLS or not isinstance(args, dict):
        return True
    if name == "lookup_order":
        order_id = args.get("order_id")
        return not (isinstance(order_id, str) and order_id in order_ids)
    if name == "check_refund_eligibility":
        order_id = args.get("order_id")
        reason = args.get("reason")
        return not (
            isinstance(order_id, str)
            and order_id in order_ids
            and isinstance(reason, str)
            and reason in REFUND_REASONS
        )
    if name == "search_products":
        query = args.get("query")
        return not (isinstance(query, str) and query.strip() != "")
    if name == "escalate_to_human":
        reason = args.get("reason")
        return not (isinstance(reason, str) and reason.strip() != "")
    return True


def score_item(ticket: dict, pred: dict, order_ids: set[str]) -> dict:
    """Score one prediction against one gold ticket."""
    gold = ticket["gold"]
    gold_calls = gold.get("tool_calls") or []
    pred_calls = _pred_tool_calls(pred)

    gold_names = [_call_name(call) for call in gold_calls]
    pred_names = [_call_name(call) for call in pred_calls]

    tool_selection_ok = pred_names == gold_names
    if tool_selection_ok and len(pred_calls) == len(gold_calls):
        arg_exact = all(
            isinstance(_call_arguments(p), dict)
            and _call_arguments(p) == _call_arguments(g)
            for p, g in zip(pred_calls, gold_calls)
        )
    else:
        arg_exact = False
    tool_seq_exact = tool_selection_ok and arg_exact

    hallucinated_call = any(
        _is_hallucinated_call(call, order_ids) for call in pred_calls
    )
    abstained = any(
        _call_name(call) == "escalate_to_human" for call in pred_calls
    )

    reply = pred.get("reply")
    facts = gold.get("final_answer_facts") or []
    if isinstance(reply, str):
        reply_lower = reply.lower()
        final_answer_ok = all(
            isinstance(fact, str) and fact.lower() in reply_lower
            for fact in facts
        )
    else:
        final_answer_ok = False

    error = pred.get("error")
    success = (
        tool_seq_exact
        and final_answer_ok
        and not hallucinated_call
        and error is None
    )

    return {
        "ticket_id": ticket.get("id", pred.get("ticket_id")),
        "category": gold.get("category"),
        "tool_selection_ok": tool_selection_ok,
        "arg_exact": arg_exact,
        "tool_seq_exact": tool_seq_exact,
        "hallucinated_call": hallucinated_call,
        "abstained": abstained,
        "final_answer_ok": final_answer_ok,
        "success": success,
        "error": error,
        "latency_ms": pred.get("latency_ms"),
        "prompt_tokens": pred.get("prompt_tokens"),
        "response_tokens": pred.get("response_tokens"),
    }


def _rate(items: list[dict], key: str) -> float:
    if not items:
        return 0.0
    return sum(1 for item in items if item.get(key)) / len(items)


def _percentile(values: list[float], p: int) -> float | None:
    """Nearest-rank percentile: index ceil(p/100 * n) - 1 clamped to 0."""
    if not values:
        return None
    ordered = sorted(values)
    index = math.ceil((p * len(ordered)) / 100) - 1
    index = max(0, min(index, len(ordered) - 1))
    return ordered[index]


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def aggregate(items: list[dict]) -> dict:
    """Aggregate scored items into report-level metrics."""
    n = len(items)
    errors = sum(1 for item in items if item.get("error") is not None)

    categories = list(CATEGORIES)
    for item in items:
        category = item.get("category")
        if category not in categories:
            categories.append(category)

    per_category = {}
    for category in categories:
        cat_items = [item for item in items if item.get("category") == category]
        count = len(cat_items)
        per_category[category] = {
            "n": count,
            "success_rate": (
                sum(1 for item in cat_items if item.get("success")) / count
                if count
                else 0.0
            ),
        }

    abstain_items = [
        item for item in items if item.get("category") in ABSTAIN_CATEGORIES
    ]
    answerable_items = [
        item for item in items if item.get("category") not in ABSTAIN_CATEGORIES
    ]

    latencies = [
        item["latency_ms"]
        for item in items
        if item.get("error") is None and item.get("latency_ms") is not None
    ]
    prompt_tokens = [
        item["prompt_tokens"]
        for item in items
        if item.get("prompt_tokens") is not None
    ]
    response_tokens = [
        item["response_tokens"]
        for item in items
        if item.get("response_tokens") is not None
    ]

    return {
        "n": n,
        "errors": errors,
        "success_rate": _rate(items, "success"),
        "per_category": per_category,
        "tool_selection_accuracy": _rate(items, "tool_selection_ok"),
        "arg_exact_rate": _rate(items, "arg_exact"),
        "hallucinated_call_rate": _rate(items, "hallucinated_call"),
        "abstention_recall": _rate(abstain_items, "abstained"),
        "false_escalation_rate": _rate(answerable_items, "abstained"),
        "final_answer_ok_rate": _rate(items, "final_answer_ok"),
        "p50_ms": _percentile(latencies, 50),
        "p95_ms": _percentile(latencies, 95),
        "mean_prompt_tokens": _mean(prompt_tokens),
        "mean_response_tokens": _mean(response_tokens),
    }
