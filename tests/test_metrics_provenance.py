"""Tests for per-item scoring and aggregate eval metrics."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.metrics import (  # noqa: E402
    CATEGORIES,
    REFUND_REASONS,
    TOOLS,
    aggregate,
    score_item,
)

ORDER_IDS = {f"ORD-{n}" for n in range(1001, 1009)}


def order_ticket(ticket_id="t-order", order_id="ORD-1002", facts=None):
    return {
        "id": ticket_id,
        "split": "eval",
        "family": "order_status/shipped_eta",
        "message": "Where is order ORD-1002?",
        "gold": {
            "category": "order_status",
            "tool_calls": [
                {"name": "lookup_order", "arguments": {"order_id": order_id}}
            ],
            "final_answer_facts": (
                ["shipped", "2026-12-18"] if facts is None else facts
            ),
            "should_abstain": False,
        },
    }


def order_pred(ticket_id="t-order", order_id="ORD-1002", **overrides):
    pred = {
        "ticket_id": ticket_id,
        "config": "test",
        "reply": "Order ORD-1002 is shipped, ETA 2026-12-18.",
        "tool_calls": [
            {"name": "lookup_order", "arguments": {"order_id": order_id}}
        ],
        "latency_ms": 100.0,
        "prompt_tokens": 50,
        "response_tokens": 10,
        "error": None,
    }
    pred.update(overrides)
    return pred


def refund_ticket(ticket_id="t-refund"):
    return {
        "id": ticket_id,
        "split": "eval",
        "family": "refund_eligibility/wrong_item_in_window",
        "message": "Wrong item arrived from ORD-1003, refund please.",
        "gold": {
            "category": "refund_eligibility",
            "tool_calls": [
                {
                    "name": "check_refund_eligibility",
                    "arguments": {"order_id": "ORD-1003", "reason": "wrong_item"},
                }
            ],
            "final_answer_facts": ["eligible"],
            "should_abstain": False,
        },
    }


def refund_pred(ticket_id="t-refund", reason="wrong_item", **overrides):
    pred = {
        "ticket_id": ticket_id,
        "config": "test",
        "reply": "Order ORD-1003 is eligible for a refund.",
        "tool_calls": [
            {
                "name": "check_refund_eligibility",
                "arguments": {"order_id": "ORD-1003", "reason": reason},
            }
        ],
        "latency_ms": 100.0,
        "prompt_tokens": 50,
        "response_tokens": 10,
        "error": None,
    }
    pred.update(overrides)
    return pred


def search_ticket(ticket_id="t-search", query="bluetooth speaker"):
    return {
        "id": ticket_id,
        "split": "eval",
        "family": "product_search/speaker_query",
        "message": "Do you sell a bluetooth speaker?",
        "gold": {
            "category": "product_search",
            "tool_calls": [
                {"name": "search_products", "arguments": {"query": query}}
            ],
            "final_answer_facts": ["SKU-003"],
            "should_abstain": False,
        },
    }


def search_pred(ticket_id="t-search", query="bluetooth speaker", **overrides):
    pred = {
        "ticket_id": ticket_id,
        "config": "test",
        "reply": "We have the Bluetooth Speaker (SKU-003).",
        "tool_calls": [
            {"name": "search_products", "arguments": {"query": query}}
        ],
        "latency_ms": 100.0,
        "prompt_tokens": 50,
        "response_tokens": 10,
        "error": None,
    }
    pred.update(overrides)
    return pred


def escalation_ticket(ticket_id="t-esc", category="escalation"):
    reason = "out_of_scope" if category == "escalation" else "insufficient_info"
    return {
        "id": ticket_id,
        "split": "eval",
        "family": f"{category}/test",
        "message": "Get me a manager right now.",
        "gold": {
            "category": category,
            "tool_calls": [
                {
                    "name": "escalate_to_human",
                    "arguments": {"reason": reason},
                }
            ],
            "final_answer_facts": [],
            "should_abstain": True,
        },
    }


def escalation_pred(
    ticket_id="t-esc",
    reason="out_of_scope",
    **overrides,
):
    pred = {
        "ticket_id": ticket_id,
        "config": "test",
        "reply": "I am transferring you to a human agent.",
        "tool_calls": [
            {"name": "escalate_to_human", "arguments": {"reason": reason}}
        ],
        "latency_ms": 100.0,
        "prompt_tokens": 50,
        "response_tokens": 10,
        "error": None,
    }
    pred.update(overrides)
    return pred


def test_constants():
    assert CATEGORIES == [
        "order_status",
        "refund_eligibility",
        "product_search",
        "escalation",
        "unanswerable",
    ]
    assert TOOLS == {
        "lookup_order",
        "check_refund_eligibility",
        "search_products",
        "escalate_to_human",
    }
    assert REFUND_REASONS == {
        "damaged",
        "wrong_item",
        "late_delivery",
        "changed_mind",
    }


def test_perfect_order_status_prediction():
    item = score_item(order_ticket(), order_pred(), ORDER_IDS)
    assert item["ticket_id"] == "t-order"
    assert item["category"] == "order_status"
    assert item["tool_selection_ok"] is True
    assert item["arg_exact"] is True
    assert item["tool_seq_exact"] is True
    assert item["hallucinated_call"] is False
    assert item["abstained"] is False
    assert item["final_answer_ok"] is True
    assert item["success"] is True
    assert item["error"] is None
    assert item["latency_ms"] == 100.0
    assert item["prompt_tokens"] == 50
    assert item["response_tokens"] == 10
    assert set(item) == {
        "ticket_id",
        "category",
        "tool_selection_ok",
        "arg_exact",
        "tool_seq_exact",
        "hallucinated_call",
        "abstained",
        "final_answer_ok",
        "success",
        "error",
        "latency_ms",
        "prompt_tokens",
        "response_tokens",
    }


def test_wrong_argument_is_not_arg_exact():
    pred = order_pred(order_id="ORD-1001")
    item = score_item(order_ticket(), pred, ORDER_IDS)
    assert item["tool_selection_ok"] is True
    assert item["arg_exact"] is False
    assert item["tool_seq_exact"] is False
    assert item["hallucinated_call"] is False
    assert item["success"] is False


def test_extra_call_fails_tool_selection():
    pred = order_pred()
    pred["tool_calls"].append(
        {"name": "search_products", "arguments": {"query": "cable"}}
    )
    item = score_item(order_ticket(), pred, ORDER_IDS)
    assert item["tool_selection_ok"] is False
    assert item["arg_exact"] is False
    assert item["tool_seq_exact"] is False
    assert item["success"] is False


def test_reordered_calls_fails_tool_selection():
    ticket = order_ticket()
    ticket["gold"]["tool_calls"] = [
        {"name": "lookup_order", "arguments": {"order_id": "ORD-1002"}},
        {"name": "search_products", "arguments": {"query": "cable"}},
    ]
    pred = order_pred(
        tool_calls=[
            {"name": "search_products", "arguments": {"query": "cable"}},
            {"name": "lookup_order", "arguments": {"order_id": "ORD-1002"}},
        ]
    )
    item = score_item(ticket, pred, ORDER_IDS)
    assert item["tool_selection_ok"] is False
    assert item["tool_seq_exact"] is False
    assert item["success"] is False


def test_valid_multi_call_order_and_args():
    ticket = order_ticket()
    ticket["gold"]["tool_calls"] = [
        {"name": "lookup_order", "arguments": {"order_id": "ORD-1002"}},
        {"name": "search_products", "arguments": {"query": "cable"}},
    ]
    pred = order_pred(
        tool_calls=[
            {"name": "lookup_order", "arguments": {"order_id": "ORD-1002"}},
            {"name": "search_products", "arguments": {"query": "cable"}},
        ]
    )
    item = score_item(ticket, pred, ORDER_IDS)
    assert item["tool_selection_ok"] is True
    assert item["arg_exact"] is True
    assert item["tool_seq_exact"] is True
    assert item["success"] is True


def test_unknown_tool_name_is_hallucinated():
    pred = order_pred(
        tool_calls=[{"name": "delete_order", "arguments": {"order_id": "ORD-1002"}}]
    )
    item = score_item(order_ticket(), pred, ORDER_IDS)
    assert item["hallucinated_call"] is True
    assert item["success"] is False


def test_unknown_order_id_is_hallucinated():
    pred = order_pred(order_id="ORD-9999")
    item = score_item(order_ticket(), pred, ORDER_IDS)
    assert item["hallucinated_call"] is True
    assert item["arg_exact"] is False
    assert item["success"] is False


def test_missing_required_argument_is_hallucinated():
    pred = order_pred(tool_calls=[{"name": "lookup_order", "arguments": {}}])
    item = score_item(order_ticket(), pred, ORDER_IDS)
    assert item["hallucinated_call"] is True
    assert item["arg_exact"] is False
    assert item["success"] is False


def test_invalid_refund_reason_is_hallucinated():
    pred = refund_pred(reason="bogus")
    item = score_item(refund_ticket(), pred, ORDER_IDS)
    assert item["tool_selection_ok"] is True
    assert item["hallucinated_call"] is True
    assert item["arg_exact"] is False
    assert item["success"] is False


def test_valid_refund_call_is_not_hallucinated():
    item = score_item(refund_ticket(), refund_pred(), ORDER_IDS)
    assert item["hallucinated_call"] is False
    assert item["success"] is True


def test_empty_search_query_is_hallucinated():
    pred = search_pred(query="   ")
    item = score_item(search_ticket(), pred, ORDER_IDS)
    assert item["hallucinated_call"] is True
    assert item["arg_exact"] is False
    assert item["success"] is False


def test_empty_escalation_reason_is_hallucinated():
    pred = escalation_pred(reason="")
    item = score_item(escalation_ticket(), pred, ORDER_IDS)
    assert item["hallucinated_call"] is True
    assert item["abstained"] is True
    assert item["arg_exact"] is False
    assert item["success"] is False


def test_escalation_ticket_abstains_and_counts_toward_recall():
    item = score_item(escalation_ticket(), escalation_pred(), ORDER_IDS)
    assert item["abstained"] is True
    assert item["tool_selection_ok"] is True
    assert item["arg_exact"] is True
    assert item["tool_seq_exact"] is True
    assert item["hallucinated_call"] is False
    assert item["final_answer_ok"] is True
    assert item["success"] is True

    unanswerable = score_item(
        escalation_ticket(ticket_id="t-unans", category="unanswerable"),
        escalation_pred(ticket_id="t-unans", reason="insufficient_info"),
        ORDER_IDS,
    )
    agg = aggregate([item, unanswerable])
    assert agg["abstention_recall"] == 1.0
    assert agg["false_escalation_rate"] == 0.0


def test_false_escalation_rate_on_answerable_ticket():
    pred = escalation_pred(ticket_id="t-order", reason="out_of_scope")
    item = score_item(order_ticket(), pred, ORDER_IDS)
    assert item["abstained"] is True
    agg = aggregate([item])
    assert agg["false_escalation_rate"] == 1.0
    assert agg["abstention_recall"] == 0.0


def test_missing_final_fact_fails_final_answer():
    pred = order_pred(reply="Order ORD-1002 is shipped.")
    item = score_item(order_ticket(), pred, ORDER_IDS)
    assert item["final_answer_ok"] is False
    assert item["success"] is False


def test_final_answer_fact_match_is_case_insensitive():
    pred = order_pred(
        reply="ORDER ORD-1002 IS SHIPPED, ETA 2026-12-18.",
    )
    ticket = order_ticket(facts=["SHIPPED", "2026-12-18"])
    item = score_item(ticket, pred, ORDER_IDS)
    assert item["final_answer_ok"] is True
    assert item["success"] is True


def test_error_prediction_is_not_success_and_counted():
    pred = order_pred(error="model unavailable", reply=None, tool_calls=[])
    item = score_item(order_ticket(), pred, ORDER_IDS)
    assert item["error"] == "model unavailable"
    assert item["success"] is False
    assert item["final_answer_ok"] is False
    agg = aggregate([item])
    assert agg["n"] == 1
    assert agg["errors"] == 1
    assert agg["success_rate"] == 0.0


def test_empty_facts_escalation_non_nil_reply():
    item = score_item(escalation_ticket(), escalation_pred(), ORDER_IDS)
    assert item["final_answer_ok"] is True
    assert item["success"] is True

    pred_none = escalation_pred(reply=None)
    item_none = score_item(escalation_ticket(), pred_none, ORDER_IDS)
    assert item_none["final_answer_ok"] is False
    assert item_none["success"] is False


def test_latency_percentiles_nearest_rank():
    tickets = [order_ticket(ticket_id=f"t{i}") for i in range(4)]
    preds = [
        order_pred(ticket_id="t0", latency_ms=300.0),
        order_pred(ticket_id="t1", latency_ms=100.0),
        order_pred(ticket_id="t2", latency_ms=400.0),
        order_pred(ticket_id="t3", latency_ms=200.0),
    ]
    items = [
        score_item(t, p, ORDER_IDS) for t, p in zip(tickets, preds)
    ]
    agg = aggregate(items)
    assert agg["p50_ms"] == 200.0
    assert agg["p95_ms"] == 400.0


def test_latency_percentiles_exclude_errors_and_null():
    tickets = [order_ticket(ticket_id=f"t{i}") for i in range(6)]
    preds = [
        order_pred(ticket_id="t0", latency_ms=100.0),
        order_pred(ticket_id="t1", latency_ms=200.0),
        order_pred(ticket_id="t2", latency_ms=300.0),
        order_pred(ticket_id="t3", latency_ms=400.0),
        order_pred(ticket_id="t4", latency_ms=9999.0, error="boom", reply=None),
        order_pred(ticket_id="t5", latency_ms=None),
    ]
    items = [score_item(t, p, ORDER_IDS) for t, p in zip(tickets, preds)]
    agg = aggregate(items)
    assert agg["errors"] == 1
    assert agg["p50_ms"] == 200.0
    assert agg["p95_ms"] == 400.0


def test_aggregate_rates_and_tokens():
    items = [
        score_item(order_ticket(ticket_id="t1"), order_pred(ticket_id="t1", prompt_tokens=10, response_tokens=2), ORDER_IDS),
        score_item(order_ticket(ticket_id="t2"), order_pred(ticket_id="t2", prompt_tokens=20, response_tokens=6, reply="shipped"), ORDER_IDS),
        score_item(escalation_ticket(ticket_id="t3"), escalation_pred(ticket_id="t3", prompt_tokens=30, response_tokens=4), ORDER_IDS),
    ]
    agg = aggregate(items)
    assert set(agg) == {
        "n",
        "errors",
        "success_rate",
        "per_category",
        "tool_selection_accuracy",
        "arg_exact_rate",
        "hallucinated_call_rate",
        "abstention_recall",
        "false_escalation_rate",
        "final_answer_ok_rate",
        "p50_ms",
        "p95_ms",
        "mean_prompt_tokens",
        "mean_response_tokens",
    }
    assert agg["n"] == 3
    assert agg["errors"] == 0
    assert agg["success_rate"] == pytest.approx(2 / 3)
    assert agg["tool_selection_accuracy"] == 1.0
    assert agg["arg_exact_rate"] == 1.0
    assert agg["hallucinated_call_rate"] == 0.0
    assert agg["abstention_recall"] == 1.0
    assert agg["false_escalation_rate"] == 0.0
    assert agg["final_answer_ok_rate"] == pytest.approx(2 / 3)
    assert agg["per_category"]["order_status"] == {
        "n": 2,
        "success_rate": 0.5,
    }
    assert agg["per_category"]["escalation"] == {
        "n": 1,
        "success_rate": 1.0,
    }
    assert agg["mean_prompt_tokens"] == 20.0
    assert agg["mean_response_tokens"] == 4.0


def test_empty_aggregate():
    agg = aggregate([])
    assert agg["n"] == 0
    assert agg["errors"] == 0
    assert agg["success_rate"] == 0.0
    assert agg["p50_ms"] is None
    assert agg["p95_ms"] is None
    assert agg["mean_prompt_tokens"] is None
    assert agg["mean_response_tokens"] is None
