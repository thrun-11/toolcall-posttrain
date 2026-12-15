"""OpenAI-style tool schemas and deterministic simulator dispatch."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from tools import fixtures

ROOT = Path(__file__).resolve().parents[1]
ORDERS_PATH = ROOT / "data" / "fixtures" / "orders.json"
PRODUCTS_PATH = ROOT / "data" / "fixtures" / "products.json"

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order's status, carrier, ETA, items and total.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order id such as ORD-1001.",
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": "Check whether an order is eligible for a refund.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order id."},
                    "reason": {
                        "type": "string",
                        "enum": list(fixtures.REFUND_REASONS),
                        "description": "Customer refund reason.",
                    },
                },
                "required": ["order_id", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search the product catalog by keywords.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Space-separated search keywords.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Escalate the conversation to a human support agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "enum": list(fixtures.ESCALATION_REASONS),
                        "description": "Why the ticket is escalated.",
                    }
                },
                "required": ["reason"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_NAMES: list[str] = [schema["function"]["name"] for schema in TOOL_SCHEMAS]


@lru_cache(maxsize=1)
def _default_orders() -> list[dict[str, Any]]:
    with ORDERS_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def _default_products() -> list[dict[str, Any]]:
    with PRODUCTS_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def order_ids() -> set[str]:
    return {o["order_id"] for o in _default_orders()}


def run_tool(
    name: str,
    arguments: dict[str, Any],
    orders: list[dict[str, Any]] | None = None,
    products: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute one tool call against the deterministic fixtures."""
    orders = _default_orders() if orders is None else orders
    products = _default_products() if products is None else products
    if not isinstance(arguments, dict):
        return {"error": "invalid_arguments", "tool": name}
    try:
        if name == "lookup_order":
            return fixtures.lookup_order(arguments["order_id"], orders)
        if name == "check_refund_eligibility":
            return fixtures.check_refund_eligibility(
                arguments["order_id"], arguments["reason"], orders
            )
        if name == "search_products":
            return fixtures.search_products(arguments["query"], products)
        if name == "escalate_to_human":
            return fixtures.escalate_to_human(arguments["reason"])
    except (KeyError, TypeError) as exc:
        return {"error": "invalid_arguments", "tool": name, "detail": str(exc)}
    return {"error": "unknown_tool", "tool": name}
