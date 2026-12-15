"""Hand-authored domain fixtures and deterministic support-agent rules.

The Swift ToolSimulator mirrors these rules exactly; `data/fixtures/tool_cases.json`
pins the parity between the two implementations.

All fixture strings are ASCII and contain no slash so canonical JSON is
byte-identical between Python `json.dumps` and Swift `JSONSerialization`.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Iterable

AS_OF_DATE = "2026-12-15"
RETURN_WINDOW_DAYS = 30

REFUND_REASONS = ("damaged", "wrong_item", "late_delivery", "changed_mind")
ESCALATION_REASONS = ("out_of_scope", "insufficient_info")

PRODUCTS: list[dict[str, Any]] = [
    {
        "sku": "SKU-001",
        "name": "Wireless Earbuds",
        "category": "audio",
        "price": 79,
        "in_stock": True,
    },
    {
        "sku": "SKU-002",
        "name": "Noise Cancelling Headphones",
        "category": "audio",
        "price": 249,
        "in_stock": True,
    },
    {
        "sku": "SKU-003",
        "name": "Bluetooth Speaker",
        "category": "audio",
        "price": 59,
        "in_stock": True,
    },
    {
        "sku": "SKU-004",
        "name": "USB-C Charger",
        "category": "chargers",
        "price": 39,
        "in_stock": True,
    },
    {
        "sku": "SKU-005",
        "name": "Wireless Charging Pad",
        "category": "chargers",
        "price": 29,
        "in_stock": True,
    },
    {
        "sku": "SKU-006",
        "name": "Phone Case",
        "category": "cases",
        "price": 19,
        "in_stock": True,
    },
    {
        "sku": "SKU-007",
        "name": "Screen Protector",
        "category": "cases",
        "price": 15,
        "in_stock": True,
    },
    {
        "sku": "SKU-008",
        "name": "Mechanical Keyboard",
        "category": "accessories",
        "price": 119,
        "in_stock": True,
    },
    {
        "sku": "SKU-009",
        "name": "Wireless Mouse",
        "category": "accessories",
        "price": 45,
        "in_stock": False,
    },
    {
        "sku": "SKU-010",
        "name": "Fitness Tracker",
        "category": "wearables",
        "price": 99,
        "in_stock": True,
    },
    {
        "sku": "SKU-011",
        "name": "Smart Watch",
        "category": "wearables",
        "price": 199,
        "in_stock": True,
    },
    {
        "sku": "SKU-012",
        "name": "USB-C Cable",
        "category": "cables",
        "price": 12,
        "in_stock": True,
    },
]

ORDERS: list[dict[str, Any]] = [
    {
        "order_id": "ORD-1001",
        "status": "processing",
        "carrier": "UPS",
        "eta": "2026-12-19",
        "items": [
            {"sku": "SKU-001", "name": "Wireless Earbuds", "qty": 1},
            {"sku": "SKU-012", "name": "USB-C Cable", "qty": 1},
        ],
        "total": 91,
        "ordered_on": "2026-12-13",
        "delivered_on": None,
        "final_sale": False,
    },
    {
        "order_id": "ORD-1002",
        "status": "shipped",
        "carrier": "FedEx",
        "eta": "2026-12-18",
        "items": [{"sku": "SKU-002", "name": "Noise Cancelling Headphones", "qty": 1}],
        "total": 249,
        "ordered_on": "2026-12-12",
        "delivered_on": None,
        "final_sale": False,
    },
    {
        "order_id": "ORD-1003",
        "status": "delivered",
        "carrier": "UPS",
        "eta": None,
        "items": [{"sku": "SKU-004", "name": "USB-C Charger", "qty": 2}],
        "total": 78,
        "ordered_on": "2026-12-01",
        "delivered_on": "2026-12-05",
        "final_sale": False,
    },
    {
        "order_id": "ORD-1004",
        "status": "delivered",
        "carrier": "USPS",
        "eta": None,
        "items": [{"sku": "SKU-008", "name": "Mechanical Keyboard", "qty": 1}],
        "total": 119,
        "ordered_on": "2026-10-28",
        "delivered_on": "2026-11-01",
        "final_sale": False,
    },
    {
        "order_id": "ORD-1005",
        "status": "delivered",
        "carrier": "FedEx",
        "eta": None,
        "items": [{"sku": "SKU-006", "name": "Phone Case", "qty": 1}],
        "total": 19,
        "ordered_on": "2026-12-04",
        "delivered_on": "2026-12-08",
        "final_sale": True,
    },
    {
        "order_id": "ORD-1006",
        "status": "cancelled",
        "carrier": "UPS",
        "eta": None,
        "items": [{"sku": "SKU-010", "name": "Fitness Tracker", "qty": 1}],
        "total": 99,
        "ordered_on": "2026-12-09",
        "delivered_on": None,
        "final_sale": False,
    },
    {
        "order_id": "ORD-1007",
        "status": "returned",
        "carrier": "USPS",
        "eta": None,
        "items": [{"sku": "SKU-005", "name": "Wireless Charging Pad", "qty": 1}],
        "total": 29,
        "ordered_on": "2026-11-20",
        "delivered_on": "2026-11-25",
        "final_sale": False,
    },
    {
        "order_id": "ORD-1008",
        "status": "delivered",
        "carrier": "UPS",
        "eta": None,
        "items": [{"sku": "SKU-007", "name": "Screen Protector", "qty": 1}],
        "total": 15,
        "ordered_on": "2026-11-11",
        "delivered_on": "2026-11-15",
        "final_sale": False,
    },
]


def canonical_json(obj: Any) -> str:
    """Sorted keys, compact separators, UTF-8-friendly canonical JSON."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def lookup_order(order_id: str, orders: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Return the public order view, or an order_not_found error object."""
    for order in orders:
        if order["order_id"] == order_id:
            return {
                "order_id": order["order_id"],
                "status": order["status"],
                "carrier": order["carrier"],
                "eta": order["eta"],
                "items": [
                    {"sku": item["sku"], "name": item["name"], "qty": item["qty"]}
                    for item in order["items"]
                ],
                "total": order["total"],
            }
    return {"error": "order_not_found", "order_id": order_id}


def check_refund_eligibility(
    order_id: str,
    reason: str,
    orders: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Check refund eligibility.

    Validation order: invalid reason first, then unknown order. Rule order:
    not delivered (status != delivered or delivered_on missing), final sale,
    outside the 30-day return window (strictly more than 30 days before
    AS_OF_DATE), otherwise eligible.
    """
    if reason not in REFUND_REASONS:
        return {"error": "invalid_reason", "reason": reason}

    order = next((o for o in orders if o["order_id"] == order_id), None)
    if order is None:
        return {"error": "order_not_found", "order_id": order_id}

    if order["status"] != "delivered" or order["delivered_on"] is None:
        return {"eligible": False, "reason": "not_delivered"}

    if order["final_sale"]:
        return {"eligible": False, "reason": "final_sale"}

    delivered = date.fromisoformat(order["delivered_on"])
    as_of = date.fromisoformat(AS_OF_DATE)
    if (as_of - delivered).days > RETURN_WINDOW_DAYS:
        return {"eligible": False, "reason": "outside_return_window"}

    return {"eligible": True, "reason": "eligible"}


def search_products(
    query: str,
    products: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Token-substring search: score desc, sku asc, max 5 results.

    Empty or whitespace-only queries produce {"results": []}.
    """
    tokens = query.lower().split()
    scored: list[tuple[int, dict[str, Any]]] = []
    for product in products:
        name = product["name"].lower()
        category = product["category"].lower()
        score = sum(1 for token in tokens if token in name or token in category)
        if score > 0:
            scored.append((score, product))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["sku"]))
    results = [
        {
            "sku": product["sku"],
            "name": product["name"],
            "price": product["price"],
            "in_stock": product["in_stock"],
        }
        for _, product in scored[:5]
    ]
    return {"results": results}


def escalate_to_human(reason: str) -> dict[str, Any]:
    """Always escalates, echoing the supplied reason."""
    return {"escalated": True, "reason": reason}
