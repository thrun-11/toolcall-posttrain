"""Eval report builder: coverage-validated summaries and markdown tables.

CLI:
    python3 eval/report.py --tickets ... --predictions ... --out reports/<run>.json [--markdown]
    python3 eval/report.py compare --out reports/<file>.md reports/a.json reports/b.json ...

Exit codes: 2 missing ticket ids, 3 duplicate prediction ticket ids, 1 other errors.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from eval.metrics import CATEGORIES, aggregate, score_item
except ImportError:  # pragma: no cover - when run as `python3 eval/report.py`
    from metrics import CATEGORIES, aggregate, score_item

DEFAULT_ORDERS_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "fixtures" / "orders.json"
)


class CoverageError(Exception):
    """Raised when predictions do not cover tickets one-to-one."""

    def __init__(self, missing=None, duplicates=None):
        self.missing = list(missing or [])
        self.duplicates = list(duplicates or [])
        parts = []
        if self.missing:
            parts.append(
                f"missing predictions for ticket(s): {', '.join(self.missing)}"
            )
        if self.duplicates:
            parts.append(
                f"duplicate prediction ticket_id(s): {', '.join(self.duplicates)}"
            )
        super().__init__("; ".join(parts) if parts else "coverage error")


def _load_jsonl(path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows


def _load_order_ids(orders_path) -> set[str]:
    with open(orders_path, "r", encoding="utf-8") as handle:
        orders = json.load(handle)
    if isinstance(orders, dict):
        orders = orders.get("orders", [])
    if not isinstance(orders, list):
        raise ValueError(f"{orders_path}: expected a JSON list of orders")
    order_ids = set()
    for order in orders:
        if isinstance(order, dict) and isinstance(order.get("order_id"), str):
            order_ids.add(order["order_id"])
    return order_ids


def build_summary(tickets_path, predictions_path, orders_path) -> dict:
    """Score predictions against tickets and return an aggregate summary dict.

    Raises CoverageError when predictions are duplicated or cover every ticket
    less than once.
    """
    tickets = _load_jsonl(tickets_path)
    predictions = _load_jsonl(predictions_path)
    order_ids = _load_order_ids(orders_path)

    ticket_ids = []
    for index, ticket in enumerate(tickets, 1):
        ticket_id = ticket.get("id")
        if not isinstance(ticket_id, str) or ticket_id == "":
            raise ValueError(f"ticket row {index} is missing id")
        ticket_ids.append(ticket_id)

    pred_by_id = {}
    duplicates = []
    seen_duplicates = set()
    for index, pred in enumerate(predictions, 1):
        ticket_id = pred.get("ticket_id")
        if not isinstance(ticket_id, str) or ticket_id == "":
            raise ValueError(f"prediction row {index} is missing ticket_id")
        if ticket_id in pred_by_id:
            if ticket_id not in seen_duplicates:
                duplicates.append(ticket_id)
                seen_duplicates.add(ticket_id)
            continue
        pred_by_id[ticket_id] = pred

    missing = [ticket_id for ticket_id in ticket_ids if ticket_id not in pred_by_id]
    if duplicates or missing:
        raise CoverageError(missing=missing, duplicates=duplicates)

    items = []
    for ticket in tickets:
        ticket_id = ticket["id"]
        gold = ticket.get("gold")
        if not isinstance(gold, dict):
            raise ValueError(f"ticket {ticket_id} has no gold label")
        items.append(score_item(ticket, pred_by_id[ticket_id], order_ids))

    summary = aggregate(items)
    summary["tickets_path"] = str(tickets_path)
    summary["predictions_path"] = str(predictions_path)
    summary["items"] = items
    return summary


def _fmt_rate(value) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def _fmt_int(value) -> str:
    if value is None:
        return "n/a"
    return str(value)


def _fmt_float(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.1f}"


def _fmt_escape(value) -> str:
    return str(value).replace("|", "\\|")


def format_markdown(summaries: dict[str, dict]) -> str:
    """Render one row per run with success, latency, and per-category columns."""
    headers = [
        "Run",
        "N",
        "Errors",
        "Success",
        "Tool Selection",
        "Arg Exact",
        "Hallucinated Call",
        "Abstain Recall",
        "False Escalation",
        "Final Answer",
        "p50 Latency (ms)",
        "p95 Latency (ms)",
        "Prompt Tokens",
        "Response Tokens",
    ] + list(CATEGORIES)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]

    for run_name, summary in summaries.items():
        per_category = summary.get("per_category") or {}
        row = [
            _fmt_escape(run_name),
            _fmt_int(summary.get("n")),
            _fmt_int(summary.get("errors")),
            _fmt_rate(summary.get("success_rate")),
            _fmt_rate(summary.get("tool_selection_accuracy")),
            _fmt_rate(summary.get("arg_exact_rate")),
            _fmt_rate(summary.get("hallucinated_call_rate")),
            _fmt_rate(summary.get("abstention_recall")),
            _fmt_rate(summary.get("false_escalation_rate")),
            _fmt_rate(summary.get("final_answer_ok_rate")),
            _fmt_float(summary.get("p50_ms")),
            _fmt_float(summary.get("p95_ms")),
            _fmt_float(summary.get("mean_prompt_tokens")),
            _fmt_float(summary.get("mean_response_tokens")),
        ]
        for category in CATEGORIES:
            cat_stats = per_category.get(category) or {}
            row.append(_fmt_rate(cat_stats.get("success_rate")))
        lines.append("| " + " | ".join(row) + " |")

    if summaries:
        scored = [
            (name, summary)
            for name, summary in summaries.items()
            if isinstance(summary.get("success_rate"), (int, float))
        ]
        lines.append("")
        if scored:
            best_name, best_summary = max(
                scored, key=lambda pair: pair[1]["success_rate"]
            )
            lines.append(
                f"Best success rate: {best_name} "
                f"({_fmt_rate(best_summary['success_rate'])})."
            )
        per_category_bests = []
        for category in CATEGORIES:
            cat_scored = []
            for name, summary in summaries.items():
                cat_stats = (summary.get("per_category") or {}).get(category)
                if isinstance(cat_stats, dict) and cat_stats.get("n"):
                    cat_scored.append((name, cat_stats.get("success_rate", 0.0)))
            if cat_scored:
                cat_name, cat_rate = max(cat_scored, key=lambda pair: pair[1])
                per_category_bests.append(
                    f"{category}={cat_name} ({_fmt_rate(cat_rate)})"
                )
        if per_category_bests:
            lines.append("Best per category: " + ", ".join(per_category_bests) + ".")

    return "\n".join(lines) + "\n"


def _report_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Score eval predictions and write a summary report."
    )
    parser.add_argument("--tickets", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument(
        "--orders",
        default=str(DEFAULT_ORDERS_PATH),
        help="orders fixture JSON (default: data/fixtures/orders.json)",
    )
    parser.add_argument("--out", required=True, help="summary JSON output path")
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="also write a sibling .md report",
    )
    args = parser.parse_args(argv)

    try:
        summary = build_summary(args.tickets, args.predictions, args.orders)
    except CoverageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3 if exc.duplicates else 2
    except Exception as exc:  # noqa: BLE001 - surface as CLI error exit 1
        print(f"error: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    run_name = out_path.stem or "run"
    markdown = format_markdown({run_name: summary})
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if args.markdown:
            out_path.with_suffix(".md").write_text(markdown, encoding="utf-8")
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(markdown, end="")
    return 0


def _compare_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="report.py compare",
        description="Combine summary reports into one markdown table.",
    )
    parser.add_argument("--out", required=True, help="combined markdown output path")
    parser.add_argument("reports", nargs="+", help="summary JSON files")
    args = parser.parse_args(argv)

    summaries = {}
    try:
        for report_path in args.reports:
            path = Path(report_path)
            with path.open("r", encoding="utf-8") as handle:
                summary = json.load(handle)
            if not isinstance(summary, dict):
                raise ValueError(f"{path}: expected a JSON object")
            summaries[path.stem] = summary
        markdown = format_markdown(summaries)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - surface as CLI error exit 1
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(markdown, end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "compare":
        return _compare_main(args[1:])
    return _report_main(args)


if __name__ == "__main__":
    sys.exit(main())
