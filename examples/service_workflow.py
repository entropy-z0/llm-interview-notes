"""Extract a service request, then route it to Python, Decimal, or SQLite."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Literal


@dataclass(frozen=True)
class Request:
    intent: Literal["order_status", "quote", "unknown"]
    order_id: str | None = None
    service: str | None = None
    units: int | None = None


@dataclass(frozen=True)
class Decision:
    status: Literal["ok", "clarify", "not_found"]
    message: str
    pending: Request | None = None


RATES = {
    "translation": Decimal("40.00"),
    "review": Decimal("75.00"),
}


def parse_turn(client, model: str, text: str, pending: Request | None = None) -> Request:
    """Q1: extract only task fields. The authenticated identity stays in Python."""
    from pydantic import BaseModel

    class RequestFormat(BaseModel):
        intent: Literal["order_status", "quote", "unknown"]
        order_id: str | None
        service: Literal["translation", "review"] | None
        units: int | None

    response = client.responses.parse(
        model=model,
        instructions=(
            "Extract fields explicitly supplied this turn. Use null for missing fields. "
            "Supported intents are order status and a quote for translation or review. "
            "If the message answers a pending question, reuse that intent and extract "
            "only the new fields. If it starts another task, select the new intent."
        ),
        input=json.dumps(
            {"message": text, "pending": asdict(pending) if pending else None},
            ensure_ascii=False,
        ),
        text_format=RequestFormat,
    )
    if response.status != "completed" or response.output_parsed is None:
        raise ValueError("No usable request could be extracted.")
    return Request(**response.output_parsed.model_dump())


def merge_turn(pending: Request | None, current: Request) -> Request:
    """Reuse slots from the same unfinished intent; explicit new values win."""
    if pending is None or pending.intent != current.intent:
        return current
    return Request(
        intent=current.intent,
        order_id=current.order_id if current.order_id is not None else pending.order_id,
        service=current.service if current.service is not None else pending.service,
        units=current.units if current.units is not None else pending.units,
    )


def find_order(db: sqlite3.Connection, customer_id: str, order_id: str) -> str | None:
    """Q2: parameterize the values and include current user scope in the query."""
    result = db.execute(
        "SELECT status FROM orders WHERE id = ? AND customer_id = ?",
        (order_id, customer_id),
    ).fetchone()
    return result[0] if result else None


def quote_amount(service: str, units: int) -> Decimal:
    if service not in RATES or type(units) is not int or not 1 <= units <= 100:
        raise ValueError("Quote requires a supported service and 1 to 100 whole units.")
    return RATES[service] * units


def route_request(
    current: Request,
    *,
    db: sqlite3.Connection,
    customer_id: str,
    pending: Request | None = None,
) -> Decision:
    request = merge_turn(pending, current)
    if request.intent == "order_status":
        if not request.order_id or not re.fullmatch(r"ORD-[0-9]{3}", request.order_id):
            return Decision("clarify", "Please provide an order ID like ORD-001.", request)
        status = find_order(db, customer_id, request.order_id)
        if status is None:
            return Decision("not_found", "No matching order was found.")
        return Decision("ok", f"{request.order_id}: {status}")

    if request.intent == "quote":
        if request.service not in RATES:
            return Decision("clarify", "Which service: translation or review?", request)
        if type(request.units) is not int or not 1 <= request.units <= 100:
            return Decision("clarify", "How many units? Enter a whole number from 1 to 100.", request)
        total = quote_amount(request.service, request.units)
        return Decision("ok", f"Quote: USD {total:.2f}")

    return Decision("clarify", "Do you want to look up an order or get a quote?")


def demo_database() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE orders (id TEXT PRIMARY KEY, customer_id TEXT, status TEXT)")
    db.executemany(
        "INSERT INTO orders VALUES (?, ?, ?)",
        [("ORD-001", "customer-demo", "in review"), ("ORD-002", "customer-other", "complete")],
    )
    return db


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", nargs="?")
    parser.add_argument("--model", help="Extract requests with OpenAI instead of running the demo")
    parser.add_argument("--follow-up", help="Optional second message after a missing-field question")
    args = parser.parse_args()
    if args.model and not args.message:
        parser.error("Provide a message with --model.")
    if args.follow_up and not args.model:
        parser.error("--follow-up uses --model. The offline demo already includes a follow-up.")

    with closing(demo_database()) as db:
        identity = "customer-demo"
        if args.model:
            from openai import OpenAI

            with OpenAI(timeout=20.0, max_retries=1) as client:
                request = parse_turn(client, args.model, args.message)
                result = route_request(request, db=db, customer_id=identity)
                print(result.message)
                if args.follow_up and result.pending:
                    request = parse_turn(client, args.model, args.follow_up, result.pending)
                    result = route_request(
                        request, db=db, customer_id=identity, pending=result.pending
                    )
                    print(result.message)
        else:
            first = route_request(Request("quote", service="translation"), db=db, customer_id=identity)
            second = route_request(
                Request("quote", units=3), db=db, customer_id=identity, pending=first.pending
            )
            order = route_request(Request("order_status", order_id="ORD-001"), db=db, customer_id=identity)
            print(first.message)
            print(second.message)
            print(order.message)


if __name__ == "__main__":
    main()
