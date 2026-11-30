"""Persist a proposed action, confirm it once, and make retries idempotent."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class Action:
    request_id: str
    service: str
    units: int
    state: Literal["pending", "confirmed", "cancelled"]


def initialize(db: sqlite3.Connection) -> None:
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS actions (
            customer_id TEXT NOT NULL,
            request_id TEXT NOT NULL,
            service TEXT NOT NULL,
            units INTEGER NOT NULL CHECK (units > 0),
            state TEXT NOT NULL CHECK (state IN ('pending', 'confirmed', 'cancelled')),
            PRIMARY KEY (customer_id, request_id)
        )
        """
    )


def get_action(db: sqlite3.Connection, customer_id: str, request_id: str) -> Action:
    row = db.execute(
        "SELECT request_id, service, units, state FROM actions WHERE customer_id = ? AND request_id = ?",
        (customer_id, request_id),
    ).fetchone()
    if row is None:
        raise LookupError("No matching action.")
    return Action(*row)


def prepare_action(
    db: sqlite3.Connection, customer_id: str, request_id: str, service: str, units: int,
) -> Action:
    """Q1: save immutable parameters and return a preview to the caller."""
    if not request_id.strip() or not service.strip() or type(units) is not int or units < 1:
        raise ValueError("Provide a request ID, service, and positive whole units.")
    with db:
        db.execute(
            """
            INSERT INTO actions VALUES (?, ?, ?, ?, 'pending')
            ON CONFLICT (customer_id, request_id) DO NOTHING
            """,
            (customer_id, request_id, service, units),
        )
        action = get_action(db, customer_id, request_id)
        if (action.service, action.units) != (service, units):
            raise ValueError("This request ID already refers to a different action.")
        return action


def transition_action(
    db: sqlite3.Connection,
    customer_id: str,
    request_id: str,
    target: Literal["confirmed", "cancelled"],
) -> Action:
    """Q2: only pending rows can transition; repeated same-target requests return the same row."""
    if target not in {"confirmed", "cancelled"}:
        raise ValueError("Use confirmed or cancelled.")
    with db:
        db.execute(
            """
            UPDATE actions SET state = ?
            WHERE customer_id = ? AND request_id = ? AND state = 'pending'
            """,
            (target, customer_id, request_id),
        )
        action = get_action(db, customer_id, request_id)
        if action.state != target:
            raise ValueError(f"An action in state {action.state} cannot become {target}.")
        return action


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="Optional SQLite path; default is an in-memory demo")
    args = parser.parse_args()
    with closing(sqlite3.connect(args.db if args.db else ":memory:")) as db:
        initialize(db)
        preview = prepare_action(db, "customer-demo", "req-001", "translation", 3)
        result = transition_action(db, "customer-demo", preview.request_id, "confirmed")
        retry = transition_action(db, "customer-demo", preview.request_id, "confirmed")
        print(json.dumps({"preview": asdict(preview), "result": asdict(result), "retry": asdict(retry)}, indent=2))


if __name__ == "__main__":
    main()
