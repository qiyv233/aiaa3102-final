"""Durable per-task reservations shared by both training entry points."""
import hashlib
import os
import sqlite3
from decimal import Decimal
from pathlib import Path


def task_key(train_file, spec):
    if spec.get("budget_task_id"):
        return str(spec["budget_task_id"])
    with train_file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def connect():
    default = Path.home() / ".aiaa3102" / "budget.sqlite3"
    path = Path(os.environ.get("AIAA_BUDGET_DB", default))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS calls
        (id INTEGER PRIMARY KEY, task TEXT NOT NULL, amount TEXT NOT NULL,
         state TEXT NOT NULL, model TEXT NOT NULL, source TEXT NOT NULL,
         input_rate TEXT NOT NULL, output_rate TEXT NOT NULL,
         prompt_tokens INTEGER, completion_tokens INTEGER, request_id TEXT,
         phase TEXT NOT NULL DEFAULT 'legacy')""")
        if "phase" not in {row[1] for row in db.execute("PRAGMA table_info(calls)")}:
            db.execute("ALTER TABLE calls ADD COLUMN phase TEXT NOT NULL DEFAULT 'legacy'")
        db.execute("""CREATE TABLE IF NOT EXISTS legacy_development_receipts
                   (call_id INTEGER PRIMARY KEY, request_id TEXT NOT NULL, evidence TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS legacy_standard_charges
                   (call_id INTEGER PRIMARY KEY, request_id TEXT NOT NULL, amount TEXT NOT NULL, evidence TEXT NOT NULL)""")
    return db


class BudgetLimit(ValueError):
    """The next request cannot fit within this task's evaluation balance."""


def reserve(task, amount, cfg):
    call, _, _ = _reserve(task, amount, cfg)
    return call


def reserve_planner(task, context, output, cfg):
    pin = Decimal(str(cfg["input_rmb_per_million"]))
    pout = Decimal(str(cfg["output_rmb_per_million"]))
    minimum = cfg.get("min_output", min(64, output))
    if type(minimum) is not int or not 0 < minimum <= output:
        raise ValueError("min_output must be between 1 and max_output")
    return _reserve(task, (context * pin + output * pout) / 1000000, cfg, output, minimum, pout / 1000000)


def _reserve(task, amount, cfg, output=None, minimum=None, unit=None):
    phase = cfg.get("budget_phase", "evaluation")
    if phase not in {"evaluation", "development"} or not amount.is_finite() or amount < 0:
        raise ValueError("Invalid budget phase or reservation")
    db = connect()
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            if phase == "evaluation":
                total = sum(Decimal(row[0]) for row in db.execute("""
                    SELECT COALESCE(s.amount,c.amount) FROM calls c
                    LEFT JOIN legacy_standard_charges s ON s.call_id=c.id AND s.request_id=c.request_id
                        AND c.phase='legacy' AND c.state='settled' WHERE task=? AND
                    (phase='evaluation' OR (phase='legacy' AND NOT EXISTS (
                        SELECT 1 FROM legacy_development_receipts d
                        WHERE d.call_id=c.id AND d.request_id=c.request_id AND c.state='settled'
                    )))""", (task,)))
                if total + amount > 20:
                    remaining = Decimal(20) - total
                    if output is not None:
                        input_cost = amount - output * unit
                        if remaining >= input_cost + minimum * unit:
                            output = int((remaining - input_cost) // unit)
                            amount = input_cost + output * unit
                    if amount > remaining:
                        raise BudgetLimit(f"Available RMB {remaining}; request requires a larger guaranteed allowance")
            row = db.execute("""INSERT INTO calls
                (task,amount,state,model,source,input_rate,output_rate,phase) VALUES (?,?,?,?,?,?,?,?)""",
                (task,str(amount),"reserved",cfg["model"],cfg["price_source"],
                 str(cfg["input_rmb_per_million"]),str(cfg["output_rmb_per_million"]),phase))
            return row.lastrowid, amount, output
    finally:
        db.close()


def settle(call, amount, n, m, request_id):
    db = connect()
    try:
        with db:
            cursor = db.execute("""UPDATE calls SET amount=?,state='settled',
              prompt_tokens=?,completion_tokens=?,request_id=? WHERE id=? AND state='reserved'""",
              (str(amount), n, m, request_id, call))
            if cursor.rowcount != 1:
                raise RuntimeError("Reservation missing or already settled")
    finally:
        db.close()


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description="Export all recorded calls for a task")
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.task.read_text(encoding="utf-8-sig"))
    key = task_key(args.task.parent / spec["train"], spec)
    db = connect()
    try:
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute("""
            SELECT c.*, d.evidence AS development_evidence, COALESCE(s.amount,c.amount) AS standard_amount
            FROM calls c
            LEFT JOIN legacy_development_receipts d ON d.call_id=c.id AND d.request_id=c.request_id
                AND c.phase='legacy' AND c.state='settled'
            LEFT JOIN legacy_standard_charges s ON s.call_id=c.id AND s.request_id=c.request_id
                AND c.phase='legacy' AND c.state='settled' WHERE c.task=? ORDER BY c.id""", (key,))]
    finally:
        db.close()
    for row in rows:
        row["effective_phase"] = "development" if row["development_evidence"] else row["phase"]
    totals = {phase: sum((Decimal(r["standard_amount"]) for r in rows if r["effective_phase"] == phase), Decimal(0))
              for phase in ("development", "evaluation", "legacy")}
    print(json.dumps(dict(task=key,calls=rows,committed_rmb=str(sum((Decimal(r["amount"]) for r in rows),Decimal(0))),
                          by_phase_rmb={phase: str(amount) for phase, amount in totals.items()},
                          evaluation_committed_rmb=str(totals["evaluation"] + totals["legacy"])),
                     ensure_ascii=False,indent=2))
