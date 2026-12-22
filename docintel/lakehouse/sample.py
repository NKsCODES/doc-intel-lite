"""Deterministic raw invoice records, shaped like the fields DocIntel extracts from invoices.

The raw feed deliberately contains the problems a silver layer must fix:
re-sent invoices (same invoice_id, later updated_at), rows with a missing date or amount,
and untrimmed vendor names. All names, emails, phones and PANs are fake.
"""
from __future__ import annotations

import csv
import random
from datetime import date, datetime, timedelta
from pathlib import Path

VENDORS = ["Acme Logistics", "Bharat Fleet", "Nova Rentals", "Sahyadri Motors", "Orbit Cabs",
           "Deccan Leasing", "Kaveri Auto", "Indus Mobility"]
REGIONS = ["IN-MH", "IN-KA", "IN-DL", "IN-TN"]
FIELDS = ["invoice_id", "vendor", "vendor_email", "vendor_phone", "vendor_pan", "amount",
          "currency", "invoice_date", "region", "updated_at"]


def _pan(rng: random.Random) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return ("".join(rng.choice(letters) for _ in range(3)) + "P" + rng.choice(letters)
            + f"{rng.randint(0, 9999):04d}" + rng.choice(letters))


def make_invoices(n: int = 500, dup_rate: float = 0.06, bad_rate: float = 0.03,
                  seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    start = date(2026, 1, 1)
    rows: list[dict] = []
    for i in range(n):
        v = rng.randrange(len(VENDORS))
        name = VENDORS[v]
        d = start + timedelta(days=rng.randrange(330))
        upd = datetime.combine(d, datetime.min.time()) + timedelta(hours=rng.randrange(1, 48))
        row = {
            "invoice_id": f"INV-{i:05d}",
            "vendor": f"  {name} " if rng.random() < 0.1 else name,
            "vendor_email": f"billing{v}@{name.split()[0].lower()}.example.com",
            "vendor_phone": f"+91-9{rng.randrange(10**8, 10**9)}",
            "vendor_pan": _pan(rng),
            "amount": f"{rng.uniform(500, 250000):.2f}",
            "currency": "INR",
            "invoice_date": d.isoformat(),
            "region": REGIONS[v % len(REGIONS)],
            "updated_at": upd.isoformat(sep=" "),
        }
        if rng.random() < bad_rate:
            row[rng.choice(["invoice_date", "amount"])] = ""
        rows.append(row)
        if rng.random() < dup_rate:  # re-sent invoice with a corrected amount
            again = dict(row)
            again["amount"] = f"{float(row['amount'] or 1000) * 1.05:.2f}"
            again["updated_at"] = (upd + timedelta(days=2)).isoformat(sep=" ")
            rows.append(again)
    rng.shuffle(rows)
    return rows


def write_csv(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path
