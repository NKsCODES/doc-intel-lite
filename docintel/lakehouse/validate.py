"""Parity checks between the Delta source snapshot and the migrated BigQuery table.

The source profile is computed with PyArrow; the target profile is one BigQuery-dialect
query, so the same check runs against BigQuery or the local DuckDB stand-in.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.types as pt

from .warehouse import Warehouse


@dataclass
class Check:
    name: str
    source: object
    target: object
    passed: bool


@dataclass
class ValidationReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def summary(self) -> dict:
        return {"checks": len(self.checks), "passed": sum(c.passed for c in self.checks),
                "failed": [c.name for c in self.failures]}


def _kinds(t: pa.DataType) -> set[str]:
    if pt.is_nested(t):
        return {"nulls"}
    k = {"nulls", "distinct"}
    if pt.is_integer(t) or pt.is_floating(t) or pt.is_decimal(t):
        k |= {"sum", "min", "max"}
    elif pt.is_date(t) or pt.is_timestamp(t):
        k |= {"min", "max"}
    return k


def source_profile(table: pa.Table) -> dict:
    prof = {"__rows": table.num_rows}
    for f in table.schema:
        col = table[f.name]
        k = _kinds(f.type)
        prof[f"{f.name}__nulls"] = col.null_count
        if "distinct" in k:
            prof[f"{f.name}__distinct"] = pc.count_distinct(col, mode="only_valid").as_py()
        if "sum" in k:
            prof[f"{f.name}__sum"] = pc.sum(col).as_py()
        if "min" in k:
            mm = pc.min_max(col).as_py()
            prof[f"{f.name}__min"], prof[f"{f.name}__max"] = mm["min"], mm["max"]
    return prof


def target_profile_sql(table: str, schema: pa.Schema) -> str:
    parts = ["COUNT(*) AS __rows"]
    for f in schema:
        c, k = f.name, _kinds(f.type)
        parts.append(f"COUNTIF(`{c}` IS NULL) AS `{c}__nulls`")
        if "distinct" in k:
            parts.append(f"COUNT(DISTINCT `{c}`) AS `{c}__distinct`")
        if "sum" in k:
            parts.append(f"SUM(`{c}`) AS `{c}__sum`")
        if "min" in k:
            parts.append(f"MIN(`{c}`) AS `{c}__min`")
            parts.append(f"MAX(`{c}`) AS `{c}__max`")
    return f"SELECT {', '.join(parts)} FROM {table}"


def _norm(v):
    if isinstance(v, datetime) and v.tzinfo is not None:
        return v.astimezone(timezone.utc)
    if isinstance(v, Decimal):
        return v.normalize()
    return v


def _equal(a, b) -> bool:
    a, b = _norm(a), _norm(b)
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-6)
    return a == b


def validate(wh: Warehouse, table: pa.Table, dest: str) -> ValidationReport:
    rep = ValidationReport()
    src_cols, tgt_cols = list(table.column_names), wh.columns(dest)
    rep.checks.append(Check("schema:columns", src_cols, tgt_cols, sorted(src_cols) == sorted(tgt_cols)))
    src = source_profile(table)
    tgt = wh.query(target_profile_sql(dest, table.schema))[0]
    for key, sval in src.items():
        rep.checks.append(Check(key, sval, tgt.get(key), _equal(sval, tgt.get(key))))
    return rep
