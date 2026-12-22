"""Translate Databricks (Spark) SQL to BigQuery SQL with sqlglot, and flag what needs a human.

Delta maintenance commands have no BigQuery equivalent and are dropped with a note;
constructs that sqlglot may render loosely are flagged for review rather than trusted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

# Delta-only maintenance: no BigQuery equivalent
DELTA_ONLY = {
    "OPTIMIZE": "BigQuery manages file layout; use CLUSTER BY on the target table instead of OPTIMIZE/ZORDER.",
    "VACUUM": "BigQuery handles storage cleanup; set time travel window on the dataset instead of VACUUM.",
    "ANALYZE": "BigQuery keeps statistics automatically; ANALYZE TABLE is not needed.",
    "CACHE": "No CACHE TABLE in BigQuery; rely on result caching or a materialized view.",
    "REFRESH": "No REFRESH TABLE in BigQuery.",
}
REVIEW = [
    (re.compile(r"\bFILTER\s*\(\s*WHERE", re.I), "Aggregate FILTER clause: check it (BigQuery uses IGNORE NULLS or COUNTIF)."),
    (re.compile(r"\bLATERAL\s+VIEW\b", re.I), "LATERAL VIEW explode: check the UNNEST rewrite."),
    (re.compile(r"\bMERGE\b", re.I), "MERGE: check BigQuery limits (one source row per target row)."),
    (re.compile(r"\bTIMESTAMP_NTZ\b", re.I), "TIMESTAMP_NTZ maps to DATETIME, not TIMESTAMP."),
]


@dataclass
class Translation:
    source: str
    target: str | None
    notes: list[str] = field(default_factory=list)
    ok: bool = True


def _fix(node: exp.Expression) -> exp.Expression:
    """Rewrites sqlglot leaves as Spark-only functions."""
    if isinstance(node, exp.AddMonths):  # add_months(d, n) -> DATE_ADD(d, INTERVAL n MONTH)
        return exp.DateAdd(this=node.this, expression=node.expression, unit=exp.Var(this="MONTH"))
    return node


# FORMAT_DATE takes a DATE; when the argument is cast to DATETIME use FORMAT_DATETIME
_FMT_DT = re.compile(r"FORMAT_DATE\(('[^']*'), CAST\(")

_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)


def split_statements(sql: str) -> list[str]:
    """Drop comments, then split on semicolons outside string literals."""
    sql = _COMMENT.sub("", sql)
    out, buf, quote = [], [], None
    for ch in sql:
        if quote:
            quote = None if ch == quote else quote
        elif ch in ("'", '"', "`"):
            quote = ch
        elif ch == ";":
            out.append("".join(buf)); buf = []
            continue
        buf.append(ch)
    out.append("".join(buf))
    return [s.strip() for s in out if s.strip()]


def translate(sql: str) -> list[Translation]:
    out: list[Translation] = []
    for stmt in split_statements(sql):
        head = stmt.split(None, 1)[0].upper()
        if head in DELTA_ONLY:
            out.append(Translation(stmt, None, [DELTA_ONLY[head]]))
            continue
        try:
            tree = sqlglot.parse_one(stmt, read="databricks").transform(_fix)
            target = _FMT_DT.sub(r"FORMAT_DATETIME(\1, CAST(", tree.sql(dialect="bigquery"))
        except ParseError as e:
            out.append(Translation(stmt, None, [f"Could not parse: {e}"], ok=False))
            continue
        notes = [msg for rx, msg in REVIEW if rx.search(stmt) or rx.search(target)]
        out.append(Translation(stmt, target, notes))
    return out


def report(results: list[Translation]) -> dict:
    return {
        "statements": len(results),
        "translated": sum(r.target is not None for r in results),
        "dropped_delta_only": sum(r.target is None and r.ok for r in results),
        "failed": sum(not r.ok for r in results),
        "needs_review": sum(bool(r.notes) and r.target is not None for r in results),
    }
