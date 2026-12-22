"""Governance for the migrated table: PII detection and tagging, a masked view, a row access
policy, and an OpenLineage-style lineage record.

Column-level security in BigQuery uses policy tags from a Dataplex / Data Catalog taxonomy;
`policy_tag_plan` returns the tag each column should get, and `column_description_sql`
records the classification on the table itself.
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone

import pyarrow as pa
import pyarrow.types as pt

PII_PATTERNS = {
    "email": re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$"),
    "phone": re.compile(r"^(\+91[-\s]?)?[6-9]\d{9}$"),
    "pan": re.compile(r"^[A-Z]{5}\d{4}[A-Z]$"),
    "aadhaar": re.compile(r"^\d{4}\s?\d{4}\s?\d{4}$"),
}


def detect_pii(table: pa.Table, sample: int = 1000, threshold: float = 0.8) -> dict[str, str]:
    """Return {column: pii_type} for string columns where most sampled values match a pattern."""
    found = {}
    for f in table.schema:
        if not (pt.is_string(f.type) or pt.is_large_string(f.type)):
            continue
        values = [v for v in table[f.name].slice(0, sample).to_pylist() if v]
        if not values:
            continue
        for kind, rx in PII_PATTERNS.items():
            if sum(bool(rx.match(v.strip())) for v in values) / len(values) >= threshold:
                found[f.name] = kind
                break
    return found


def policy_tag_plan(pii: dict[str, str], project: str, location: str, taxonomy_id: str) -> dict:
    base = f"projects/{project}/locations/{location}/taxonomies/{taxonomy_id}/policyTags"
    return {col: {"pii_type": kind, "policy_tag": f"{base}/{kind}"} for col, kind in pii.items()}


def column_description_sql(table: str, pii: dict[str, str]) -> list[str]:
    return [f"ALTER TABLE {table} ALTER COLUMN `{c}` SET OPTIONS (description = 'PII: {k}')"
            for c, k in pii.items()]


def masked_view_sql(table: str, view: str, pii_cols: list[str]) -> str:
    """Analysts query the view: PII columns are replaced by a SHA-256 hash (still joinable)."""
    repl = ", ".join(f"TO_HEX(SHA256(`{c}`)) AS `{c}`" for c in pii_cols)
    return f"CREATE OR REPLACE VIEW {view} AS SELECT * REPLACE ({repl}) FROM {table}"


def row_access_policy_sql(table: str, name: str, grantees: list[str], column: str, values: list[str]) -> str:
    """Row-level security: grantees only see rows whose `column` is in `values`."""
    who = ", ".join(f'"{g}"' for g in grantees)
    vals = ", ".join("'" + v.replace("'", "\\'") + "'" for v in values)
    return (f"CREATE OR REPLACE ROW ACCESS POLICY {name} ON {table} "
            f"GRANT TO ({who}) FILTER USING (`{column}` IN ({vals}))")


def lineage_event(job: str, source: str, source_version: int, dest: str, schema: list[dict],
                  rows: int, extra: dict | None = None) -> dict:
    """An OpenLineage-style COMPLETE run event: which Delta version became which BigQuery table."""
    fields = [{"name": c["name"], "type": c["type"]} for c in schema]
    return {
        "eventType": "COMPLETE",
        "eventTime": datetime.now(timezone.utc).isoformat(),
        "run": {"runId": str(uuid.uuid4()), "facets": extra or {}},
        "job": {"namespace": "docintel", "name": job},
        "inputs": [{"namespace": "delta", "name": source,
                    "facets": {"version": {"datasetVersion": str(source_version)},
                               "schema": {"fields": fields}}}],
        "outputs": [{"namespace": "bigquery", "name": dest,
                     "facets": {"schema": {"fields": fields},
                                "outputStatistics": {"rowCount": rows}}}],
    }
