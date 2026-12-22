"""Map Arrow (and therefore Delta / Parquet) schemas to BigQuery schemas and DDL."""
from __future__ import annotations

import pyarrow as pa
import pyarrow.types as pt


class UnsupportedType(ValueError):
    pass


def _numeric(t) -> dict:
    # BigQuery NUMERIC: precision <= 38 total with scale <= 9 and integer digits <= 29.
    if t.scale <= 9 and (t.precision - t.scale) <= 29:
        return {"type": "NUMERIC", "precision": t.precision, "scale": t.scale}
    if t.scale <= 38 and t.precision <= 76:
        return {"type": "BIGNUMERIC", "precision": t.precision, "scale": t.scale}
    raise UnsupportedType(f"decimal({t.precision},{t.scale}) is too wide for BigQuery")


def field_to_bq(f: pa.Field) -> dict:
    t = f.type
    mode = "NULLABLE" if f.nullable else "REQUIRED"
    if pt.is_list(t) or pt.is_large_list(t):
        inner = field_to_bq(pa.field(f.name, t.value_type, nullable=True))
        if inner["mode"] == "REPEATED":
            raise UnsupportedType(f"{f.name}: BigQuery has no array of arrays")
        inner["mode"] = "REPEATED"
        return inner
    if pt.is_map(t):  # BigQuery has no MAP: store as repeated key/value records
        kv = pa.struct([pa.field("key", t.key_type, nullable=False), pa.field("value", t.item_type)])
        out = field_to_bq(pa.field(f.name, kv))
        out["mode"] = "REPEATED"
        return out
    if pt.is_struct(t):
        return {"name": f.name, "type": "RECORD", "mode": mode,
                "fields": [field_to_bq(t.field(i)) for i in range(t.num_fields)]}
    if pt.is_boolean(t):
        base = {"type": "BOOL"}
    elif pt.is_integer(t):
        if pt.is_uint64(t):
            raise UnsupportedType(f"{f.name}: uint64 does not fit INT64")
        base = {"type": "INT64"}
    elif pt.is_floating(t):
        base = {"type": "FLOAT64"}
    elif pt.is_decimal(t):
        base = _numeric(t)
    elif pt.is_string(t) or pt.is_large_string(t):
        base = {"type": "STRING"}
    elif pt.is_binary(t) or pt.is_large_binary(t):
        base = {"type": "BYTES"}
    elif pt.is_date(t):
        base = {"type": "DATE"}
    elif pt.is_timestamp(t):
        base = {"type": "TIMESTAMP" if t.tz else "DATETIME"}
    else:
        raise UnsupportedType(f"{f.name}: no BigQuery mapping for {t}")
    return {"name": f.name, "mode": mode, **base}


def arrow_to_bq(schema: pa.Schema) -> list[dict]:
    return [field_to_bq(f) for f in schema]


def _type_sql(col: dict) -> str:
    if col["type"] == "RECORD":
        inner = ", ".join(f"{c['name']} {_type_sql(c)}" for c in col["fields"])
        base = f"STRUCT<{inner}>"
    elif col["type"] in ("NUMERIC", "BIGNUMERIC"):
        base = f"{col['type']}({col['precision']}, {col['scale']})"
    else:
        base = col["type"]
    return f"ARRAY<{base}>" if col.get("mode") == "REPEATED" else base


def bq_ddl(table: str, schema: list[dict], partition_col: str | None = None,
           partition_unit: str = "MONTH", cluster_cols: list[str] | None = None) -> str:
    cols = []
    for c in schema:
        null = " NOT NULL" if c.get("mode") == "REQUIRED" else ""
        cols.append(f"  {c['name']} {_type_sql(c)}{null}")
    ddl = f"CREATE TABLE IF NOT EXISTS `{table}` (\n" + ",\n".join(cols) + "\n)"
    if partition_col:
        kind = next(c["type"] for c in schema if c["name"] == partition_col)
        fn = "DATE_TRUNC" if kind == "DATE" else "TIMESTAMP_TRUNC" if kind == "TIMESTAMP" else "DATETIME_TRUNC"
        ddl += f"\nPARTITION BY {fn}({partition_col}, {partition_unit})"
    if cluster_cols:
        ddl += f"\nCLUSTER BY {', '.join(cluster_cols[:4])}"  # BigQuery allows up to 4
    return ddl
