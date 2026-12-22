"""Move a Delta Lake table (for example, one written by a Databricks job) to BigQuery.

Steps: pin a Delta snapshot version, map the schema, create the partitioned and clustered
target, stage Parquet files, load, then keep the target current with watermark-based
incremental MERGE loads.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from deltalake import DeltaTable

from .schema_map import arrow_to_bq, bq_ddl
from .warehouse import Warehouse


@dataclass
class MigrationPlan:
    source: str
    dest: str
    version: int
    rows: int
    schema: list[dict]
    partition_col: str | None = None
    cluster_cols: list[str] = field(default_factory=list)

    @property
    def ddl(self) -> str:
        return bq_ddl(self.dest, self.schema, self.partition_col, cluster_cols=self.cluster_cols)


def snapshot(path: str, version: int | None = None) -> tuple[pa.Table, int]:
    """Read one consistent Delta version (time travel), so later commits cannot leak in."""
    dt = DeltaTable(path, version=version) if version is not None else DeltaTable(path)
    return dt.to_pyarrow_dataset().to_table(), dt.version()


def plan(path: str, dest: str, partition_col: str | None = None,
         cluster_cols: list[str] | None = None, version: int | None = None) -> tuple[MigrationPlan, pa.Table]:
    table, ver = snapshot(path, version)
    p = MigrationPlan(path, dest, ver, table.num_rows, arrow_to_bq(table.schema),
                      partition_col, list(cluster_cols or []))
    return p, table


def stage_parquet(table: pa.Table, out_dir: str | Path, rows_per_file: int = 100_000,
                  prefix: str = "part") -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for i, start in enumerate(range(0, max(table.num_rows, 1), rows_per_file)):
        f = out / f"{prefix}-{i:05d}.parquet"
        pq.write_table(table.slice(start, rows_per_file), f, coerce_timestamps="us")
        files.append(str(f))
    return files


def full_load(wh: Warehouse, path: str, dest: str, staging_dir: str | Path,
              partition_col: str | None = None, cluster_cols: list[str] | None = None,
              version: int | None = None, replace: bool = True) -> tuple[MigrationPlan, pa.Table]:
    p, table = plan(path, dest, partition_col, cluster_cols, version)
    wh.create_table(dest, p.schema, partition_col, cluster_cols, replace=replace)
    wh.load_parquet(dest, stage_parquet(table, staging_dir))
    return p, table


def merge_sql(dest: str, staging: str, columns: list[str], keys: list[str]) -> str:
    on = " AND ".join(f"T.`{k}` = S.`{k}`" for k in keys)
    sets = ", ".join(f"`{c}` = S.`{c}`" for c in columns if c not in keys)
    cols = ", ".join(f"`{c}`" for c in columns)
    vals = ", ".join(f"S.`{c}`" for c in columns)
    return (f"MERGE {dest} AS T USING {staging} AS S ON {on} "
            f"WHEN MATCHED THEN UPDATE SET {sets} "
            f"WHEN NOT MATCHED THEN INSERT ({cols}) VALUES ({vals})")


def incremental_merge(wh: Warehouse, path: str, dest: str, keys: list[str], watermark_col: str,
                      last_watermark: datetime, staging_dir: str | Path) -> dict:
    """Upsert rows changed after the last watermark. Returns rows merged and the new watermark."""
    table, ver = snapshot(path)
    wtype = table.schema.field(watermark_col).type
    changed = table.filter(pc.greater(table[watermark_col], pa.scalar(last_watermark, type=wtype)))
    if changed.num_rows == 0:
        return {"version": ver, "rows": 0, "watermark": last_watermark}
    staging = f"{dest}__staging"
    wh.create_table(staging, arrow_to_bq(changed.schema), replace=True)
    wh.load_parquet(staging, stage_parquet(changed, staging_dir, prefix="incr"))
    wh.execute(merge_sql(dest, staging, changed.column_names, keys))
    wh.drop_table(staging)
    return {"version": ver, "rows": changed.num_rows,
            "watermark": pc.max(changed[watermark_col]).as_py()}
