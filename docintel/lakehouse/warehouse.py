"""Warehouse targets with one interface.

BigQueryWarehouse talks to Google BigQuery through google-cloud-bigquery.
DuckDBWarehouse is a local stand-in used by tests and the demo: it accepts the same
BigQuery-dialect SQL (translated to DuckDB with sqlglot), so the migration, MERGE,
validation and masking SQL is exercised without a cloud account.
"""
from __future__ import annotations

from typing import Protocol

import sqlglot


class Warehouse(Protocol):
    def create_table(self, table: str, schema: list[dict], partition_col: str | None = None,
                     cluster_cols: list[str] | None = None, replace: bool = False) -> None: ...
    def load_parquet(self, table: str, files: list[str]) -> None: ...
    def query(self, sql: str) -> list[dict]: ...
    def execute(self, sql: str) -> None: ...
    def drop_table(self, table: str) -> None: ...
    def columns(self, table: str) -> list[str]: ...


# ---------------------------------------------------------------- DuckDB (local)
_DUCK = {"INT64": "BIGINT", "FLOAT64": "DOUBLE", "STRING": "VARCHAR", "BYTES": "BLOB",
         "BOOL": "BOOLEAN", "DATE": "DATE", "TIMESTAMP": "TIMESTAMPTZ", "DATETIME": "TIMESTAMP"}


def _duck_type(col: dict) -> str:
    t = col["type"]
    if t == "RECORD":
        base = "STRUCT(" + ", ".join(f'"{c["name"]}" {_duck_type(c)}' for c in col["fields"]) + ")"
    elif t in ("NUMERIC", "BIGNUMERIC"):
        base = f"DECIMAL({min(col['precision'], 38)}, {min(col['scale'], 38)})"
    else:
        base = _DUCK[t]
    return base + "[]" if col.get("mode") == "REPEATED" else base


class DuckDBWarehouse:
    def __init__(self, path: str = ":memory:"):
        import duckdb

        self.con = duckdb.connect(path)
        self.con.execute("SET TimeZone = 'UTC'")

    @staticmethod
    def to_duck(sql: str) -> str:
        return ";\n".join(sqlglot.transpile(sql, read="bigquery", write="duckdb"))

    def _ensure_schema(self, table: str) -> None:
        if "." in table:
            self.con.execute(f'CREATE SCHEMA IF NOT EXISTS "{table.split(".")[0]}"')

    def create_table(self, table, schema, partition_col=None, cluster_cols=None, replace=False):
        self._ensure_schema(table)
        cols = ", ".join(f'"{c["name"]}" {_duck_type(c)}' + (" NOT NULL" if c.get("mode") == "REQUIRED" else "")
                         for c in schema)
        verb = "CREATE OR REPLACE TABLE" if replace else "CREATE TABLE IF NOT EXISTS"
        self.con.execute(f"{verb} {table} ({cols})")  # partitioning/clustering are BigQuery-only

    def load_parquet(self, table, files):
        flist = ", ".join(f"'{f}'" for f in files)
        self.con.execute(f"INSERT INTO {table} BY NAME SELECT * FROM read_parquet([{flist}])")

    def query(self, sql):
        rel = self.con.execute(self.to_duck(sql))
        names = [d[0] for d in rel.description]
        return [dict(zip(names, row)) for row in rel.fetchall()]

    def execute(self, sql):
        self.con.execute(self.to_duck(sql))

    def drop_table(self, table):
        self.con.execute(f"DROP TABLE IF EXISTS {table}")

    def columns(self, table):
        return [r[0] for r in self.con.execute(f"DESCRIBE {table}").fetchall()]


# ---------------------------------------------------------------- BigQuery
class BigQueryWarehouse:
    """Needs `pip install google-cloud-bigquery` and Application Default Credentials
    (`gcloud auth application-default login`). Not exercised in CI."""

    def __init__(self, project: str, location: str = "asia-south1", client=None):
        from google.cloud import bigquery

        self.bq = bigquery
        self.project = project
        self.location = location
        self.client = client or bigquery.Client(project=project, location=location)

    def _id(self, table: str) -> str:
        return table if table.count(".") == 2 else f"{self.project}.{table}"

    def _fields(self, schema: list[dict]):
        out = []
        for c in schema:
            kw = {}
            if c["type"] in ("NUMERIC", "BIGNUMERIC"):
                kw = {"precision": c["precision"], "scale": c["scale"]}
            out.append(self.bq.SchemaField(c["name"], c["type"], mode=c.get("mode", "NULLABLE"),
                                           fields=self._fields(c.get("fields", [])), **kw))
        return out

    def create_table(self, table, schema, partition_col=None, cluster_cols=None, replace=False):
        tid = self._id(table)
        ds = tid.rsplit(".", 1)[0]
        dataset = self.bq.Dataset(ds)
        dataset.location = self.location
        self.client.create_dataset(dataset, exists_ok=True)
        if replace:
            self.client.delete_table(tid, not_found_ok=True)
        t = self.bq.Table(tid, schema=self._fields(schema))
        if partition_col:
            t.time_partitioning = self.bq.TimePartitioning(type_=self.bq.TimePartitioningType.MONTH,
                                                           field=partition_col)
        if cluster_cols:
            t.clustering_fields = cluster_cols[:4]
        self.client.create_table(t, exists_ok=True)

    def load_parquet(self, table, files):
        cfg = self.bq.LoadJobConfig(source_format=self.bq.SourceFormat.PARQUET,
                                    write_disposition=self.bq.WriteDisposition.WRITE_APPEND)
        cfg.decimal_target_types = ["NUMERIC", "BIGNUMERIC"]
        tid = self._id(table)
        if all(f.startswith("gs://") for f in files):
            self.client.load_table_from_uri(files, tid, job_config=cfg).result()
            return
        for f in files:  # local files: one load job each (fine for small tables)
            with open(f, "rb") as fh:
                self.client.load_table_from_file(fh, tid, job_config=cfg).result()

    def query(self, sql):
        return [dict(r.items()) for r in self.client.query(sql).result()]

    def execute(self, sql):
        self.client.query(sql).result()

    def drop_table(self, table):
        self.client.delete_table(self._id(table), not_found_ok=True)

    def columns(self, table):
        return [f.name for f in self.client.get_table(self._id(table)).schema]
