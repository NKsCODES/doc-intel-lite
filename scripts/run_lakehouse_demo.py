"""End-to-end lakehouse demo on one machine.

raw invoices -> PySpark medallion (bronze/silver/gold) -> Delta table -> BigQuery-style
warehouse (DuckDB stand-in) -> parity validation -> incremental MERGE -> governance -> lineage.

Run:  python scripts/run_lakehouse_demo.py --out lakehouse_out
Pass --bigquery-project to load into real BigQuery instead of DuckDB.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402
from deltalake import DeltaTable, write_deltalake  # noqa: E402

from docintel.lakehouse import governance, medallion, migrate, sample, sql_translate, validate  # noqa: E402
from docintel.lakehouse.warehouse import BigQueryWarehouse, DuckDBWarehouse  # noqa: E402

DEST = "finance.invoices"


def spark_session():
    from pyspark.sql import SparkSession

    return (SparkSession.builder.master("local[2]").appName("docintel-medallion")
            .config("spark.ui.enabled", "false").config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS").getOrCreate())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="lakehouse_out")
    ap.add_argument("--rows", type=int, default=500)
    ap.add_argument("--bigquery-project")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    shutil.rmtree(out, ignore_errors=True)
    t0 = time.perf_counter()
    report: dict = {}

    # 1. raw feed + medallion on Spark (Parquet locally; Delta on Databricks)
    raw = sample.write_csv(sample.make_invoices(a.rows), out / "raw" / "invoices_raw.csv")
    spark = spark_session()
    report["medallion"] = medallion.run(spark, str(raw), str(out / "medallion"), fmt="parquet")
    spark.stop()

    # 2. publish silver as a Delta table (what the Databricks job writes natively)
    delta_path = str(out / "delta" / "invoices_silver")
    silver = ds.dataset(str(out / "medallion" / "invoices_silver"), format="parquet").to_table()
    write_deltalake(delta_path, silver, mode="overwrite")

    # 3. full migration
    wh = BigQueryWarehouse(a.bigquery_project) if a.bigquery_project else DuckDBWarehouse()
    plan, table = migrate.full_load(wh, delta_path, DEST, out / "staging" / "full",
                                    partition_col="invoice_date", cluster_cols=["region", "vendor"])
    (out / "bigquery_ddl.sql").write_text(plan.ddl + ";\n")
    v1 = validate.validate(wh, table, DEST)
    report["full_load"] = {"delta_version": plan.version, "rows": plan.rows, "validation": v1.summary()}

    # 4. a later Databricks run: corrected amounts for 10 invoices + 25 new invoices, as a Delta MERGE
    last_wm = pc.max(table["updated_at"]).as_py()
    changed = table.slice(0, 10)
    changed = changed.set_column(changed.schema.get_field_index("amount"), "amount",
                                 pc.add(changed["amount"], pa.scalar(Decimal("100.00"), changed.schema.field("amount").type))
                                 .cast(changed.schema.field("amount").type))
    changed = changed.set_column(changed.schema.get_field_index("updated_at"), "updated_at",
                                 pa.array([last_wm + timedelta(hours=1)] * 10, changed.schema.field("updated_at").type))
    new_rows = table.slice(10, 25)
    new_ids = pa.array([f"INV-9{i:04d}" for i in range(25)])
    new_rows = new_rows.set_column(0, "invoice_id", new_ids)
    new_rows = new_rows.set_column(new_rows.schema.get_field_index("updated_at"), "updated_at",
                                   pa.array([last_wm + timedelta(hours=2)] * 25, new_rows.schema.field("updated_at").type))
    upserts = pa.concat_tables([changed, new_rows])
    (DeltaTable(delta_path).merge(upserts, predicate="t.invoice_id = s.invoice_id", source_alias="s", target_alias="t")
     .when_matched_update_all().when_not_matched_insert_all().execute())
    inc = migrate.incremental_merge(wh, delta_path, DEST, keys=["invoice_id"], watermark_col="updated_at",
                                    last_watermark=last_wm, staging_dir=out / "staging" / "incr")
    latest, _ = migrate.snapshot(delta_path)
    v2 = validate.validate(wh, latest, DEST)
    report["incremental"] = {"delta_version": inc["version"], "rows_merged": inc["rows"],
                             "target_rows": latest.num_rows, "validation": v2.summary()}

    # 5. governance
    pii = governance.detect_pii(latest)
    wh.execute(governance.masked_view_sql(DEST, "finance.invoices_masked", list(pii)))
    regions = sorted(set(latest["region"].to_pylist()))
    rap = governance.row_access_policy_sql(DEST, "mh_finance_only", ["group:finance-mh@example.com"],
                                           "region", ["IN-MH"])
    gov_sql = governance.column_description_sql(DEST, pii) + [rap]
    (out / "governance.sql").write_text(";\n".join(gov_sql) + ";\n")
    sample_masked = wh.query("SELECT vendor_email FROM finance.invoices_masked LIMIT 1")[0]["vendor_email"]
    report["governance"] = {"pii_columns": pii, "masked_example": sample_masked[:16] + "...",
                            "regions": regions}

    # 6. lineage + SQL translation of the Databricks queries
    event = governance.lineage_event("delta_to_bigquery", delta_path, inc["version"], DEST, plan.schema,
                                     latest.num_rows, {"validation": v2.summary()})
    (out / "lineage.json").write_text(json.dumps(event, indent=2, default=str))
    sql_file = Path(__file__).resolve().parents[1] / "databricks" / "sql" / "vendor_spend.sql"
    tr = sql_translate.translate(sql_file.read_text())
    (out / "translated_bigquery.sql").write_text(
        "\n\n".join((f"-- REVIEW: {'; '.join(r.notes)}\n" if r.notes else "") + (r.target or f"-- dropped: {r.source}")
                    for r in tr))
    report["sql_translation"] = sql_translate.report(tr)
    report["seconds"] = round(time.perf_counter() - t0, 1)
    (out / "migration_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    if not (v1.passed and v2.passed):
        raise SystemExit("validation failed")


if __name__ == "__main__":
    main()
