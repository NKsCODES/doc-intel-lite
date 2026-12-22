"""Databricks job: bronze -> silver -> gold as Delta tables in Unity Catalog, plus a Delta
copy of silver in a Volume so it can be exported and migrated to BigQuery.

Works on Databricks Free Edition (serverless). Upload invoices_raw.csv to the Volume first:
    python -c "from docintel.lakehouse import sample; sample.write_csv(sample.make_invoices(5000), 'invoices_raw.csv')"
    databricks fs cp invoices_raw.csv dbfs:/Volumes/workspace/docintel/raw/invoices_raw.csv
"""
import argparse
import os
import sys

# make the repo importable when the bundle syncs it to the workspace
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__) if "__file__" in globals() else os.getcwd(), "..")))

from pyspark.sql import SparkSession  # noqa: E402

from docintel.lakehouse import medallion  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="/Volumes/workspace/docintel/raw/invoices_raw.csv")
ap.add_argument("--schema", default="workspace.docintel", help="catalog.schema for the Delta tables")
ap.add_argument("--export", default="/Volumes/workspace/docintel/export/invoices_silver")
args, _ = ap.parse_known_args()

spark = SparkSession.builder.getOrCreate()
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {args.schema}")
counts = medallion.run(spark, args.raw, args.schema, fmt="delta")
spark.sql(f"OPTIMIZE {args.schema}.invoices_silver ZORDER BY (vendor, invoice_date)")

# Delta copy of silver in the Volume: export it with `databricks fs cp -r` and migrate to BigQuery
spark.table(f"{args.schema}.invoices_silver").write.format("delta").mode("overwrite").save(args.export)
print(counts)
