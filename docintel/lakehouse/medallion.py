"""Bronze -> silver -> gold medallion pipeline in PySpark.

On Databricks the tables are written as Delta Lake (``fmt="delta"``), either to a Unity
Catalog name (``catalog.schema.table``) or to a path such as a Volume. Locally, Spark has
no Delta jars, so tests and the demo write Parquet and the migration step reads the result
as Delta through delta-rs.
"""
from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

# Silver data contract: column -> Spark SQL type
CONTRACT = {
    "invoice_id": "string",
    "vendor": "string",
    "vendor_email": "string",
    "vendor_phone": "string",
    "vendor_pan": "string",
    "amount": "decimal(18,2)",
    "currency": "string",
    "invoice_date": "date",
    "region": "string",
    "updated_at": "timestamp",
}
KEYS = ["invoice_id"]
REQUIRED = ["invoice_id", "invoice_date", "amount"]


@dataclass
class MedallionResult:
    bronze: DataFrame
    silver: DataFrame
    quarantine: DataFrame
    gold: DataFrame


def bronze(spark: SparkSession, raw_path: str) -> DataFrame:
    """Raw CSV as strings, plus ingestion metadata (file path and load time)."""
    return (spark.read.option("header", True).csv(raw_path)
            .withColumn("_source_file", F.col("_metadata.file_path"))
            .withColumn("_ingested_at", F.current_timestamp()))


def silver(df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Apply the contract: trim, cast, quarantine rows that fail rules, keep the latest
    version of each invoice. Returns (silver, quarantine)."""
    typed = df.select(
        *[F.trim(F.col(c)).cast(t).alias(c) if t == "string" else F.col(c).cast(t).alias(c)
          for c, t in CONTRACT.items()],
        "_source_file", "_ingested_at")
    failed = None
    for c in REQUIRED:
        cond = F.col(c).isNull()
        failed = cond if failed is None else (failed | cond)
    failed = failed | (F.col("amount") < 0)
    quarantine = typed.where(failed).withColumn("_dq_reason", F.lit("missing required field or negative amount"))
    good = typed.where(~failed)
    w = Window.partitionBy(*KEYS).orderBy(F.col("updated_at").desc())
    latest = good.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")
    return latest, quarantine


def gold(df: DataFrame) -> DataFrame:
    """Monthly spend per vendor and region."""
    return (df.withColumn("month", F.trunc("invoice_date", "month"))
            .groupBy("month", "region", "vendor")
            .agg(F.count("*").alias("invoices"), F.sum("amount").alias("total_amount"),
                 F.max("updated_at").alias("last_updated_at")))


def write(df: DataFrame, target: str, fmt: str = "delta", partition_by: list[str] | None = None) -> None:
    """Write to a path (contains '/') or to a Unity Catalog / metastore table name."""
    w = df.write.format(fmt).mode("overwrite")
    if partition_by:
        w = w.partitionBy(*partition_by)
    if fmt == "delta":
        w = w.option("overwriteSchema", "true")
    w.save(target) if "/" in target else w.saveAsTable(target)


def run(spark: SparkSession, raw_path: str, out_root: str, fmt: str = "delta") -> dict:
    b = bronze(spark, raw_path)
    s, q = silver(b)
    g = gold(s)
    sep = "/" if "/" in out_root else "."
    write(b, f"{out_root}{sep}invoices_bronze", fmt)
    write(s, f"{out_root}{sep}invoices_silver", fmt)
    write(q, f"{out_root}{sep}invoices_quarantine", fmt)
    write(g, f"{out_root}{sep}vendor_spend_gold", fmt)
    return {"bronze": b.count(), "silver": s.count(), "quarantine": q.count(), "gold": g.count()}
