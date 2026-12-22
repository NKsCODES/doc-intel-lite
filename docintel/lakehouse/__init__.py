"""Lakehouse layer: a Databricks-style medallion pipeline (PySpark + Delta Lake) and a
migration toolkit that moves Delta tables to Google BigQuery with schema mapping,
SQL translation, parity validation, governance (PII tags, masking, row-level security)
and lineage records.

Modules
-------
sample        deterministic invoice records (the fields DocIntel extracts from invoices)
medallion     bronze -> silver -> gold PySpark job (Delta on Databricks, Parquet locally)
schema_map    Arrow / Delta types -> BigQuery schema and DDL
sql_translate Databricks (Spark) SQL -> BigQuery SQL with review warnings
warehouse     BigQueryWarehouse (real) and DuckDBWarehouse (local stand-in for tests)
migrate       snapshot read, Parquet staging, full load and incremental MERGE
validate      source vs target parity checks (counts, nulls, distincts, sums, min/max)
governance    PII detection, policy-tag plan, masked view, row access policy, lineage
"""
