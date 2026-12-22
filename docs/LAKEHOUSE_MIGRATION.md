# Lakehouse and Databricks → BigQuery migration

DocIntel extracts invoice fields from PDFs. This layer turns those records into a
Databricks-style lakehouse and migrates the curated Delta table to Google BigQuery.

```
raw invoices (CSV)
  └─ bronze  (strings + _source_file, _ingested_at)          PySpark
      └─ silver (typed contract, trimmed, latest per invoice)  + quarantine for failed rules
          └─ gold   (monthly spend per vendor and region)
silver (Delta) ──► schema map ──► BigQuery table (PARTITION BY month, CLUSTER BY region, vendor)
               ──► Parquet staging ──► load ──► parity validation (35 checks)
               ──► incremental MERGE by updated_at watermark
               ──► PII tags, masked view, row access policy, lineage event
Databricks SQL ──► sqlglot ──► BigQuery SQL (+ notes for Delta-only commands)
```

## What each step does

| Step | Module | Notes |
|---|---|---|
| Medallion job | `lakehouse/medallion.py` | Delta on Databricks; Parquet locally (no Delta jars offline) |
| Snapshot | `migrate.snapshot` | Pins one Delta version (time travel) so later commits can't leak into a load |
| Schema mapping | `schema_map.py` | decimal → NUMERIC/BIGNUMERIC, tz timestamp → TIMESTAMP, naive → DATETIME, list → REPEATED, map → repeated key/value RECORD |
| Load | `migrate.full_load` | Creates the partitioned/clustered table, stages Parquet, runs load jobs |
| Incremental | `migrate.incremental_merge` | Rows with `updated_at` > last watermark → staging table → `MERGE` |
| Validation | `validate.py` | Row count, per-column nulls and distincts, sums, min/max, column set |
| Governance | `governance.py` | Detects email/phone/PAN/Aadhaar columns, policy-tag plan, `SELECT * REPLACE` masked view, row access policy DDL, OpenLineage-style event |
| SQL translation | `sql_translate.py` | sqlglot plus rewrites (`add_months` → `DATE_ADD`); drops `OPTIMIZE`/`VACUUM` with the BigQuery alternative |

## Run locally (no cloud account)

```bash
pip install -r requirements.txt          # includes pyspark, deltalake, duckdb, sqlglot (Java 17+ for Spark)
python scripts/run_lakehouse_demo.py --out lakehouse_out
pytest -q tests/test_lakehouse.py
```

`DuckDBWarehouse` stands in for BigQuery: it runs the same BigQuery-dialect SQL after
translating it with sqlglot, so the load, MERGE, validation and masking SQL is exercised.
Partitioning, clustering and row access policies are BigQuery-only and are generated as DDL.

Demo output on 500 raw invoices: bronze 530 rows → silver 487 (30 re-sent duplicates
removed) + 13 quarantined → gold 88; full load 35/35 checks; incremental MERGE of 35 rows
(10 corrected, 25 new) → 512 rows, 35/35 checks.

## Run for real: Databricks Free Edition → BigQuery

1. Databricks Free Edition: create Volumes `workspace.docintel.raw` and `workspace.docintel.export`,
   upload `invoices_raw.csv`, then `cd databricks && databricks bundle deploy && databricks bundle run docintel_medallion`
   (or open `medallion_job.py` as a notebook and run it).
2. GCP: create a project (BigQuery sandbox works for loads; `MERGE` and row access policies
   need billing enabled, which the free trial credit covers).
3. `pip install -r requirements-gcp.txt && PROJECT=<your-project> bash gcp/migrate_to_bigquery.sh`

Known limits: the BigQuery path is not exercised in CI (it needs credentials); policy tags
need a Dataplex/Data Catalog taxonomy you create once; `percentile_approx` becomes
`APPROX_QUANTILES`, which is approximate in both engines.
