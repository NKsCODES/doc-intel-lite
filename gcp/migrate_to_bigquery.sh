#!/usr/bin/env bash
# Export the Delta table from Databricks and migrate it to BigQuery, with parity checks.
# Needs: databricks CLI (authenticated), gcloud (authenticated), pip install -r requirements-gcp.txt
set -euo pipefail

PROJECT="${PROJECT:?set PROJECT to your GCP project id}"
LOCATION="${LOCATION:-asia-south1}"
VOLUME_PATH="${VOLUME_PATH:-dbfs:/Volumes/workspace/docintel/export/invoices_silver}"
LOCAL_DELTA="${LOCAL_DELTA:-export/invoices_silver}"

gcloud services enable bigquery.googleapis.com --project "$PROJECT"
gcloud auth application-default login --quiet || true

# 1. copy the Delta table (parquet files + _delta_log) out of the Databricks Volume
rm -rf "$LOCAL_DELTA" && mkdir -p "$(dirname "$LOCAL_DELTA")"
databricks fs cp -r "$VOLUME_PATH" "$LOCAL_DELTA"

# 2. translate the Databricks SQL for the BigQuery side
python -m docintel.cli translate-sql databricks/sql/vendor_spend.sql > translated_bigquery.sql

# 3. load into a partitioned, clustered BigQuery table and validate parity
python -m docintel.cli migrate "$LOCAL_DELTA" \
  --warehouse bigquery --project "$PROJECT" --location "$LOCATION" \
  --dest finance.invoices --partition-col invoice_date --cluster-cols region vendor \
  --masked-view finance.invoices_masked --staging staging --lineage lineage.json

echo "Done. Check: bq query --use_legacy_sql=false 'SELECT COUNT(*) FROM finance.invoices'"
