import hashlib
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pyarrow as pa
import pytest
from deltalake import DeltaTable, write_deltalake

from docintel.lakehouse import governance, migrate, sample, schema_map, sql_translate, validate
from docintel.lakehouse.warehouse import DuckDBWarehouse

UTC = timezone.utc
DEC = pa.decimal128(18, 2)


def invoices(n=40, start_id=0, ts=datetime(2026, 3, 1, tzinfo=UTC)):
    return pa.table({
        "invoice_id": [f"INV-{i:05d}" for i in range(start_id, start_id + n)],
        "vendor": [sample.VENDORS[i % 8] for i in range(n)],
        "vendor_email": [f"billing{i % 8}@acme.example.com" for i in range(n)],
        "amount": pa.array([Decimal(f"{1000 + i * 17}.50") for i in range(n)], DEC),
        "fx_rate": [1.0 + i / 1000 for i in range(n)],
        "paid": [i % 3 == 0 for i in range(n)],
        "invoice_date": [date(2026, 1, 1) + timedelta(days=i * 5) for i in range(n)],
        "region": [sample.REGIONS[i % 4] for i in range(n)],
        "tags": [["fleet", "q1"] if i % 2 else ["fleet"] for i in range(n)],
        "updated_at": pa.array([ts + timedelta(minutes=i) for i in range(n)], pa.timestamp("us", tz="UTC")),
    })


@pytest.fixture
def delta(tmp_path):
    path = str(tmp_path / "invoices_silver")
    write_deltalake(path, invoices())
    return path


# ------------------------------------------------------------------ schema mapping
def test_schema_map_covers_types_and_ddl():
    schema = pa.schema([
        pa.field("id", pa.string(), nullable=False), pa.field("n", pa.int32()), pa.field("x", pa.float64()),
        pa.field("amt", DEC), pa.field("big", pa.decimal256(40, 12)), pa.field("ok", pa.bool_()),
        pa.field("d", pa.date32()), pa.field("ts", pa.timestamp("us", tz="UTC")),
        pa.field("local_ts", pa.timestamp("us")), pa.field("tags", pa.list_(pa.string())),
        pa.field("attrs", pa.map_(pa.string(), pa.string())),
        pa.field("addr", pa.struct([pa.field("city", pa.string())])),
    ])
    bq = {c["name"]: c for c in schema_map.arrow_to_bq(schema)}
    assert bq["id"]["mode"] == "REQUIRED" and bq["n"]["type"] == "INT64"
    assert (bq["amt"]["type"], bq["amt"]["scale"]) == ("NUMERIC", 2)
    assert bq["big"]["type"] == "BIGNUMERIC"
    assert bq["ts"]["type"] == "TIMESTAMP" and bq["local_ts"]["type"] == "DATETIME"
    assert bq["tags"] == {"name": "tags", "mode": "REPEATED", "type": "STRING"}
    assert bq["attrs"]["mode"] == "REPEATED" and [f["name"] for f in bq["attrs"]["fields"]] == ["key", "value"]
    assert bq["addr"]["type"] == "RECORD"
    ddl = schema_map.bq_ddl("finance.t", list(bq.values()), "d", cluster_cols=["id", "n"])
    assert "PARTITION BY DATE_TRUNC(d, MONTH)" in ddl and "CLUSTER BY id, n" in ddl
    assert "amt NUMERIC(18, 2)" in ddl and "tags ARRAY<STRING>" in ddl and "id STRING NOT NULL" in ddl
    with pytest.raises(schema_map.UnsupportedType):
        schema_map.arrow_to_bq(pa.schema([pa.field("u", pa.uint64())]))


# ------------------------------------------------------------------ SQL translation
def test_sql_translation_rewrites_and_flags():
    sql = """-- header comment; with a semicolon
    SELECT nvl(region, 'a;b') AS r, add_months(current_date(), -3) AS d FROM finance.t;
    OPTIMIZE finance.t ZORDER BY (vendor);
    SELECT vendor FROM finance.t LATERAL VIEW explode(tags) x AS tag"""
    res = sql_translate.translate(sql)
    assert len(res) == 3
    assert "COALESCE(region, 'a;b')" in res[0].target
    assert "DATE_ADD(CURRENT_DATE, INTERVAL -3 MONTH)" in res[0].target
    assert res[1].target is None and "CLUSTER BY" in res[1].notes[0]
    assert res[2].notes  # LATERAL VIEW flagged for review
    rep = sql_translate.report(res)
    assert rep == {"statements": 3, "translated": 2, "dropped_delta_only": 1, "failed": 0, "needs_review": 1}


# ------------------------------------------------------------------ migration + validation
def test_full_load_passes_parity_checks(delta, tmp_path):
    wh = DuckDBWarehouse()
    plan, table = migrate.full_load(wh, delta, "finance.invoices", tmp_path / "stage",
                                    partition_col="invoice_date", cluster_cols=["region", "vendor"])
    assert plan.version == 0 and plan.rows == 40
    assert "PARTITION BY DATE_TRUNC(invoice_date, MONTH)" in plan.ddl
    rep = validate.validate(wh, table, "finance.invoices")
    assert rep.passed, rep.failures
    names = {c.name for c in rep.checks}
    assert {"__rows", "amount__sum", "updated_at__max", "tags__nulls", "schema:columns"} <= names


@pytest.mark.parametrize("tamper, failing", [
    ("DELETE FROM finance.invoices WHERE invoice_id = 'INV-00007'", "__rows"),
    ("UPDATE finance.invoices SET amount = amount + 1 WHERE invoice_id = 'INV-00003'", "amount__sum"),
    ("UPDATE finance.invoices SET region = NULL WHERE invoice_id = 'INV-00001'", "region__nulls"),
    ("UPDATE finance.invoices SET vendor = 'Acme Logistics' WHERE vendor = 'Orbit Cabs'", "vendor__distinct"),
])
def test_validation_catches_drift(delta, tmp_path, tamper, failing):
    wh = DuckDBWarehouse()
    _, table = migrate.full_load(wh, delta, "finance.invoices", tmp_path / "stage")
    wh.execute(tamper)
    rep = validate.validate(wh, table, "finance.invoices")
    assert not rep.passed and failing in [c.name for c in rep.failures]


def test_snapshot_pins_a_delta_version(delta):
    write_deltalake(delta, invoices(5, start_id=100), mode="append")
    assert migrate.snapshot(delta, version=0)[0].num_rows == 40
    t, v = migrate.snapshot(delta)
    assert (t.num_rows, v) == (45, 1)


def test_incremental_merge_upserts_changed_rows(delta, tmp_path):
    wh = DuckDBWarehouse()
    _, table = migrate.full_load(wh, delta, "finance.invoices", tmp_path / "full")
    wm = max(table["updated_at"].to_pylist())
    later = wm + timedelta(hours=1)
    changed = invoices(3, ts=later)  # INV-00000..2 with new amounts
    changed = changed.set_column(3, "amount", pa.array([Decimal("1.00")] * 3, DEC))
    upserts = pa.concat_tables([changed, invoices(4, start_id=500, ts=later)])
    (DeltaTable(delta).merge(upserts, "t.invoice_id = s.invoice_id", source_alias="s", target_alias="t")
     .when_matched_update_all().when_not_matched_insert_all().execute())
    res = migrate.incremental_merge(wh, delta, "finance.invoices", ["invoice_id"], "updated_at", wm, tmp_path / "inc")
    assert res["rows"] == 7 and res["version"] == 1
    latest, _ = migrate.snapshot(delta)
    assert validate.validate(wh, latest, "finance.invoices").passed
    amt = wh.query("SELECT amount FROM finance.invoices WHERE invoice_id = 'INV-00001'")[0]["amount"]
    assert amt == Decimal("1.00")
    again = migrate.incremental_merge(wh, delta, "finance.invoices", ["invoice_id"], "updated_at",
                                      res["watermark"], tmp_path / "inc2")
    assert again["rows"] == 0


# ------------------------------------------------------------------ governance
def test_pii_detection_masking_and_policies(delta, tmp_path):
    wh = DuckDBWarehouse()
    _, table = migrate.full_load(wh, delta, "finance.invoices", tmp_path / "stage")
    raw = sample.make_invoices(60)
    raw_tbl = pa.Table.from_pylist(raw)
    pii = governance.detect_pii(raw_tbl)
    assert pii == {"vendor_email": "email", "vendor_phone": "phone", "vendor_pan": "pan"}
    assert governance.detect_pii(table) == {"vendor_email": "email"}

    wh.execute(governance.masked_view_sql("finance.invoices", "finance.invoices_masked", ["vendor_email"]))
    row = wh.query("SELECT vendor_email, amount FROM finance.invoices_masked WHERE invoice_id = 'INV-00002'")[0]
    assert row["vendor_email"] == hashlib.sha256(b"billing2@acme.example.com").hexdigest()
    assert row["amount"] == table["amount"][2].as_py()

    rap = governance.row_access_policy_sql("finance.invoices", "mh_only", ["group:fin@example.com"], "region", ["IN-MH"])
    assert rap.endswith("""GRANT TO ("group:fin@example.com") FILTER USING (`region` IN ('IN-MH'))""")
    tags = governance.policy_tag_plan(pii, "proj", "asia-south1", "123")
    assert tags["vendor_pan"]["policy_tag"].endswith("/taxonomies/123/policyTags/pan")
    assert governance.column_description_sql("finance.invoices", {"vendor_email": "email"}) == [
        "ALTER TABLE finance.invoices ALTER COLUMN `vendor_email` SET OPTIONS (description = 'PII: email')"]

    ev = governance.lineage_event("delta_to_bigquery", delta, 0, "finance.invoices",
                                  schema_map.arrow_to_bq(table.schema), table.num_rows)
    assert ev["inputs"][0]["facets"]["version"]["datasetVersion"] == "0"
    assert ev["outputs"][0]["facets"]["outputStatistics"]["rowCount"] == 40


# ------------------------------------------------------------------ medallion on Spark
@pytest.fixture(scope="module")
def spark():
    pyspark = pytest.importorskip("pyspark")  # noqa: F841
    from pyspark.sql import SparkSession

    s = (SparkSession.builder.master("local[1]").config("spark.ui.enabled", "false")
         .config("spark.sql.session.timeZone", "UTC").config("spark.sql.shuffle.partitions", "2").getOrCreate())
    yield s
    s.stop()


def test_medallion_dedupes_quarantines_and_aggregates(spark, tmp_path):
    from docintel.lakehouse import medallion

    base = {"vendor_email": "a@x.example.com", "vendor_phone": "+91-9876543210", "vendor_pan": "ABCPD1234E",
            "currency": "INR", "region": "IN-MH"}
    rows = [
        {**base, "invoice_id": "INV-1", "vendor": "  Acme ", "amount": "100.00", "invoice_date": "2026-01-05", "updated_at": "2026-01-05 10:00:00"},
        {**base, "invoice_id": "INV-1", "vendor": "Acme", "amount": "150.00", "invoice_date": "2026-01-05", "updated_at": "2026-01-07 10:00:00"},
        {**base, "invoice_id": "INV-2", "vendor": "Acme", "amount": "50.00", "invoice_date": "2026-01-20", "updated_at": "2026-01-20 09:00:00"},
        {**base, "invoice_id": "INV-3", "vendor": "Acme", "amount": "", "invoice_date": "2026-02-01", "updated_at": "2026-02-01 09:00:00"},
        {**base, "invoice_id": "INV-4", "vendor": "Acme", "amount": "-5.00", "invoice_date": "2026-02-02", "updated_at": "2026-02-02 09:00:00"},
        {**base, "invoice_id": "INV-5", "vendor": "Nova", "amount": "70.00", "invoice_date": "2026-02-03", "updated_at": "2026-02-03 09:00:00"},
    ]
    raw = sample.write_csv(rows, tmp_path / "raw.csv")
    counts = medallion.run(spark, str(raw), str(tmp_path / "out"), fmt="parquet")
    assert counts == {"bronze": 6, "silver": 3, "quarantine": 2, "gold": 2}
    silver = {r["invoice_id"]: r for r in spark.read.parquet(str(tmp_path / "out" / "invoices_silver")).collect()}
    assert silver["INV-1"]["amount"] == Decimal("150.00") and silver["INV-1"]["vendor"] == "Acme"
    assert silver["INV-1"]["_source_file"].endswith("raw.csv")
    gold = {(str(r["month"]), r["vendor"]): r for r in spark.read.parquet(str(tmp_path / "out" / "vendor_spend_gold")).collect()}
    assert gold[("2026-01-01", "Acme")]["total_amount"] == Decimal("200.00")
    assert gold[("2026-01-01", "Acme")]["invoices"] == 2
