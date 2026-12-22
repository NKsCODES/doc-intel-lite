"""Command line entry point: python -m docintel.cli <command> ..."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from . import chunking, clean, forecast, ocr, scrape
from .graphrag import GraphIndex


def cmd_ingest(args: argparse.Namespace) -> None:
    pages = [p for path in args.files for p in ocr.extract_pages(path)]
    chunks = chunking.chunk_pages(pages)
    index = GraphIndex.build(chunks)
    Path(args.index).write_bytes(pickle.dumps(chunks))
    methods = {m: sum(p.method == m for p in pages) for m in ("text-layer", "ocr")}
    print(json.dumps({"pages": len(pages), "by_method": methods, "chunks": len(chunks),
                      "entities": index.graph.number_of_nodes(), "communities": len(index.communities)}))


def cmd_ask(args: argparse.Namespace) -> None:
    from .llm import LlamaCppLLM, answer

    chunks = pickle.loads(Path(args.index).read_bytes())
    hits = GraphIndex.build(chunks).search(args.question, k=args.k)
    print(answer(LlamaCppLLM(args.model), args.question, hits))
    for i, c in enumerate(hits, start=1):
        print(f"[{i}] {c.source} p.{c.page}")


def cmd_scrape(args: argparse.Namespace) -> None:
    html = scrape.fetch_rendered(args.url) if args.render else scrape.fetch_html(args.url)
    tables = scrape.parse_tables(html)
    if not tables:
        raise SystemExit("No tables found")
    df = clean.clean_timeseries(tables[args.table], args.date_col, args.value_cols)
    df.write_csv(args.out)
    print(f"Wrote {df.height} rows to {args.out}")


def cmd_forecast(args: argparse.Namespace) -> None:
    import polars as pl

    series = pl.read_csv(args.csv)[args.column].drop_nulls().to_numpy()
    models = {"seasonal_naive": forecast.seasonal_naive(args.season)}
    if "tabpfn" in args.models:
        models["tabpfn"] = forecast.tabpfn_forecaster(args.lags)
    if "timesfm" in args.models:
        models["timesfm"] = forecast.timesfm_forecaster()
    print(forecast.compare(np.asarray(series), models, args.horizon, args.folds))


def cmd_migrate(args: argparse.Namespace) -> None:
    from .lakehouse import governance, migrate, validate
    from .lakehouse.warehouse import BigQueryWarehouse, DuckDBWarehouse

    wh = (BigQueryWarehouse(args.project, args.location) if args.warehouse == "bigquery"
          else DuckDBWarehouse(args.duckdb_path))
    plan, table = migrate.full_load(wh, args.delta, args.dest, args.staging, args.partition_col,
                                    args.cluster_cols, args.version)
    rep = validate.validate(wh, table, args.dest)
    pii = governance.detect_pii(table)
    if pii and args.masked_view:
        wh.execute(governance.masked_view_sql(args.dest, args.masked_view, list(pii)))
    event = governance.lineage_event("delta_to_bigquery", args.delta, plan.version, args.dest,
                                     plan.schema, plan.rows, {"validation": rep.summary()})
    Path(args.lineage).write_text(json.dumps(event, indent=2))
    print(json.dumps({"delta_version": plan.version, "rows": plan.rows, "pii": pii,
                      "validation": rep.summary(), "ddl": plan.ddl}, indent=2, default=str))
    if not rep.passed:
        raise SystemExit("parity validation failed")


def cmd_translate(args: argparse.Namespace) -> None:
    from .lakehouse import sql_translate

    res = sql_translate.translate(Path(args.sql).read_text())
    for r in res:
        for n in r.notes:
            print(f"-- REVIEW: {n}")
        print((r.target or f"-- dropped: {r.source}") + ";\n")
    print(f"-- {json.dumps(sql_translate.report(res))}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="docintel")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("ingest", help="OCR/parse documents and build the GraphRAG index")
    p.add_argument("files", nargs="+"); p.add_argument("--index", default="index.pkl")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="Answer a question with a local quantized model")
    p.add_argument("question"); p.add_argument("--model", required=True)
    p.add_argument("--index", default="index.pkl"); p.add_argument("--k", type=int, default=5)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("scrape", help="Scrape an HTML table and clean it with Polars")
    p.add_argument("url"); p.add_argument("--render", action="store_true")
    p.add_argument("--table", type=int, default=0); p.add_argument("--date-col", required=True)
    p.add_argument("--value-cols", nargs="+", required=True); p.add_argument("--out", default="series.csv")
    p.set_defaults(func=cmd_scrape)

    p = sub.add_parser("migrate", help="Migrate a Delta Lake table to BigQuery and validate parity")
    p.add_argument("delta", help="Delta table path (local, or an export of a Databricks table)")
    p.add_argument("--dest", required=True, help="dataset.table")
    p.add_argument("--warehouse", choices=["bigquery", "duckdb"], default="duckdb")
    p.add_argument("--project"); p.add_argument("--location", default="asia-south1")
    p.add_argument("--duckdb-path", default=":memory:")
    p.add_argument("--partition-col"); p.add_argument("--cluster-cols", nargs="*", default=[])
    p.add_argument("--version", type=int, help="Delta version to migrate (time travel)")
    p.add_argument("--staging", default="staging"); p.add_argument("--masked-view")
    p.add_argument("--lineage", default="lineage.json")
    p.set_defaults(func=cmd_migrate)

    p = sub.add_parser("translate-sql", help="Translate Databricks SQL to BigQuery SQL")
    p.add_argument("sql"); p.set_defaults(func=cmd_translate)

    p = sub.add_parser("forecast", help="Backtest TimesFM/TabPFN against a seasonal-naive baseline")
    p.add_argument("csv"); p.add_argument("--column", required=True)
    p.add_argument("--models", nargs="*", default=["tabpfn", "timesfm"])
    p.add_argument("--horizon", type=int, default=6); p.add_argument("--folds", type=int, default=3)
    p.add_argument("--season", type=int, default=12); p.add_argument("--lags", type=int, default=12)
    p.set_defaults(func=cmd_forecast)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
