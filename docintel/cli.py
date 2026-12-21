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
