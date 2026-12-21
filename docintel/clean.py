"""Clean scraped financial tables with Polars (fast, columnar, lazy-friendly)."""
from __future__ import annotations

import polars as pl

_DATE_FORMATS = ["%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d %b %Y", "%b %d, %Y", "%Y-%m"]


def to_number(col: str) -> pl.Expr:
    """'₹1,234.5' / '12.5%' / '(300)' / '-' -> float (parentheses mean negative)."""
    s = pl.col(col).cast(pl.Utf8).str.strip_chars()
    negative = s.str.starts_with("(") & s.str.ends_with(")")
    cleaned = s.str.replace_all(r"[₹$,%()\s]|Rs\.?|INR", "").replace({"-": None, "": None, "NA": None})
    value = cleaned.cast(pl.Float64, strict=False)
    return pl.when(negative).then(-value).otherwise(value).alias(col)


def to_date(col: str) -> pl.Expr:
    s = pl.col(col).cast(pl.Utf8).str.strip_chars()
    return pl.coalesce([s.str.strptime(pl.Date, fmt, strict=False) for fmt in _DATE_FORMATS]).alias(col)


def clean_timeseries(df: pl.DataFrame, date_col: str, value_cols: list[str]) -> pl.DataFrame:
    """Parse dates and numbers, drop rows without a date, de-duplicate, sort, and forward-fill gaps."""
    return (
        df.lazy()
        .with_columns([to_date(date_col), *[to_number(c) for c in value_cols]])
        .filter(pl.col(date_col).is_not_null())
        .unique(subset=[date_col], keep="last")
        .sort(date_col)
        .with_columns([pl.col(c).forward_fill() for c in value_cols])
        .collect()
    )
