from datetime import date

import polars as pl

from docintel.clean import clean_timeseries
from docintel.scrape import parse_tables

HTML = """
<html><body>
<table>
  <tr><th>Date</th><th>Repo Rate</th><th>Net Flow</th></tr>
  <tr><td>2024-01-01</td><td>6.50%</td><td>₹1,234.50</td></tr>
  <tr><td>01/02/2024</td><td>6.50%</td><td>(300)</td></tr>
  <tr><td>01 Mar 2024</td><td>-</td><td>Rs. 2,000</td></tr>
  <tr><td>01 Mar 2024</td><td>6.25%</td><td>Rs. 2,000</td></tr>
  <tr><td>not a date</td><td>9%</td><td>1</td></tr>
</table>
<table><tr><td>only one row</td></tr></table>
</body></html>
"""


def test_parse_tables_reads_headers_and_skips_tiny_tables():
    tables = parse_tables(HTML)
    assert len(tables) == 1
    assert tables[0].columns == ["Date", "Repo Rate", "Net Flow"]
    assert tables[0].height == 5


def test_clean_timeseries_parses_numbers_dates_and_dedupes():
    raw = parse_tables(HTML)[0]
    df = clean_timeseries(raw, "Date", ["Repo Rate", "Net Flow"])
    assert df["Date"].to_list() == [date(2024, 1, 1), date(2024, 2, 1), date(2024, 3, 1)]
    assert df["Net Flow"].to_list() == [1234.5, -300.0, 2000.0]
    assert df["Repo Rate"].to_list() == [6.5, 6.5, 6.25]  # duplicate date kept the last row
    assert df.schema["Net Flow"] == pl.Float64


def test_missing_values_are_forward_filled():
    raw = pl.DataFrame({"d": ["2024-01-01", "2024-02-01"], "v": ["5.0", "-"]})
    assert clean_timeseries(raw, "d", ["v"])["v"].to_list() == [5.0, 5.0]
