"""Collect tabular data from public web pages.

`fetch_html` uses plain HTTP and respects robots.txt. `fetch_rendered` uses headless
Selenium for pages that build their tables with JavaScript. `parse_tables` turns HTML
tables into Polars DataFrames with BeautifulSoup.
"""
from __future__ import annotations

import urllib.request
import urllib.robotparser
from urllib.parse import urlparse

import polars as pl
from bs4 import BeautifulSoup

USER_AGENT = "DocIntelLite/0.1 (+research; contact: see README)"


def allowed_by_robots(url: str, user_agent: str = USER_AGENT) -> bool:
    parts = urlparse(url)
    parser = urllib.robotparser.RobotFileParser(f"{parts.scheme}://{parts.netloc}/robots.txt")
    try:
        parser.read()
    except OSError:
        return False  # be conservative if robots.txt cannot be read
    return parser.can_fetch(user_agent, url)


def fetch_html(url: str, timeout: int = 20) -> str:
    if not allowed_by_robots(url):
        raise PermissionError(f"robots.txt disallows fetching {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode(response.headers.get_content_charset() or "utf-8", errors="replace")


def fetch_rendered(url: str, wait_css: str = "table", timeout: int = 20) -> str:
    """Render a JavaScript page in headless Chrome and return its HTML."""
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as ec
    from selenium.webdriver.support.ui import WebDriverWait

    if not allowed_by_robots(url):
        raise PermissionError(f"robots.txt disallows fetching {url}")
    options = webdriver.ChromeOptions()
    options.add_argument("--headless=new")
    options.add_argument(f"--user-agent={USER_AGENT}")
    driver = webdriver.Chrome(options=options)
    try:
        driver.get(url)
        WebDriverWait(driver, timeout).until(ec.presence_of_element_located((By.CSS_SELECTOR, wait_css)))
        return driver.page_source
    finally:
        driver.quit()


def parse_tables(html: str) -> list[pl.DataFrame]:
    """Every <table> becomes a DataFrame; the first row with <th> (or the first row) is the header."""
    soup = BeautifulSoup(html, "html.parser")
    frames = []
    for table in soup.find_all("table"):
        rows = [[cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])] for tr in table.find_all("tr")]
        rows = [r for r in rows if any(r)]
        if len(rows) < 2:
            continue
        header, body = rows[0], rows[1:]
        width = len(header)
        header = [h or f"col{i}" for i, h in enumerate(header)]
        body = [(r + [""] * width)[:width] for r in body]
        frames.append(pl.DataFrame(body, schema=header, orient="row"))
    return frames
