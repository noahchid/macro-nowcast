"""
Tests for src/data/manheim_fetcher.py — pure-logic only (no network).
"""
import pandas as pd
import pytest
from pathlib import Path

from inflation.data.manheim_fetcher import (
    extract_xlsx_url,
    parse_month_from_filename,
    latest_local_month,
    local_path_for_month,
)


# ---------- extract_xlsx_url ----------

def test_extract_xlsx_url_finds_manheim_link():
    html = """
    <html>
      <body>
        <a href="/some/other.xlsx">other</a>
        <a href="https://site.manheim.com/files/May-2026-Manheim-Used-Vehicle-Value-Index.xlsx">May 2026</a>
        <a href="/local/older.pdf">pdf</a>
      </body>
    </html>
    """
    url = extract_xlsx_url(html)
    assert url == "https://site.manheim.com/files/May-2026-Manheim-Used-Vehicle-Value-Index.xlsx"


def test_extract_xlsx_url_handles_relative_link():
    html = '<a href="/content/dam/Apr-2026-Manheim-Used-Vehicle-Value-Index.xlsx">apr</a>'
    url = extract_xlsx_url(html, base_url="https://site.manheim.com/foo/bar.html")
    assert url == "https://site.manheim.com/content/dam/Apr-2026-Manheim-Used-Vehicle-Value-Index.xlsx"


def test_extract_xlsx_url_picks_newest_when_multiple():
    # Page sometimes lists multiple historical xlsx links — take the latest
    html = """
    <a href="/files/Mar-2026-Manheim-Used-Vehicle-Value-Index.xlsx">mar</a>
    <a href="/files/May-2026-Manheim-Used-Vehicle-Value-Index.xlsx">may</a>
    <a href="/files/Apr-2026-Manheim-Used-Vehicle-Value-Index.xlsx">apr</a>
    """
    url = extract_xlsx_url(html, base_url="https://site.manheim.com/x.html")
    assert "May-2026" in url


def test_extract_xlsx_url_returns_none_when_no_match():
    html = "<html><body>nothing relevant</body></html>"
    assert extract_xlsx_url(html) is None


# ---------- parse_month_from_filename ----------

@pytest.mark.parametrize("filename,expected", [
    ("May-2026-Manheim-Used-Vehicle-Value-Index.xlsx", pd.Timestamp("2026-05-01")),
    ("Nov-2025-Manheim-Used-Vehicle-Value-Index.xlsx", pd.Timestamp("2025-11-01")),
    ("https://site.manheim.com/x/Jan-2024-Manheim-Used-Vehicle-Value-Index.xlsx", pd.Timestamp("2024-01-01")),
    ("/content/dam/Dec-2023-Manheim-Used-Vehicle-Value-Index.xlsx", pd.Timestamp("2023-12-01")),
])
def test_parse_month_from_filename_known_cases(filename, expected):
    assert parse_month_from_filename(filename) == expected


def test_parse_month_from_filename_returns_none_on_garbage():
    assert parse_month_from_filename("random-file.xlsx") is None


# ---------- latest_local_month ----------

def test_latest_local_month_picks_newest(tmp_path):
    (tmp_path / "manheim_2024_06.xlsx").write_bytes(b"x")
    (tmp_path / "manheim_2025_12.xlsx").write_bytes(b"x")
    (tmp_path / "manheim_2025_01.xlsx").write_bytes(b"x")
    (tmp_path / "unrelated.xlsx").write_bytes(b"x")
    assert latest_local_month(tmp_path) == pd.Timestamp("2025-12-01")


def test_latest_local_month_returns_none_when_empty(tmp_path):
    assert latest_local_month(tmp_path) is None


# ---------- local_path_for_month ----------

def test_local_path_for_month_naming(tmp_path):
    p = local_path_for_month(pd.Timestamp("2026-05-01"), tmp_path)
    assert p == tmp_path / "manheim_2026_05.xlsx"
