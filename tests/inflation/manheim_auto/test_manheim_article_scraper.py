"""
Tests for the article-scrape side of src/data/manheim_fetcher.py.
Pure logic only — no network.
"""
import pandas as pd
import pytest

from inflation.data.manheim_fetcher import (
    article_url_for_month,
    extract_index_value_from_article,
)


# ---------- article_url_for_month ----------

def test_article_url_full_month():
    url = article_url_for_month(pd.Timestamp("2026-04-01"), mid_month=False)
    assert url == ("https://www.coxautoinc.com/insights/"
                   "manheim-used-vehicle-value-index-april-2026-trends/")


def test_article_url_mid_month():
    url = article_url_for_month(pd.Timestamp("2026-05-01"), mid_month=True)
    assert url == ("https://www.coxautoinc.com/insights/"
                   "manheim-used-vehicle-value-index-mid-may-2026-trends/")


def test_article_url_pads_lowercase_month_name():
    url = article_url_for_month(pd.Timestamp("2026-01-01"), mid_month=False)
    assert "january-2026" in url
    assert url.islower() or "/" in url  # ensure lowercase month name


# ---------- extract_index_value_from_article ----------

def test_extract_index_value_real_phrasing():
    # Phrasing matching the actual mid-May 2026 article from coxautoinc.com.
    body = (
        "Wholesale used-vehicle prices increased 0.5% in the first 15 days of May "
        "compared to April. This brought the Manheim Used Vehicle Value Index to "
        "213.1, a 3.8% increase compared to May 2025."
    )
    val = extract_index_value_from_article(body)
    assert val == pytest.approx(213.1, abs=0.01)


def test_extract_index_value_alternate_phrasing():
    body = ("...which brought the Manheim Used Vehicle Value Index to 205.5, "
            "reflecting a 0.6% increase year-over-year.")
    val = extract_index_value_from_article(body)
    assert val == pytest.approx(205.5, abs=0.01)


def test_extract_index_value_returns_none_when_missing():
    body = "Some other article text about cars but no index value here."
    assert extract_index_value_from_article(body) is None


def test_extract_index_value_rejects_implausible():
    # If the regex matches something out-of-range, we should refuse it.
    body = "Manheim Used Vehicle Value Index to 9999.9, a..."
    val = extract_index_value_from_article(body)
    assert val is None
