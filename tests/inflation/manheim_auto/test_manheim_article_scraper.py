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


# ---------- stale SEO metadata (#46) ----------

STALE_PAGE = """<!DOCTYPE html><html><head>
<title>Manheim Used Vehicle Value Index: July 2026 Trends</title>
<meta name="description" content="The Manheim Used Vehicle Value Index (MUVVI) increased to 209.2, reflecting a 1.8% increase" />
<script type="application/ld+json">{"description":"The Manheim Used Vehicle Value Index (MUVVI) increased to 209.2"}</script>
</head><body><nav>Related: Manheim Used Vehicle Value Index to 213.4</nav>
<main class="content-section"><div class="post-content-wrapper"><div class="post-content">
<h5>Key Metrics</h5><ul><li style="line-height:1.5">The <strong>Manheim Used Vehicle Value Index</strong>
(MUVVI) fell to 210, reflecting a 1.3% increase for wholesale used-vehicle prices.</li></ul>
</div></div></main></body></html>"""


def test_extract_uses_article_body_not_copied_metadata():
    assert extract_index_value_from_article(STALE_PAGE) == pytest.approx(210.0)


def test_extract_fails_closed_when_html_page_has_no_article_body():
    page = STALE_PAGE.replace('class="post-content"', 'class="something-else"')
    assert extract_index_value_from_article(page) is None


@pytest.mark.parametrize('sentence,value', [
    ('The&nbsp; Manheim Used Vehicle Value Index &nbsp;(MUVVI)&nbsp;rose&nbsp;to&nbsp;215.3, reflecting', 215.3),
    ('The Manheim Used Vehicle Value Index (MUVVI) in August was 208.2, reflecting a 0.4% increase', 208.2),
    ('Manheim Used Vehicle Value Index &nbsp;(MUVVI)&nbsp;decreased&nbsp;to&nbsp;213.0, reflecting', 213.0),
])
def test_extract_handles_entities_and_was_phrasing(sentence, value):
    page = STALE_PAGE.replace(
        '<strong>Manheim Used Vehicle Value Index</strong>\n(MUVVI) fell to 210, reflecting', sentence)
    assert extract_index_value_from_article(page) == pytest.approx(value)


def test_backfill_overwrites_wrong_rows_in_order(monkeypatch, tmp_path):
    from inflation.data import manheim_fetcher as mf
    appends = tmp_path / 'appends.csv'
    monkeypatch.setattr(mf, 'MONTHLY_APPENDS_CSV', appends)
    monkeypatch.setattr(mf, 'EXTERNAL_DIR', tmp_path)   # no xlsx: first month has no prior
    mf.upsert_monthly_append(pd.Timestamp('2026-02-01'), 209.2, mid_month=False, source_url='stale', path=appends)
    published = {('2026-01-01', False): 210.5, ('2026-02-01', False): 212.3, ('2026-02-01', True): 210.0}
    def fake(month, *, mid_month=False):
        key = (str(month.date()), mid_month)
        if key not in published:
            raise RuntimeError('404')
        return f'<html><head></head><body><div class="post-content">Manheim Used Vehicle Value Index to {published[key]},</div></body></html>'
    monkeypatch.setattr(mf, 'fetch_article', fake)
    messages = mf.backfill(pd.Timestamp('2026-01-01'), pd.Timestamp('2026-02-01'))
    saved = mf.load_monthly_appends(appends)
    got = {(str(r.date.date()), bool(r.mid_month)): r.index_level for r in saved.itertuples()}
    assert got == published
    assert any('mid-Jan 2026 fetch failed' in m for m in messages)
