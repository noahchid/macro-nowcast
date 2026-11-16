from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from gdp.nowcast_hf.sources import census_advance as ca
from gdp.nowcast_hf.store import SeriesStore

FIX = Path(__file__).parent / "fixtures" / "nowcast"


def _alfred() -> dict[str, pd.DataFrame]:
    return {sid: pd.read_csv(FIX / f"alfred_{sid}_vint.csv") for sid in ca.ALFRED_IDS}


def _history() -> pd.DataFrame:
    return ca.build_advance_history(FIX, _alfred())


def _row(df, series, month):
    r = df[(df["series"] == series) & (df["date"] == month)]
    assert len(r) == 1, (series, month, len(r))
    return r.iloc[0]


def test_parse_pdf_text_reads_release_ref_and_levels():
    rep = ca.parse_pdf_text((FIX / "advance_2017-10.pdf.txt").read_text())
    assert rep["release"] == date(2017, 11, 28)
    assert rep["ref"] == date(2017, 10, 1)
    assert rep["values"] == {
        "advance_goods_balance": -68297.0,
        "advance_exports": 129084.0,
        "advance_imports": 197381.0,
        "advance_wholesale_inventories": 605741.0,
        "advance_retail_inventories": 618042.0,
    }


def test_pdf_values_used_through_2017_11():
    h = _history()
    # ALFRED has -75133.076 for 2017-10 (wrong); the PDF says -68297
    assert _row(h, "advance_goods_balance", date(2017, 10, 1))["value"] == -68297.0
    nov = _row(h, "advance_goods_balance", date(2017, 11, 1))
    assert nov["value"] == -69680.0
    assert nov["available_from"] == date(2017, 12, 28)


def test_alfred_used_after_2017_11():
    h = _history()
    dec = _row(h, "advance_goods_balance", date(2017, 12, 1))
    assert dec["value"] == pytest.approx(-71579.34)  # ALFRED, not the rounded PDF -71579
    assert dec["available_from"] == date(2018, 1, 26)
    # inventories vintages carry two observations; only the newest is the advance estimate
    assert _row(h, "advance_wholesale_inventories", date(2017, 12, 1))["value"] == 611447.0
    assert not ((h["series"] == "advance_wholesale_inventories") & (h["date"] == date(2017, 9, 1))).any()
    # a month with only a PDF is kept after 2017-11 when ALFRED lacks it
    pdf_only = ca.build_advance_history(FIX, {sid: df.iloc[0:0] for sid, df in _alfred().items()})
    assert _row(pdf_only, "advance_goods_balance", date(2017, 12, 1))["value"] == -71579.0


def test_advance_never_available_before_release_date(tmp_path):
    h = _history()
    rel = {date(2017, 11, 28), date(2017, 12, 28), date(2018, 1, 26)}
    assert set(h.loc[h["date"].between(date(2017, 10, 1), date(2017, 12, 1)), "available_from"]) == rel
    assert all(af > d for d, af in zip(h["date"], h["available_from"]))
    # in a store a value is usable only strictly after its release date
    s = SeriesStore(tmp_path)
    s.upsert(ca.SOURCE, h.assign(first_seen=h["available_from"]))
    assert len(s.asof(date(2017, 11, 28), "advance_goods_balance")) == 0
    assert len(s.asof(date(2017, 11, 29), "advance_goods_balance")) == 1


def _full(rows: dict) -> pd.DataFrame:
    idx = pd.to_datetime(list(rows))
    return pd.DataFrame(list(rows.values()), index=idx, columns=["trade_balance", "wholesale_inventories", "retail_inventories"])


def _store(tmp_path) -> SeriesStore:
    s = SeriesStore(tmp_path)
    h = _history()
    s.upsert(ca.SOURCE, h.assign(first_seen=h["available_from"]))
    return s


def test_omitted_advance_month_uses_full_report_asof(tmp_path):
    # 2025-09 has no advance report (shutdown): the full-report value as of the cutoff fills it
    s = SeriesStore(tmp_path)
    s.upsert(
        ca.SOURCE,
        pd.DataFrame(
            {
                "series": ["advance_goods_balance"] * 2,
                "date": [date(2025, 8, 1), date(2025, 12, 1)],
                "value": [-85540.598, -98540.0],
                "available_from": [date(2025, 9, 25), date(2026, 2, 19)],
                "first_seen": ["2025-09-25", "2026-02-19"],
            }
        ),
    )
    full = _full({"2025-09-01": (-60000.0, 900000.0, 880000.0)})
    out = ca.advance_or_full_asof(s, full, date(2025, 12, 1))
    assert out.loc["2025-09-01", "trade_balance"] == -60000.0
    assert out.loc["2025-08-01", "trade_balance"] == -85540.598
    assert pd.isna(out.loc["2025-08-01", "wholesale_inventories"])
    assert "2025-12-01" not in out.index.astype(str).str[:10]  # not yet released at this cutoff
    assert list(out.columns) == ["trade_balance", "wholesale_inventories", "retail_inventories"]
    # with no full report yet for 2025-09 the month is simply absent (no invented value)
    assert pd.Timestamp("2025-09-01") not in ca.advance_or_full_asof(s, _full({}), date(2025, 12, 1)).index


def test_full_report_replaces_advance_once_published(tmp_path):
    s = _store(tmp_path)
    cutoff = date(2018, 1, 10)  # 2017-12 advance (Jan 26) not out yet; 2017-11 advance is
    before = ca.advance_or_full_asof(s, _full({}), cutoff)
    assert before.loc["2017-11-01", "trade_balance"] == -69680.0  # PDF value (PDF-only through 2017-11)
    assert pd.Timestamp("2017-12-01") not in before.index
    full = _full({"2017-11-01": (-70000.0, 610500.0, 619000.0)})
    after = ca.advance_or_full_asof(s, full, cutoff)
    # inventories: full report replaces the advance value; trade stays Census basis (R7a)
    assert after.loc["2017-11-01"].tolist() == [-69680.0, 610500.0, 619000.0]
    # a full-report row without an inventory value leaves the advance value for that column
    partial = _full({"2017-11-01": (-70000.0, float("nan"), float("nan"))})
    mixed = ca.advance_or_full_asof(s, partial, cutoff)
    assert mixed.loc["2017-11-01", "trade_balance"] == -69680.0
    assert mixed.loc["2017-11-01", "wholesale_inventories"] == 610185.0


def test_trade_gap_month_is_basis_adjusted(tmp_path):
    s = SeriesStore(tmp_path)
    s.upsert(
        ca.SOURCE,
        pd.DataFrame(
            {
                "series": ["advance_goods_balance"] * 3,
                "date": [date(2025, 6, 1), date(2025, 7, 1), date(2025, 8, 1)],
                "value": [-90000.0, -100000.0, -85000.0],
                "available_from": [date(2025, 7, 25), date(2025, 8, 29), date(2025, 9, 25)],
                "first_seen": ["2025-07-25", "2025-08-29", "2025-09-25"],
            }
        ),
    )
    nan = float("nan")
    full = _full(
        {
            "2025-06-01": (-88000.0, nan, nan),  # gap +2000
            "2025-07-01": (-97000.0, nan, nan),  # gap +3000 (latest known at the cutoff)
            "2025-09-01": (-70000.0, nan, nan),  # no advance report
        }
    )
    out = ca.advance_or_full_asof(s, full, date(2025, 10, 15))
    assert out.loc["2025-09-01", "trade_balance"] == -73000.0
    assert out.loc["2025-07-01", "trade_balance"] == -100000.0  # advance kept
    # August's advance is out but its full report is not: the gap uses only months with both
    assert out.loc["2025-08-01", "trade_balance"] == -85000.0
    # before August's advance is released the gap months are the same; later gap months are
    # never used when they are not yet in the as-of frames
    early = ca.advance_or_full_asof(s, full.loc[:"2025-06-30"], date(2025, 10, 15))
    assert pd.Timestamp("2025-09-01") not in early.index
    only_jun = full.loc[["2025-06-01", "2025-09-01"]]
    assert ca.advance_or_full_asof(s, only_jun, date(2025, 10, 15)).loc["2025-09-01", "trade_balance"] == -72000.0


def test_parse_live_workbooks():
    run = date(2026, 11, 15)
    t1 = ca.parse_tab1((FIX / "tab1adv.xlsx").read_bytes(), run)
    t2 = ca.parse_tab2((FIX / "tab2adv.xlsx").read_bytes(), run)
    got = {r.series: r.value for r in pd.concat([t1, t2]).itertuples()}
    assert got["advance_goods_balance"] == pytest.approx(-134904.011)
    assert got["advance_exports"] == pytest.approx(209244.211)
    assert got["advance_imports"] == pytest.approx(344148.222)
    assert got["advance_wholesale_inventories"] == 1011522.0
    assert got["advance_retail_inventories"] == 885327.0
    assert set(t1["date"]) == set(t2["date"]) == {date(2026, 9, 1)}
    assert set(t1["available_from"]) == {run}


def test_refresh_upserts_and_snapshots(tmp_path):
    def get(url):
        return (FIX / url.rsplit("/", 1)[1]).read_bytes()

    s = SeriesStore(tmp_path)
    assert ca.refresh_advance(s, date(2026, 11, 15), get=get) is None
    df = s.asof(date(2026, 11, 16))
    assert set(df["series"]) == set(ca.ADVANCE_SERIES)
    assert len(s.asof(date(2026, 11, 15))) == 0  # same-day excluded
    assert (tmp_path / "snapshots" / ca.SOURCE / "2026-11-15.tab1adv.xlsx").exists()
    # second run with the same payload adds nothing
    assert ca.refresh_advance(s, date(2026, 11, 16), get=get) is None
    assert len(s.asof(date(2026, 11, 20))) == 5


def test_refresh_never_raises(tmp_path):
    s = SeriesStore(tmp_path)

    def down(url):
        raise OSError("503")

    msg = ca.refresh_advance(s, date(2026, 11, 15), get=down)
    assert "tab1adv" in msg and "tab2adv" in msg
    assert ca.refresh_advance(s, date(2026, 11, 15), get=lambda u: b"not an xlsx") is not None
    # one workbook down does not block the other
    def half(url):
        if "tab1" in url:
            raise OSError("404")
        return (FIX / "tab2adv.xlsx").read_bytes()

    assert "tab1adv" in ca.refresh_advance(s, date(2026, 11, 15), get=half)
    assert set(s.asof(date(2026, 11, 16))["series"]) == {
        "advance_wholesale_inventories",
        "advance_retail_inventories",
    }
    assert ca.refresh_advance(s, date(2026, 11, 15), fetch=False, get=down) is None


def test_cold_start_downloads_use_injected_get(tmp_path):
    seen = []

    def get(url):
        seen.append(url)
        if url == ca.ARCHIVE_URL:
            return b'<a href="https://www.census.gov/econ/indicators/2017/advance_report1710.pdf">x</a>'
        if url.endswith(".pdf"):
            return b"%PDF-fake"
        if "downloaddata" in url:
            return b'<select id="form_selected_vintage_dates"><option value="2017-11-28"></select>'
        if "alfredgraph" in url:
            sid = url.split("id=")[1].split(",")[0]
            return f"observation_date,{sid}_20171128\n2017-10-01,100\n".encode()
        raise OSError(url)

    dest = ca.download_archive_pdfs(tmp_path, get=get)
    assert [p.name for p in dest.glob("*.pdf")] == ["advance_report1710.pdf"]
    frames = ca.fetch_alfred_frames(get=get)
    assert set(frames) == set(ca.ALFRED_IDS)
    assert frames["AITGCBS"].iloc[0].tolist() == ["2017-11-28", "2017-10-01", 100.0]
    assert all("@" not in u for u in seen)


def test_history_without_pdfs_is_alfred_after_2017_11():
    def no_pdfs(url):
        raise AssertionError(f"downloaded {url}")

    hist = ca.build_advance_history(None, _alfred(), get=no_pdfs, pdfs=False)
    assert len(hist) and (pd.to_datetime(hist["date"]) > pd.Timestamp(ca.PDF_ONLY_THROUGH)).all()
    full = _history()
    after = full[pd.to_datetime(full["date"]) > pd.Timestamp(ca.PDF_ONLY_THROUGH)]
    alfred_keys = set(zip(hist["series"], hist["date"]))
    assert alfred_keys <= set(zip(after["series"], after["date"]))


def test_garbage_workbook_is_snapshotted_and_reported(tmp_path):
    s = SeriesStore(tmp_path)
    garbage = b"PK\x03\x04 not really a workbook"
    msg = ca.refresh_advance(s, date(2026, 11, 15), get=lambda url: garbage)
    assert "tab1adv" in msg and "tab2adv" in msg
    for name in ("tab1adv", "tab2adv"):
        assert (tmp_path / "snapshots" / ca.SOURCE / f"2026-11-15.{name}.xlsx").read_bytes() == garbage
    assert s.asof(date(2030, 1, 1)).empty
