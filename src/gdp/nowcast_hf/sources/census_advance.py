"""Census Advance Economic Indicators (free, no key) for the nowcast.

Feeds the net-exports row (advance goods trade, Census basis) and the inventories row
(advance wholesale and retail inventories). The advance report comes out roughly a month
after the reference month, before the full trade (FT-900) and inventories reports.

Two data paths:

* **Live** (``refresh_advance``): ``census.gov/econ/indicators/tab1adv.xlsx`` (trade) and
  ``tab2adv.xlsx`` (inventories) carry the current release only. The workbooks do not
  state the release date, so ``available_from`` is the run date (a conservative bound on
  the release date; ``first_seen`` is the run date as well).
* **History** (``build_advance_history``): the as-published values, one per report. The
  archived report PDFs (``census.gov/econ/indicators/historical_data.html``) give
  every release since June 2016 with its release date. ALFRED (release 435 series
  ``AITGCBS, AITGEXS, AITGIXS, AMINVTS, ARINVTS``) gives the same values with vintage
  dates, but its October and November 2017 trade values are wrong, so reference months
  through 2017-11 come from the PDFs only. Later months use ALFRED, and a PDF value fills
  in a month ALFRED lacks.

Availability (controller ruling R4): ``available_from`` is the release date itself
(ALFRED: the vintage's ``realtime_start``). ``SeriesStore.asof(cutoff)`` keeps
``available_from < cutoff`` (strict), so a value released on D is first usable at D+1.

Downloaded PDFs are untrusted data: they are only converted to text with ``pdftotext``
and matched with regexes; nothing in them is ever executed.
"""
from __future__ import annotations

import csv
import io
import re
import subprocess
import tempfile
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from gdp.nowcast_hf.budget import Deadline
from gdp.nowcast_hf.store import SeriesStore

SOURCE = "census_advance"
ADVANCE_SERIES = (
    "advance_goods_balance",
    "advance_exports",
    "advance_imports",
    "advance_wholesale_inventories",
    "advance_retail_inventories",
)
COLUMNS = ["series", "date", "value", "available_from"]

# ALFRED release 435 ids -> store series
ALFRED_IDS = {
    "AITGCBS": "advance_goods_balance",
    "AITGEXS": "advance_exports",
    "AITGIXS": "advance_imports",
    "AMINVTS": "advance_wholesale_inventories",
    "ARINVTS": "advance_retail_inventories",
}
# store series -> column of advance_or_full_asof's output
OUTPUT_COLUMNS = {
    "advance_goods_balance": "trade_balance",
    "advance_wholesale_inventories": "wholesale_inventories",
    "advance_retail_inventories": "retail_inventories",
}
# ALFRED's trade values for 2017-10 and 2017-11 are wrong; use the PDFs through here.
PDF_ONLY_THROUGH = date(2017, 11, 1)

TAB1_URL = "https://www.census.gov/econ/indicators/tab1adv.xlsx"
TAB2_URL = "https://www.census.gov/econ/indicators/tab2adv.xlsx"
ARCHIVE_URL = "https://www.census.gov/econ/indicators/historical_data.html"
ALFRED_LIST_URL = "https://alfred.stlouisfed.org/series/downloaddata?seid={sid}"
ALFRED_GRAPH_URL = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={ids}&vintage_date={vintages}"
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; macro-nowcast)"}
_MONTHS = [
    "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST",
    "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
]
_MONTH_NUM = {m: i for i, m in enumerate(_MONTHS, 1)}


def _http_get(url: str, timeout: float = 120) -> bytes:
    resp = requests.get(url, headers=_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.content


# --------------------------------------------------------------------------- PDF reports


def parse_pdf_text(text: str) -> dict:
    """Parse the ``pdftotext -layout`` text of one Advance Economic Indicators report.

    Returns ``{"release": date, "ref": date (month start), "values": {series: float}}``
    with the reference month's advance levels (SA, $ millions). Raises ``ValueError`` when
    a field is missing."""
    for ch in "‐‑‒–−":
        text = text.replace(ch, "-")
    m = re.search(r"FOR RELEASE AT [\d:]+ [AP]M E[DS]T, \w+, (\w+) (\d+), (\d{4})", text)
    if not m:
        raise ValueError("no release date")
    release = date(int(m.group(3)), _MONTH_NUM[m.group(1).upper()], int(m.group(2)))
    m = re.search(r"ADVANCE ECONOMIC INDICATORS REPORT,\s+(\w+)\s+(\d{4})", text)
    if not m:
        raise ValueError("no reference month")
    ref = date(int(m.group(2)), _MONTH_NUM[m.group(1).upper()], 1)

    def first_after(label: str, start: int) -> tuple[float, int]:
        mm = re.compile(label + r"\s+(-?[\d,]{4,})\s+(-?[\d,]{4,})").search(text, start)
        if mm is None:
            raise ValueError(f"no match for {label!r}")
        return float(mm.group(1).replace(",", "")), mm.end()

    t1 = text.find("Table 1.")
    sa = text.find("Seasonally Adjusted", t1)
    if t1 < 0 or sa < 0:
        raise ValueError("no Table 1 seasonally adjusted block")
    bal, i = first_after(r"Balance", sa)
    exp, i = first_after(r"Exports", i)
    imp, _ = first_after(r"Imports", i)
    t2 = text.find("Table 2.")
    if t2 < 0:
        raise ValueError("no Table 2")
    wh, i = first_after(r"Merchant\s+wholesale\s*\d?\s*trade,\s+total", t2)
    rt, _ = first_after(r"Retail\s*\d?\s+trade,\s+total", i)
    return {
        "release": release,
        "ref": ref,
        "values": dict(zip(ADVANCE_SERIES, (bal, exp, imp, wh, rt))),
    }


def _pdf_to_text(path: Path) -> str:
    out = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=True
    )
    return out.stdout


def load_pdf_reports(pdf_dir: Path) -> list[dict]:
    """Parse every ``*.pdf`` (via ``pdftotext``) and ``*.pdf.txt`` (already-extracted text)
    in ``pdf_dir``. Each file must parse."""
    pdf_dir = Path(pdf_dir)
    reports = []
    for path in sorted(pdf_dir.glob("*.pdf")) + sorted(pdf_dir.glob("*.pdf.txt")):
        text = path.read_text(errors="replace") if path.suffix == ".txt" else _pdf_to_text(path)
        try:
            reports.append(parse_pdf_text(text))
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return reports


def download_archive_pdfs(dest: Path, *, get=None) -> Path:
    """Download every archived report PDF listed on the Census historical-data page."""
    get = get or _http_get
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    page = get(ARCHIVE_URL).decode("utf-8", "replace")
    urls = sorted(set(re.findall(r'href="(https?://[^"]*?/advance_report\d{4}\.pdf)"', page)))
    if not urls:
        raise ValueError("no advance report links on the archive page")
    for url in urls:
        (dest / url.rsplit("/", 1)[1]).write_bytes(get(url))
    return dest


# --------------------------------------------------------------------------- ALFRED


def fetch_alfred_frames(*, since: str = "2017-11-01", get=None) -> dict[str, pd.DataFrame]:
    """Every vintage of each advance series from ALFRED, as long frames
    ``vintage_date, observation_date, value`` keyed by ALFRED id (all observations of each
    vintage; ``build_advance_history`` keeps the newest)."""
    get = get or _http_get
    frames = {}
    for sid in ALFRED_IDS:
        page = get(ALFRED_LIST_URL.format(sid=sid)).decode("utf-8", "replace")
        i = page.find('id="form_selected_vintage_dates"')
        j = page.find("</select>", i)
        vint = [v for v in re.findall(r'<option[^>]*value="([^"]*)"', page[i:j]) if v >= since]
        rows = []
        for k in range(0, len(vint), 12):
            chunk = vint[k : k + 12]
            url = ALFRED_GRAPH_URL.format(ids=",".join([sid] * len(chunk)), vintages=",".join(chunk))
            rd = list(csv.reader(io.StringIO(get(url).decode("utf-8", "replace"))))
            for r in rd[1:]:
                for c in range(1, len(r)):
                    if r[c] not in ("", "."):
                        vd = rd[0][c].rsplit("_", 1)[1]
                        rows.append((f"{vd[:4]}-{vd[4:6]}-{vd[6:]}", r[0], float(r[c])))
        frames[sid] = pd.DataFrame(rows, columns=["vintage_date", "observation_date", "value"])
    return frames


def _alfred_advance_rows(alfred_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One advance value per vintage: the vintage's newest observation (older ones are the
    prior month's revised level, which is not an advance estimate)."""
    parts = []
    for sid, series in ALFRED_IDS.items():
        df = alfred_frames.get(sid)
        if df is None or df.empty:
            continue
        df = df.assign(
            vintage_date=pd.to_datetime(df["vintage_date"]),
            observation_date=pd.to_datetime(df["observation_date"]),
        )
        newest = df.sort_values("observation_date").groupby("vintage_date").tail(1)
        parts.append(
            pd.DataFrame(
                {
                    "series": series,
                    "date": newest["observation_date"].dt.date.to_numpy(),
                    "value": newest["value"].astype(float).to_numpy(),
                    "available_from": newest["vintage_date"].dt.date.to_numpy(),
                }
            )
        )
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)


def build_advance_history(
    pdf_dir: Path | None, alfred_frames: dict[str, pd.DataFrame] | None, *, get=None,
    pdfs: bool = True,
) -> pd.DataFrame:
    """As-published advance history: long rows ``series, date (reference month), value,
    available_from (release date)``.

    Reference months through 2017-11 come from the PDFs only (ALFRED's Oct-Nov 2017 trade
    values are wrong). After that ALFRED is primary and a PDF value is kept only when
    ALFRED lacks that (series, month). With ``pdf_dir`` or ``alfred_frames`` ``None`` the
    data is downloaded (``get`` is injectable). ``pdfs=False`` (no ``pdftotext``) skips
    the PDFs: the history is ALFRED's, reference months after 2017-11 only."""
    if alfred_frames is None:
        alfred_frames = fetch_alfred_frames(get=get)
    if not pdfs:
        reports = []
    elif pdf_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            reports = load_pdf_reports(download_archive_pdfs(Path(tmp), get=get))
    else:
        reports = load_pdf_reports(pdf_dir)
    pdf = pd.DataFrame(
        [
            (series, r["ref"], value, r["release"])
            for r in reports
            for series, value in r["values"].items()
        ],
        columns=COLUMNS,
    )
    alfred = _alfred_advance_rows(alfred_frames)
    alfred = alfred[alfred["date"] > PDF_ONLY_THROUGH]
    have = set(zip(alfred["series"], alfred["date"]))
    pdf_keep = pdf[
        (pdf["date"] <= PDF_ONLY_THROUGH)
        | pd.Series([(s, d) not in have for s, d in zip(pdf["series"], pdf["date"])], index=pdf.index)
    ]
    out = pd.concat([pdf_keep, alfred], ignore_index=True)
    return out.sort_values(["series", "date", "available_from"]).reset_index(drop=True)[COLUMNS]


# --------------------------------------------------------------------------- live workbooks


def _ref_month(raw: pd.DataFrame) -> date:
    """Reference month of the current release: the first month-name header cell with a
    year in the row below."""
    for pos in range(len(raw) - 1):
        for col, cell in enumerate(raw.iloc[pos].tolist()):
            if isinstance(cell, str) and cell.strip().upper() in _MONTH_NUM:
                year = raw.iloc[pos + 1, col]
                if isinstance(year, (int, float)) and not pd.isna(year):
                    return date(int(year), _MONTH_NUM[cell.strip().upper()], 1)
    raise ValueError("no reference month header")


def parse_tab1(content: bytes, run_date: date) -> pd.DataFrame:
    """Goods balance, exports and imports (SA, Census basis) of the current release."""
    raw = pd.read_excel(io.BytesIO(content), header=None, engine="openpyxl")
    ref = _ref_month(raw)
    labels = [str(v).strip() if isinstance(v, str) else "" for v in raw.iloc[:, 0].tolist()]
    start = next(i for i, lab in enumerate(labels) if lab.lower() == "seasonally adjusted")
    values = {}
    for name, series in (("Balance", "advance_goods_balance"), ("Exports", "advance_exports"), ("Imports", "advance_imports")):
        pos = next(i for i in range(start, len(labels)) if labels[i] == name)
        values[series] = _first_number(raw.iloc[pos])
    return _live_frame(values, ref, run_date)


def parse_tab2(content: bytes, run_date: date) -> pd.DataFrame:
    """Seasonally adjusted wholesale and retail inventories of the current release."""
    raw = pd.read_excel(io.BytesIO(content), header=None, engine="openpyxl")
    ref = _ref_month(raw)
    labels = [str(v).strip() if isinstance(v, str) else "" for v in raw.iloc[:, 0].tolist()]
    start = next(i for i, lab in enumerate(labels) if re.fullmatch(r"Adjusted\d?", lab))
    values = {}
    for pattern, series in (
        (r"Merchant wholesale\d? trade, total", "advance_wholesale_inventories"),
        (r"Retail\d? trade, total", "advance_retail_inventories"),
    ):
        pos = next(i for i in range(start, len(labels)) if re.fullmatch(pattern, labels[i]))
        values[series] = _first_number(raw.iloc[pos])
    return _live_frame(values, ref, run_date)


def _first_number(row: pd.Series) -> float:
    for c in row.tolist()[1:]:
        if isinstance(c, (int, float)) and not isinstance(c, bool) and not pd.isna(c):
            return float(c)
    raise ValueError("no numeric value in row")


def _live_frame(values: dict[str, float], ref: date, run_date: date) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series": list(values),
            "date": ref,
            "value": list(values.values()),
            "available_from": run_date,
            "first_seen": run_date.isoformat(),
        }
    )


def refresh_advance(store: SeriesStore, run_date: date, *, fetch: bool = True, get=None,
                    budget_s: float | None = None, clock=time.monotonic) -> str | None:
    """Fetch the current advance release into the store. Never raises; returns an error
    string or None. The trade and inventories workbooks fail independently; one not
    started within ``budget_s`` seconds is an error (``BudgetExceeded``)."""
    if not fetch:
        return None
    deadline = Deadline(budget_s, clock)
    get = get or (lambda url: _http_get(url, timeout=deadline.timeout(120, SOURCE)))
    errors = []
    for name, url, parse in (("tab1adv", TAB1_URL, parse_tab1), ("tab2adv", TAB2_URL, parse_tab2)):
        try:
            deadline.check(SOURCE)
            content = get(url)
            store.snapshot_raw(SOURCE, content, f"{name}.xlsx", run_date)  # kept even if parsing fails
            frame = parse(content, run_date)
            store.upsert(SOURCE, frame)
        except Exception as exc:  # noqa: BLE001 - a source outage must never fail the run
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return "; ".join(errors) or None


# --------------------------------------------------------------------------- as-of view


def advance_or_full_asof(store: SeriesStore, full_monthly_asof: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    """Monthly ``trade_balance``, ``wholesale_inventories``, ``retail_inventories`` ($ millions),
    indexed by month start, as known before ``cutoff``.

    ``full_monthly_asof`` is the full-report value as of the cutoff, supplied by the caller
    from ALFRED vintages (BOPGTB goods balance, WHLSLRIMSA, RETAILIMSA; same three columns,
    month-start index).

    Inventories: the advance value (store, ``available_from < cutoff``) is used until the
    full report is out; the full-report value then replaces it (same basis). It also
    covers a month with no advance report (e.g. 2025-09, the shutdown).

    ``trade_balance`` stays on the Census basis throughout (ruling R7a). The advance goods
    balance is kept for a month even after the full report is out. BOPGTB is balance-of-
    payments basis and differs by a BOP adjustment, so for a month with no advance value
    it is converted: BOPGTB minus the latest (BOPGTB - advance) gap, taken from the most
    recent month that has both values as of the cutoff. With no such month BOPGTB is used
    unadjusted. A month with neither value is absent.
    """
    cols = list(OUTPUT_COLUMNS.values())
    adv = store.asof(cutoff)
    adv = adv[adv["series"].isin(OUTPUT_COLUMNS)]
    if len(adv):
        wide = adv.assign(date=pd.to_datetime(adv["date"])).pivot(index="date", columns="series", values="value")
        wide = wide.rename(columns=OUTPUT_COLUMNS).reindex(columns=cols)
    else:
        wide = pd.DataFrame(columns=cols, dtype=float)
    full = full_monthly_asof.reindex(columns=cols) if full_monthly_asof is not None else pd.DataFrame(columns=cols)
    full.index = pd.to_datetime(full.index)
    tb = "trade_balance"
    out = full.combine_first(wide).reindex(columns=cols).sort_index().astype(float)
    out[tb] = wide[tb].reindex(out.index)  # Census basis wherever an advance value exists
    both = pd.concat([wide[tb], full[tb]], axis=1, keys=["adv", "full"]).dropna()
    gap = float(both["full"].iloc[-1] - both["adv"].iloc[-1]) if len(both) else 0.0
    out[tb] = out[tb].fillna(full[tb].reindex(out.index).astype(float) - gap)
    out.index.name = None
    return out
