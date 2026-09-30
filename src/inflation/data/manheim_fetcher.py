"""
manheim_fetcher.py — Automate fetching the Manheim Used Vehicle Value Index xlsx.

The Cox/Manheim public page publishes the monthly index as a downloadable .xlsx
named like "May-2026-Manheim-Used-Vehicle-Value-Index.xlsx". This module:

  - Scrapes the landing page for the latest xlsx link.
  - Compares the published month to the most-recent local file.
  - Downloads only if a newer month has been published.
  - Saves to data/external/manheim_<YYYY_MM>.xlsx (same naming used elsewhere).
  - Validates the downloaded file's schema before declaring success.

CLI:
    python src/data/manheim_fetcher.py            # check & download if new
    python src/data/manheim_fetcher.py --check    # print status; don't download

Designed for a monthly GitHub Actions cron. No actions/upload-artifact — the
downloaded file is committed straight to the repo by the workflow (matches the
existing daily-nowcast pattern).
"""
from __future__ import annotations

import argparse
import html
import re
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd

from shared.paths import ROOT
EXTERNAL_DIR = ROOT / "data" / "external"

MANHEIM_PAGE = (
    "https://site.manheim.com/en/services/consulting/used-vehicle-value-index.html"
)
ARTICLE_BASE = "https://www.coxautoinc.com/insights"
MONTHLY_APPENDS_CSV = EXTERNAL_DIR / "manheim_monthly_appends.csv"
INDEX_PLAUSIBLE_RANGE = (50.0, 500.0)
MOM_SANITY_PCT = 0.10  # reject if extracted value differs from prior > ±10%

# Matches links like "May-2026-Manheim-Used-Vehicle-Value-Index.xlsx".
_XLSX_LINK_RE = re.compile(
    r"""href=["']([^"']*?[A-Za-z]{3}-\d{4}-Manheim-Used-Vehicle-Value-Index\.xlsx)["']""",
    re.IGNORECASE,
)

# Filename → month parser. Matches "<Mon>-<YYYY>-Manheim..." anywhere in the path.
_MONTH_RE = re.compile(
    r"([A-Za-z]{3})-(\d{4})-Manheim-Used-Vehicle-Value-Index\.xlsx",
    re.IGNORECASE,
)

_MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}

# Local cached-file naming: "manheim_<YYYY>_<MM>.xlsx"
_LOCAL_RE = re.compile(r"^manheim_(\d{4})_(\d{2})\.xlsx$")


# ---------------------------------------------------------------------------
# Pure-logic helpers (network-free; tested)
# ---------------------------------------------------------------------------

def extract_xlsx_url(html: str, base_url: str = MANHEIM_PAGE) -> str | None:
    """Return the URL of the latest Manheim xlsx link in `html`, or None."""
    candidates = [m.group(1) for m in _XLSX_LINK_RE.finditer(html)]
    if not candidates:
        return None

    def _key(href: str) -> pd.Timestamp:
        month = parse_month_from_filename(href)
        return month if month is not None else pd.Timestamp("1900-01-01")

    candidates.sort(key=_key)
    latest = candidates[-1]
    return urljoin(base_url, latest)


def parse_month_from_filename(filename: str) -> pd.Timestamp | None:
    """Parse 'May-2026-Manheim-Used-Vehicle-Value-Index.xlsx' → Timestamp."""
    m = _MONTH_RE.search(filename)
    if not m:
        return None
    mon = _MONTHS.get(m.group(1).capitalize())
    if mon is None:
        return None
    return pd.Timestamp(year=int(m.group(2)), month=mon, day=1)


def latest_local_month(external_dir: Path = EXTERNAL_DIR) -> pd.Timestamp | None:
    """Latest month covered by data/external/manheim_<YYYY_MM>.xlsx, or None."""
    if not external_dir.exists():
        return None
    months = []
    for f in external_dir.glob("manheim_*.xlsx"):
        m = _LOCAL_RE.match(f.name)
        if not m:
            continue
        months.append(pd.Timestamp(year=int(m.group(1)),
                                   month=int(m.group(2)), day=1))
    return max(months) if months else None


def local_path_for_month(month: pd.Timestamp,
                         external_dir: Path = EXTERNAL_DIR) -> Path:
    """Local destination filename for a given month."""
    return external_dir / f"manheim_{month.year:04d}_{month.month:02d}.xlsx"


# ---------------------------------------------------------------------------
# Article scrape path (monthly text release, more frequently updated than xlsx)
# ---------------------------------------------------------------------------

_FULL_MONTH_NAMES = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]

# Catch "Manheim Used Vehicle Value Index to 213.1," variants:
#   "to <value>,"  /  "to <value> "  /  "to <value>." — comma/space/period after
# ... or "Index (MUVVI) in August was 208.2," (August 2026 article).
_ARTICLE_VALUE_RE = re.compile(
    r"Manheim\s+Used\s+Vehicle\s+Value\s+Index[^\d]*?\b(?:to|was)\s+(\d{2,4}(?:\.\d+)?)\b",
    re.IGNORECASE,
)


def article_url_for_month(month: pd.Timestamp, *, mid_month: bool = False) -> str:
    """Predictable insights-article URL for a given Manheim release."""
    month_name = _FULL_MONTH_NAMES[month.month - 1]
    prefix = "manheim-used-vehicle-value-index"
    mid = "mid-" if mid_month else ""
    return f"{ARTICLE_BASE}/{prefix}-{mid}{month_name}-{month.year}-trends/"


def extract_index_value_from_article(body: str) -> float | None:
    """Pull the headline index value from an insights article body.

    Returns None when no plausible value can be found — never returns an
    out-of-range number. The plausibility check is the first line of defence
    against article-prose changes silently injecting garbage.

    For a full HTML page only the article body is searched: the page head
    carries SEO descriptions that Cox has copied between articles (July and
    August 2026 pages both describe May's 209.2), which previously became the
    recorded value (#46). A page without the article-body marker returns None.
    """
    if re.search(r"<html|<head", body, re.IGNORECASE):
        start = re.search(r"""class=["']post-content["']""", body)
        if not start:
            return None
        body = body[start.end():]
    body = html.unescape(re.sub(r"<[^>]+>", " ", body)).replace("\xa0", " ")
    m = _ARTICLE_VALUE_RE.search(body)
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    lo, hi = INDEX_PLAUSIBLE_RANGE
    if not (lo < v < hi):
        return None
    return v


def fetch_article(month: pd.Timestamp, *, mid_month: bool = False) -> str:
    """Fetch the raw HTML/text of the Cox Automotive insights article."""
    return _http_get(article_url_for_month(month, mid_month=mid_month)).decode(
        "utf-8", errors="replace"
    )


def load_monthly_appends(path: Path | None = None) -> pd.DataFrame:
    """Load the project-controlled monthly-appends CSV (or return empty)."""
    # Resolved at call time so tests that redirect the module path never touch data/.
    path = Path(path) if path is not None else MONTHLY_APPENDS_CSV
    if not path.exists():
        return pd.DataFrame(columns=["date", "index_level", "mid_month", "source_url"])
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def upsert_monthly_append(month: pd.Timestamp, value: float, *,
                          mid_month: bool, source_url: str,
                          path: Path | None = None) -> None:
    """Insert-or-update a row for (month, mid_month) in the appends CSV."""
    path = Path(path) if path is not None else MONTHLY_APPENDS_CSV
    df = load_monthly_appends(path)
    mask = (df["date"] == month) & (df["mid_month"] == mid_month)
    new_row = {
        "date": month, "index_level": value, "mid_month": mid_month,
        "source_url": source_url,
    }
    if mask.any():
        df.loc[mask, ["index_level", "source_url"]] = [value, source_url]
    else:
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df = df.sort_values(["date", "mid_month"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def previous_full_month_value(month: pd.Timestamp,
                              appends_path: Path | None = None) -> float | None:
    """Return the most recent prior full-month index value, for MoM sanity check.

    Looks in the appends CSV first; falls back to the historical xlsx if the
    CSV doesn't have prior coverage.
    """
    df = load_monthly_appends(appends_path)
    df = df[(df["date"] < month) & (~df["mid_month"])]
    if not df.empty:
        return float(df.sort_values("date")["index_level"].iloc[-1])
    # Fallback: read the latest xlsx
    xlsx_files = sorted(EXTERNAL_DIR.glob("manheim_*.xlsx"))
    if not xlsx_files:
        return None
    try:
        x = pd.read_excel(xlsx_files[-1], sheet_name="DATA")
        lvl = x.set_index(x.columns[0])["Index (1/97 = 100)"].dropna()
        prior = lvl[lvl.index < month]
        return float(prior.iloc[-1]) if not prior.empty else None
    except Exception:
        return None


def scrape_one_article(month: pd.Timestamp, *, mid_month: bool) -> tuple[bool, str]:
    """Fetch + validate one article. Append to CSV on success.

    Returns (success, message). Failures are loud — they should propagate to
    a non-zero workflow exit so the user is notified.
    """
    url = article_url_for_month(month, mid_month=mid_month)
    label = f"{'mid-' if mid_month else ''}{month.strftime('%b %Y')}"
    try:
        body = fetch_article(month, mid_month=mid_month)
    except Exception as e:
        return False, f"  {label} fetch failed: {e}"
    value = extract_index_value_from_article(body)
    if value is None:
        return False, f"  {label} could not extract index value (article prose may have changed)"
    # MoM sanity guard against silent prose changes.
    prior = previous_full_month_value(month)
    if prior is not None:
        delta_frac = abs(value - prior) / prior
        if delta_frac > MOM_SANITY_PCT:
            return False, (
                f"  {label} value {value:.2f} differs from prior {prior:.2f} by "
                f"{delta_frac*100:.1f}% (> {MOM_SANITY_PCT*100:.0f}%) — refusing"
            )
    upsert_monthly_append(month, value, mid_month=mid_month, source_url=url)
    return True, f"  {label} OK: index={value:.2f}"


# ---------------------------------------------------------------------------
# Network + I/O (not unit-tested; exercised by the workflow)
# ---------------------------------------------------------------------------

def _http_get(url: str, timeout: int = 30) -> bytes:
    """Plain GET. Imported lazily so unit tests don't require requests."""
    import requests  # type: ignore
    headers = {
        # A few sites 403 plain Python user-agents; pretend to be a browser.
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
        )
    }
    r = requests.get(url, timeout=timeout, headers=headers)
    r.raise_for_status()
    return r.content


def fetch_landing_html(url: str = MANHEIM_PAGE) -> str:
    return _http_get(url).decode("utf-8", errors="replace")


def download_xlsx(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(_http_get(url))
    return dest


def validate_xlsx(path: Path) -> tuple[bool, str]:
    """Quick schema sanity check on a freshly-downloaded xlsx."""
    try:
        df = pd.read_excel(path, sheet_name="DATA")
    except Exception as e:
        return False, f"could not open: {e}"
    if "Index (1/97 = 100)" not in df.columns:
        return False, "missing 'Index (1/97 = 100)' column"
    lvl = df["Index (1/97 = 100)"].dropna()
    if lvl.empty:
        return False, "index column empty"
    last = float(lvl.iloc[-1])
    if not (50.0 < last < 500.0):
        return False, f"last level {last:.2f} outside plausible range"
    return True, f"OK (last level {last:.2f}, n={len(lvl)})"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _try_xlsx_refresh(check_only: bool) -> tuple[int, bool]:
    """Try to download a newer historical xlsx. Returns (exit_code, did_change)."""
    print("[xlsx-path] historical xlsx refresh check")
    local_month = latest_local_month()
    print(f"  Latest local xlsx month: {local_month.date() if local_month is not None else 'none'}")
    try:
        html = fetch_landing_html()
    except Exception as e:
        print(f"  WARN: could not fetch landing page: {e}")
        return 0, False  # xlsx refresh is best-effort; not a failure
    url = extract_xlsx_url(html)
    if url is None:
        print("  WARN: no Manheim xlsx link on landing page (Cox may not be publishing the xlsx)")
        return 0, False
    published_month = parse_month_from_filename(url)
    if published_month is None:
        print("  WARN: could not parse month from xlsx URL")
        return 0, False
    print(f"  Landing-page latest: {published_month.date()}  ({url})")
    if local_month is not None and published_month <= local_month:
        print("  No newer xlsx month published. Skipping.")
        return 0, False
    if check_only:
        print("  --check: would download xlsx but skipping.")
        return 0, False
    dest = local_path_for_month(published_month)
    print(f"  Downloading → {dest.relative_to(ROOT)}")
    download_xlsx(url, dest)
    ok, msg = validate_xlsx(dest)
    if not ok:
        print(f"  FAILED xlsx validation: {msg}")
        dest.unlink(missing_ok=True)
        return 2, False
    print(f"  Validated: {msg}")
    return 0, True


def _try_article_scrape(check_only: bool, run_date: date | None = None) -> tuple[int, bool]:
    """Scrape the latest 1-2 insights articles. Returns (exit_code, did_change)."""
    today = run_date or date.today()
    today_ts = pd.Timestamp(today)

    # Manheim publishes the full-month report for month M around the 7th of M+1.
    # The mid-month report for month M around the 22nd of M.
    # We attempt both: prior month full, current month mid-month.
    targets = [
        (pd.Timestamp(today_ts.year, today_ts.month, 1) - pd.DateOffset(months=1), False),
        (pd.Timestamp(today_ts.year, today_ts.month, 1), True),
    ]
    print("[article-path] monthly insights scrape")
    failures: list[str] = []
    successes = 0
    for month, mid_month in targets:
        if check_only:
            url = article_url_for_month(month, mid_month=mid_month)
            print(f"  --check: would scrape {url}")
            continue
        # Skip if we already have this exact (month, mid_month) row
        df = load_monthly_appends()
        already = ((df["date"] == month) & (df["mid_month"] == mid_month)).any()
        if already:
            print(f"  {'mid-' if mid_month else ''}{month.strftime('%b %Y')} already in appends — skipping")
            continue
        ok, msg = scrape_one_article(month, mid_month=mid_month)
        print(msg)
        if ok:
            successes += 1
        else:
            failures.append(msg.strip())

    # If we attempted any article and BOTH attempted articles failed, exit non-zero so the
    # workflow surfaces it. A single failure (e.g. mid-month doesn't exist yet) is OK as long
    # as the other succeeded or as long as we did skip-because-already-present.
    if failures and successes == 0 and not check_only:
        print("  ERROR: all article scrape attempts failed (see above)")
        return 2, False
    return 0, successes > 0


def backfill(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    """Re-scrape every full- and mid-month article in [start, end], overwriting rows.

    Months are processed in order so each month-over-month check compares with
    the freshly verified prior month. Missing articles are reported, not filled.
    """
    messages = []
    for month in pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="MS"):
        for mid_month in (False, True):
            ok, msg = scrape_one_article(month, mid_month=mid_month)
            messages.append(msg)
            print(msg)
    return messages


def main(check_only: bool = False) -> int:
    print("Manheim auto-fetch")
    xlsx_code, xlsx_changed = _try_xlsx_refresh(check_only)
    article_code, article_changed = _try_article_scrape(check_only)
    overall = max(xlsx_code, article_code)
    changed = xlsx_changed or article_changed
    print(f"\nResult: exit={overall}  changed={changed}")
    return overall


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="Print status; don't download, scrape, or write.")
    ap.add_argument("--backfill", nargs=2, metavar=("START", "END"),
                    help="Re-scrape and overwrite articles for months START..END (YYYY-MM).")
    args = ap.parse_args()
    if args.backfill:
        backfill(pd.Timestamp(args.backfill[0]), pd.Timestamp(args.backfill[1]))
        sys.exit(0)
    sys.exit(main(check_only=args.check))
