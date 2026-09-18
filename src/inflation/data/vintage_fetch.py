"""ALFRED release-vintage retrieval for the inflation predictor panel.

Item #28 needs genuinely release-causal inputs: for a forecast produced on
day *d*, every predictor value must be the one that had actually been
published before *d*, including its revisions. The production monthly cache
(`data/processed/inflation_monthly.csv`) holds the *latest* revised values, so
it cannot certify availability. This module archives ALFRED release events per
series into `data/processed/inflation_vintages/`, using the shared bounded,
paginated client and hash-bound receipts from item #23.

Nothing here is fetched implicitly: callers either pass an existing cache or
opt in with an explicit end date. Missing series stay missing (no synthesis),
and every cache carries its retrieval audit so the replay can report coverage.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from shared.paths import DATA_PROC
from shared.vintage import PaginatedALFRED, cache_receipt, read_cache, write_cache

VINTAGE_DIR = DATA_PROC / "inflation_vintages"

# 2010-01 observation start needs one extra year for the first YoY value, and
# the release archive must reach back before the 2022-12 frozen cutoff so the
# training rows themselves can be reconstructed causally.
OBSERVATION_START = "2008-01-01"
REALTIME_START = "2000-01-01"
FETCH_WORKERS = 4


def series_map(config: dict | None = None) -> dict[str, dict]:
    """{fred_id: {'column', 'freq'}} for every series the inflation model uses."""
    from inflation.data.fred_fetcher import _collect_fred_series, _load_config

    if config is None:
        config = _load_config()
    monthly, daily = _collect_fred_series(config)
    mapping: dict[str, dict] = {}
    for column, series_id in {**monthly, **daily}.items():
        entry = mapping.setdefault(series_id, {"columns": [], "freq": "monthly"})
        if column not in entry["columns"]:
            entry["columns"].append(column)
    for column, series_id in daily.items():
        mapping[series_id]["freq"] = "daily"
    return mapping


def fetch_one(series_id: str, path: Path, end: str, refresh: bool = False,
              freq: str = "monthly") -> tuple[pd.DataFrame, dict]:
    """Return the cached vintage frame (verified receipt) or fetch and store it."""
    path = Path(path)
    if path.exists() and not refresh:
        return read_cache(path, series_id, OBSERVATION_START, end), cache_receipt(path, series_id)
    client = PaginatedALFRED(observation_start=OBSERVATION_START,
                             realtime_start=REALTIME_START, end=end)
    if not client.api_key:
        raise RuntimeError("FRED_API_KEY required to build inflation vintage archive")
    frame = client.get_series_all_releases(series_id)
    audit = dict(client.last_audit or {})
    audit["frequency"] = freq
    stored = write_cache(frame, path, series_id, audit)
    return stored, cache_receipt(path, series_id)


def fetch_all(end: str, refresh: bool = False, only: list[str] | None = None,
              folder: Path = VINTAGE_DIR) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Fetch/verify every configured series; report per-series failures."""
    mapping = series_map()
    if only:
        mapping = {sid: spec for sid, spec in mapping.items() if sid in set(only)}
    folder = Path(folder)
    frames: dict[str, pd.DataFrame] = {}
    receipts: dict[str, dict] = {}
    failures: dict[str, str] = {}

    def job(item):
        series_id, spec = item
        return series_id, fetch_one(series_id, folder / f"{series_id}.parquet", end,
                                    refresh=refresh, freq=spec["freq"])

    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        jobs = {pool.submit(job, item): item[0] for item in sorted(mapping.items())}
        for future, requested in jobs.items():
            try:
                series_id, (frame, receipt) = future.result()
            except Exception as exc:  # one bad series must not abort the batch
                failures[requested] = f"{type(exc).__name__}: {exc}"
                continue
            frames[series_id] = frame
            receipts[series_id] = receipt
    if failures:
        for series_id, message in failures.items():
            receipts[series_id] = {"status": "fetch_failed", "error": message}
    return frames, receipts


def load_cached(only: list[str] | None = None, folder: Path = VINTAGE_DIR,
                end: str | None = None) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Read whatever is already archived; never touches the network."""
    folder = Path(folder)
    mapping = series_map()
    if only:
        mapping = {sid: spec for sid, spec in mapping.items() if sid in set(only)}
    frames: dict[str, pd.DataFrame] = {}
    receipts: dict[str, dict] = {}
    for series_id in sorted(mapping):
        path = folder / f"{series_id}.parquet"
        if not path.exists():
            receipts[series_id] = {"status": "missing"}
            continue
        frames[series_id] = read_cache(path, series_id, OBSERVATION_START, end)
        receipts[series_id] = cache_receipt(path, series_id)
    return frames, receipts


def main() -> int:
    parser = argparse.ArgumentParser(description="Archive ALFRED release vintages for inflation")
    parser.add_argument("--end", default=pd.Timestamp.now().normalize().date().isoformat())
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--only", default=None, help="Comma-separated FRED series ids")
    args = parser.parse_args()
    only = [s.strip() for s in args.only.split(",")] if args.only else None
    frames, receipts = fetch_all(args.end, refresh=args.refresh, only=only)
    verified = sum(1 for r in receipts.values() if r.get("status") == "verified")
    for series_id in sorted(receipts):
        receipt = receipts[series_id]
        print(f"  {series_id:22s} {receipt.get('status','?'):18s} "
              f"rows={receipt.get('rows','-')} pages={receipt.get('api_pages','-')}")
    print(f"Archived {len(frames)} series ({verified} verified) under {VINTAGE_DIR}")
    return 0 if frames else 1


if __name__ == "__main__":
    raise SystemExit(main())
