#!/usr/bin/env python3
"""Refresh high-frequency source caches without sending email.

Used by GitHub Actions after release windows so the next consolidated email
starts from a warm/current cache. Best effort by system/source: one provider
failure does not block the others, but the command fails if nothing refreshes.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _refresh_labor() -> int:
    n = 0
    from labor.data.weekly_fetcher import (
        load_weekly_config, fetch_weekly_fred, update_weekly_hf,
    )
    from labor.data.daily_fetcher import (
        load_daily_config, fetch_daily_fred, update_daily_hf,
    )
    cfg = load_weekly_config()
    weekly = fetch_weekly_fred(cfg)
    if not weekly.empty:
        out = update_weekly_hf(weekly)
        print(f"labor weekly: fetched {len(weekly)} rows; store {len(out)} rows")
        n += 1
    dcfg = load_daily_config()
    daily = fetch_daily_fred(dcfg)
    if not daily.empty:
        out = update_daily_hf(daily)
        print(f"labor daily: fetched {len(daily)} rows; store {len(out)} rows")
        n += 1
    return n


def _refresh_inflation() -> int:
    from inflation.data.daily_fetcher import (
        load_daily_config, fetch_daily_fred, update_daily_hf,
    )
    cfg = load_daily_config()
    daily = fetch_daily_fred(cfg)
    if daily.empty:
        return 0
    out = update_daily_hf(daily)
    print(f"inflation daily: fetched {len(daily)} rows; store {len(out)} rows")
    return 1


def _refresh_gdp() -> int:
    from gdp.data.daily_fetcher import (
        load_daily_config, fetch_daily_fred, update_daily_hf,
    )
    cfg = load_daily_config()
    daily = fetch_daily_fred(cfg)
    if daily.empty:
        return 0
    out = update_daily_hf(daily)
    print(f"gdp daily: fetched {len(daily)} rows; store {len(out)} rows")
    return 1


def main() -> int:
    refreshed = 0
    errors = []
    for name, fn in (
        ("labor", _refresh_labor),
        ("inflation", _refresh_inflation),
        ("gdp", _refresh_gdp),
    ):
        print(f"\n[{name}] refreshing high-frequency data", flush=True)
        try:
            refreshed += fn()
        except Exception:
            tb = traceback.format_exc()
            errors.append((name, tb))
            print(f"[{name}] refresh error:\n{tb}", flush=True)
    if errors:
        print("\nWarnings: some refresh tasks failed:")
        for name, tb in errors:
            print(f"- {name}: {tb.strip().splitlines()[-1]}")
    if refreshed == 0:
        print("ERROR: no high-frequency sources refreshed")
        return 1
    print(f"\nRefreshed {refreshed} source group(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
