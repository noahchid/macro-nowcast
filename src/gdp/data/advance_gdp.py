#!/usr/bin/env python3
"""
advance_gdp.py — Advance (first-print) Real GDP target
=======================================================
The nowcast's scoring target. Real GDP QoQ SAAR, as first released by BEA
(the "advance" estimate), pulled from ALFRED via fredapi's first-release API.

Scoring against the advance print (not latest-revised) is required for a
like-for-like comparison with Atlanta Fed GDPNow, which is evaluated the same way.

    python src/data/advance_gdp.py            # fetch + save + print revision magnitude
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from shared.paths import ROOT
DATA_PROC = ROOT / "data" / "processed"

ADVANCE_SERIES = "A191RL1Q225SBEA"  # Real GDP, % change QoQ SAAR (first release = advance)


def fetch_advance_gdp(observation_start: str = "2005-01-01", *, refresh: bool = True, cache_dir: Path = None) -> pd.DataFrame:
    """Fetch advance (first-release) Real GDP QoQ SAAR + its release date per quarter.

    Returns a DataFrame indexed by quarter-start date with columns
    [gdp_growth_advance, advance_release_date] (the latter = the real BEA advance
    release date, taken from ALFRED's first realtime_start for each period).
    """
    from gdp.data.vintage_cache import load_releases
    allr = load_releases(ADVANCE_SERIES, cache_dir, refresh=refresh)
    first = allr.sort_values("realtime_start").groupby("date").first()
    df = pd.DataFrame({
        "gdp_growth_advance": first["value"].astype(float),
        "advance_release_date": first["realtime_start"],
    })
    df = df[df.index >= observation_start]
    df.index.name = "date"
    return df


def save_advance_gdp(df, path: Path = None) -> None:
    path = path or DATA_PROC / "gdp_quarterly_advance.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    # accept a Series (value only) or the full DataFrame
    if isinstance(df, pd.Series):
        df = df.to_frame("gdp_growth_advance")
    df.index.name = "date"
    df.to_csv(path)


def load_advance_gdp(path: Path = None) -> pd.Series:
    """Advance QoQ SAAR value per quarter (Series), for scoring."""
    path = path or DATA_PROC / "gdp_quarterly_advance.csv"
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    return df["gdp_growth_advance"]


def load_advance_release_dates(path: Path = None) -> pd.Series:
    """Advance release date per quarter (Series of Timestamps), for horizon calc."""
    path = path or DATA_PROC / "gdp_quarterly_advance.csv"
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    return pd.to_datetime(df["advance_release_date"])


def outcome_table(advance_frame: pd.DataFrame, revised: pd.Series) -> pd.DataFrame:
    """Scorecard targets: real first-release dates with latest revised comparison."""
    frame = advance_frame.rename(columns={"gdp_growth_advance": "actual_first",
                                          "advance_release_date": "release_date"}).copy()
    frame["actual_revised"] = revised.reindex(frame.index)
    frame["target_period"] = frame.index.strftime("%Y-%m-%d")
    frame["target"] = "gdp"
    frame["units"] = "percentage_points_qoq_saar"
    return frame[["target", "target_period", "release_date", "actual_first", "actual_revised", "units"]].reset_index(drop=True)


def revision_stats(advance: pd.Series, revised: pd.Series,
                   exclude: list[str] = None) -> dict:
    """Revision magnitude diagnostic, not a lower bound on forecast error."""
    j = pd.DataFrame({"advance": advance, "revised": revised}).dropna()
    if exclude:
        ex = [pd.Timestamp(q) for q in exclude]
        j = j[~j.index.isin(ex)]
    d = (j["revised"] - j["advance"]).abs()
    if len(d) == 0:
        return {"n": 0, "mean_abs": float("nan"), "std": float("nan"), "max_abs": float("nan")}
    return {
        "n": int(len(d)),
        "mean_abs": float(d.mean()),
        "std": float((j["revised"] - j["advance"]).std()),
        "max_abs": float(d.max()),
    }


def main():
    obs_start = "2005-01-01"
    print("Fetching advance (first-release) Real GDP + release dates ...")
    adv_df = fetch_advance_gdp(obs_start)
    save_advance_gdp(adv_df)
    print(f"  saved {len(adv_df)} quarters -> {DATA_PROC / 'quarterly_gdp_advance.csv'}")
    adv = adv_df["gdp_growth_advance"]

    revised = pd.read_csv(DATA_PROC / "gdp_quarterly.csv", index_col="date",
                          parse_dates=True)["gdp_growth"]
    covid = ["2020-01-01", "2020-04-01", "2020-07-01"]
    allf = revision_stats(adv, revised)
    exc = revision_stats(adv, revised, exclude=covid)
    print(f"\nRevision magnitude diagnostic (|revised - advance|):")
    print(f"  ALL      n={allf['n']:>3}  mean|rev|={allf['mean_abs']:.2f}pp  "
          f"std={allf['std']:.2f}  max={allf['max_abs']:.2f}")
    print(f"  ex-COVID n={exc['n']:>3}  mean|rev|={exc['mean_abs']:.2f}pp")
    print("  -> revision magnitudes are not a lower bound on first-release forecast error.")


if __name__ == "__main__":
    main()
