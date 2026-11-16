"""The nowcast's 90% range by horizon, from the final gated replay's errors.

``fit_range_table`` takes, per horizon bucket, the ``level`` quantile (default 0.90, ruling R1)
of ``|nowcast - actual_advance|`` over scored dates: 2016-Q1 onward, COVID 2020-Q1..Q3 out,
pre-release dates only (``days_to_release > 0``). Two adjustments, in this order:

* a bucket with fewer than ``MIN_DATES`` dates borrows the next wider bucket's quantile
  (the narrowest data-bearing wider bucket; if none, the nearest narrower one);
* an isotonic (pool-adjacent-violators, weighted by dates) pass makes the half-widths
  non-increasing toward the release.

The table is JSON-serialisable: ``{'level', 'buckets': {bucket: {'n', 'quantile', 'borrowed_from'}},
'half_width': {bucket: value}}``. ``ci_for`` centres the band on the headline.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gdp.nowcast_hf.config import NOWCAST_CONFIG_PATH

RANGE_PATH = NOWCAST_CONFIG_PATH.parent / "gdp_nowcast_range.json"
LEVEL = 0.90
MIN_DATES = 12
FIRST_QUARTER = "2016-Q1"
COVID_QUARTERS = ("2020-Q1", "2020-Q2", "2020-Q3")
# Narrowest horizon first: (label, first day, last day) of days_to_release.
BUCKETS = (("1_7d", 1, 7), ("8_21d", 8, 21), ("22_45d", 22, 45), ("46_75d", 46, 75), ("over75d", 76, 10**6))
NAMES = [b for b, _, _ in BUCKETS]


def bucket_for(days: float) -> str:
    """The bucket of ``days_to_release``; release day and later use the narrowest."""
    for label, _, hi in BUCKETS:
        if days <= hi:
            return label
    return BUCKETS[-1][0]


def scored_errors(replay: pd.DataFrame) -> pd.DataFrame:
    """``bucket, error`` (|nowcast - advance|) for the scored dates of ``replay``."""
    q = replay["quarter"].astype(str)
    err = (replay["nowcast"] - replay["actual_advance"]).abs()
    keep = ((q >= FIRST_QUARTER) & ~q.isin(COVID_QUARTERS) & (replay["days_to_release"] > 0)
            & np.isfinite(err.astype(float)))
    out = pd.DataFrame({"bucket": replay.loc[keep, "days_to_release"].map(bucket_for),
                        "error": err[keep], "quarter": q[keep]})
    return out


def _isotonic_non_increasing_toward_release(values: list[float], weights: list[float]) -> list[float]:
    """Weighted PAVA over buckets ordered widest horizon first: the result is non-increasing."""
    blocks: list[list[float]] = []  # [mean, weight, count]
    for v, w in zip(values, weights):
        blocks.append([v, w, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:  # an increase violates it: pool
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    return [b[0] for b in blocks for _ in range(b[2])]


def fit_range_table(replay: pd.DataFrame, level: float = LEVEL) -> dict:
    e = scored_errors(replay)
    wide_first = list(reversed(NAMES))
    n = {b: int((e["bucket"] == b).sum()) for b in NAMES}
    raw = {b: float(e.loc[e["bucket"] == b, "error"].quantile(level)) if n[b] else float("nan") for b in NAMES}
    if not any(n[b] >= MIN_DATES for b in NAMES) and not any(n.values()):
        raise ValueError("no scored dates to fit a range table")

    borrowed: dict[str, str | None] = {}
    value: dict[str, float] = {}
    for i, b in enumerate(NAMES):
        if n[b] >= MIN_DATES:
            value[b], borrowed[b] = raw[b], None
            continue
        wider = [w for w in NAMES[i + 1:] if n[w] >= MIN_DATES]
        narrower = [w for w in reversed(NAMES[:i]) if n[w] >= MIN_DATES]
        donor = (wider or narrower or [None])[0]
        if donor is None:
            raise ValueError(f"no bucket has {MIN_DATES} scored dates to borrow from")
        value[b], borrowed[b] = raw[donor], donor

    weights = [max(n[b], 1) for b in wide_first]
    iso = _isotonic_non_increasing_toward_release([value[b] for b in wide_first], weights)
    half = dict(zip(wide_first, iso))
    return {
        "level": level,
        "min_dates": MIN_DATES,
        "buckets": {b: {"n": n[b], "quantile": value[b], "borrowed_from": borrowed[b]} for b in NAMES},
        "half_width": {b: half[b] for b in NAMES},
    }


def ci_for(range_table: dict, days_to_release: float, center: float) -> tuple[float, float]:
    """The range around ``center`` for a nowcast ``days_to_release`` before the advance print."""
    h = float(range_table["half_width"][bucket_for(days_to_release)])
    return (center - h, center + h)


def coverage_by_bucket(replay: pd.DataFrame, table: dict) -> dict[str, dict]:
    """``{bucket: {'n', 'coverage'}}``: share of scored dates whose error is within the half-width."""
    e = scored_errors(replay)
    out = {}
    for b in NAMES:
        sub = e[e["bucket"] == b]
        if len(sub):
            out[b] = {"n": len(sub), "coverage": float((sub["error"] <= table["half_width"][b] + 1e-12).mean())}
    return out


def write_range_table(table: dict, path: Path = RANGE_PATH) -> Path:
    path = Path(path)
    path.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    return path


def load_range_table(path: Path | None = None) -> dict | None:
    path = Path(path or RANGE_PATH)
    return json.loads(path.read_text()) if path.exists() else None
