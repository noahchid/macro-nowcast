import numpy as np
import pandas as pd
import pytest

from gdp.nowcast_hf.range import (
    MIN_DATES, bucket_for, ci_for, coverage_by_bucket, fit_range_table,
)


def _replay(errors_by_days: dict[int, list[float]], quarter="2018-Q1"):
    rows = []
    for days, errs in errors_by_days.items():
        for i, e in enumerate(errs):
            rows.append({"quarter": quarter, "ref_date": f"2018-01-{i + 1:02d}", "days_to_release": days,
                         "nowcast": 2.0 + e, "actual_advance": 2.0})
    return pd.DataFrame(rows)


def _spread(scale, n=20):
    return list(np.linspace(0.0, scale, n))


def test_range_monotone_toward_release():
    # The raw 8_21d quantile is wider than 22_45d's: the pass pools them.
    replay = _replay({3: _spread(1.0), 15: _spread(3.0), 30: _spread(2.0), 60: _spread(4.0), 90: _spread(5.0)})
    hw = fit_range_table(replay)["half_width"]
    order = [hw[b] for b in ("over75d", "46_75d", "22_45d", "8_21d", "1_7d")]
    assert order == sorted(order, reverse=True)
    assert hw["8_21d"] == pytest.approx(hw["22_45d"])  # pooled


def test_sparse_bucket_borrows():
    replay = _replay({3: _spread(1.0, n=MIN_DATES - 1), 15: _spread(2.0), 30: _spread(3.0), 60: _spread(4.0),
                      90: _spread(5.0)})
    t = fit_range_table(replay)
    assert t["buckets"]["1_7d"]["borrowed_from"] == "8_21d"
    assert t["half_width"]["1_7d"] == pytest.approx(t["half_width"]["8_21d"])


def test_ci_centered():
    t = {"half_width": {"1_7d": 0.5, "8_21d": 0.9, "22_45d": 1.2, "46_75d": 1.5, "over75d": 1.8}}
    assert ci_for(t, 3, 2.0) == (1.5, 2.5)
    assert ci_for(t, 0, 2.0) == (1.5, 2.5)  # release day uses the narrowest bucket
    assert ci_for(t, 100, 1.0) == pytest.approx((-0.8, 2.8))
    assert bucket_for(21) == "8_21d" and bucket_for(22) == "22_45d"


def test_excludes_covid_release_day_and_pre_2016_and_coverage_matches_level():
    errs = _spread(1.0, n=40)
    good = _replay({d: errs for d in (3, 15, 30, 60, 90)})
    noise = pd.concat([
        _replay({3: [50.0] * 5}, quarter="2020-Q2"),
        _replay({0: [50.0] * 5}),
        _replay({3: [50.0] * 5}, quarter="2015-Q4"),
    ])
    t = fit_range_table(pd.concat([good, noise]))
    assert t["buckets"]["1_7d"]["n"] == 40 and t["half_width"]["1_7d"] < 2
    cov = coverage_by_bucket(pd.concat([good, noise]), t)
    assert cov["1_7d"]["n"] == 40
    assert cov["1_7d"]["coverage"] >= 0.9
