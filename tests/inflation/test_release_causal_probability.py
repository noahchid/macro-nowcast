import numpy as np
import pandas as pd
import pytest

from inflation.backtest.release_causal_probability import (
    _causal_store, attach_bootstrap, cadence_dates, causal_calibration,
    expanding_release_probs, interval_summary, summarize,
)
from inflation.data.released_panel import (build_asof_macro, first_release_series,
                                           publication_time)


def vintage_frame(releases):
    """releases: list of (observation, realtime_start, value) tuples."""
    frame = pd.DataFrame(releases, columns=["date", "realtime_start", "value"])
    frame["date"] = pd.to_datetime(frame["date"])
    frame["realtime_start"] = pd.to_datetime(frame["realtime_start"])
    frame["realtime_end"] = "2026-09-01"
    return frame


def index_history(months, first, step=0.4, revisions=None):
    """Monthly index levels with one release per month and optional revisions."""
    releases = []
    for i, month in enumerate(months):
        value = first + step * i
        releases.append((month, month + pd.offsets.MonthBegin(1) + pd.Timedelta(days=11), value))
    for month, day_offset, value in (revisions or []):
        releases.append((month, pd.Timestamp(month) + pd.DateOffset(months=day_offset), value))
    return vintage_frame(releases)


def test_publication_time_uses_verified_schedule_only_on_matching_day():
    state = {"sources": {"cpi": {"events": {"2026-03": "2026-04-10T08:30:00-04:00"}}}}
    stamp, provenance = publication_time("2026-03-01", "2026-04-10", state)
    assert provenance == "verified_schedule"
    assert stamp == pd.Timestamp("2026-04-10 08:30:00")
    # A schedule entry that disagrees with the archived release day must not be used.
    stamp, provenance = publication_time("2026-04-01", "2026-05-12", state)
    assert provenance == "alfred_next_day"
    assert stamp == pd.Timestamp("2026-05-13")


def test_first_release_yoy_ignores_later_revisions():
    months = pd.date_range("2024-01-01", periods=14, freq="MS")
    base = index_history(months, 100.0)
    revised = index_history(months, 100.0, revisions=[("2024-06-01", 3, 999.0)])
    original = first_release_series(base, "headline")
    changed = first_release_series(revised, "headline")
    row = original[original.target_month == "2025-01-01"].iloc[0]
    # 2025-01 YoY uses the first release of 2024-01 (100.0 vs 104.8), so the
    # June 2024 revision to 999.0 can never leak into the published rate.
    assert np.isclose(row.first_release_yoy, 4.8)
    pd.testing.assert_series_equal(changed.first_release_yoy, original.first_release_yoy)
    assert (original.latest_yoy != original.first_release_yoy).any()


def test_archive_start_vintage_is_not_certified_and_missing_values_are_preserved():
    frame = vintage_frame([
        ("2024-01-01", "2024-02-13", 100.0),
        ("2024-02-01", "2024-02-13", np.nan),      # archive start holds no February print
        ("2024-03-01", "2024-04-10", 101.0),
        ("2025-01-01", "2026-02-11", 102.0),
        ("2025-02-01", "2026-03-11", np.nan),
    ])
    table = first_release_series(frame, "headline")
    start_rows = table[table.release_date == pd.Timestamp("2024-02-13")]
    assert not start_rows.certified_first_release.any()
    february = table[table.target_month == pd.Timestamp("2024-02-01")].iloc[0]
    assert np.isnan(february.first_release_yoy)
    assert np.isnan(february.first_release_level)
    # No first-release 2024-01 print in this frame, so no 2025-01 YoY is certified.
    january_2025 = table[table.target_month == pd.Timestamp("2025-01-01")].iloc[0]
    assert not january_2025.certified_first_release


def test_asof_macro_excludes_values_released_after_the_cutoff():
    series_ids = {"cpi": "CPIAUCSL", "core_cpi": "CPILFESL", "cpi_shelter": "CUSR0000SAH1",
                  "oer": "CUSR0000SEHC", "cpi_rent": "CUSR0000SEHA"}
    frames = {}
    months = pd.date_range("2010-01-01", periods=40, freq="MS")
    for column, series_id in series_ids.items():
        frames[series_id] = index_history(months, 100.0, step=0.5,
                                          revisions=[("2013-03-01", 2, 500.0)])
    macro = build_asof_macro(frames, pd.Timestamp("2013-04-10"))
    # 2013-03's release lands on 2013-04-12, i.e. after the cutoff, so the month
    # is absent rather than back-filled with a later value.
    assert macro.index.max() == pd.Timestamp("2013-02-01")
    assert macro.loc["2013-02-01", "cpi"] == pytest.approx(100.0 + 0.5 * 37)
    later = build_asof_macro(frames, pd.Timestamp("2013-06-10"))
    assert later.loc["2013-03-01", "cpi"] == pytest.approx(500.0)
    assert "cpi_yoy" in macro.columns and "other_shelter_yoy" in macro.columns


def test_error_store_ignores_errors_that_were_not_yet_published():
    errors = pd.DataFrame({
        "forecast_date": pd.to_datetime(["2024-01-15", "2024-02-15"]),
        "target_month": pd.to_datetime(["2023-12-01", "2024-01-01"]),
        "horizon": [1, 1],
        "error": [0.5, 9.0],
        "available_at": pd.to_datetime(["2024-01-16", "2024-02-16"]),
    })
    visible = _causal_store(errors, pd.Timestamp("2024-02-15")).frame
    assert visible.error.tolist() == [0.5]


def _probability_rows(periods=14):
    months = pd.date_range("2024-01-01", periods=periods, freq="MS")
    forecast = 2.6 + 0.05 * np.arange(periods)
    return pd.DataFrame({
        "forecast_date": months + pd.Timedelta(days=14),
        "target_month": months,
        "horizon": 1,
        "forecast": forecast,
        "actual": forecast + np.resize([-0.1, 0.2, -0.3, 0.4], periods),
        "available_at": months + pd.offsets.MonthBegin(1) + pd.Timedelta(days=12),
    })


def test_future_labels_cannot_change_earlier_raw_probabilities():
    rows = _probability_rows()
    errors = rows.assign(error=rows.actual - rows.forecast)
    original = expanding_release_probs(rows, errors)
    changed = rows.copy()
    changed.loc[changed.target_month >= "2025-01-01", "actual"] = 25.0
    perturbed = expanding_release_probs(changed, changed.assign(
        error=changed.actual - changed.forecast))
    cutoff = pd.Timestamp("2024-12-15")
    assert np.allclose(original.loc[original.forecast_date <= cutoff, "prob_4.0"],
                       perturbed.loc[perturbed.forecast_date <= cutoff, "prob_4.0"], equal_nan=True)
    assert not np.allclose(original["prob_4.0"].dropna(), perturbed["prob_4.0"].dropna())


def test_calibrated_probabilities_use_only_released_error_pairs():
    rows = _probability_rows()
    errors = rows.assign(error=rows.actual - rows.forecast)
    detail = causal_calibration(rows, errors)
    assert len(detail) > 0
    assert (detail.n_isotonic_pairs < 60).all()
    assert detail.isotonic_active.sum() == 0            # far fewer than 60 pairs
    assert np.allclose(detail["isotonic_2.0"], detail["raw_t_blend_2.0"], equal_nan=True)
    assert detail.n_errors.min() >= 12
    covered = detail["covered_0.9"].dropna()
    assert set(covered.unique()) <= {0.0, 1.0}
    assert np.isfinite(detail["width_0.9"].dropna()).all()
    # The first scored forecast can only exist after the first outcome was released.
    assert detail.forecast_date.min() >= errors.available_at.min()


def test_zero_event_window_fails_closed_even_when_brier_improves():
    detail = pd.DataFrame({
        "target_month": pd.date_range("2025-01-01", periods=6, freq="MS"),
        "forecast_date": pd.date_range("2025-01-15", periods=6, freq="MS"),
        "horizon": 1,
        "forecast": 3.0,
        "actual": 3.2,
        "available_at": pd.date_range("2025-02-12", periods=6, freq="MS"),
        "n_errors": 20,
        "isotonic_active": False,
        "outcome_4.0": 1.0,
        "bootstrap_4.0": 0.5, "isotonic_4.0": 0.9, "raw_t_blend_4.0": 0.9,
        "empirical_residual_4.0": 0.9, "prior_frequency_4.0": 0.9, "blend50_4.0": 0.7,
        "bootstrap_lower_0.9": 2.0, "bootstrap_upper_0.9": 4.0,
        "core_bootstrap_lower_0.9": 2.0, "core_bootstrap_upper_0.9": 4.0,
        "bootstrap_lower_0.8": 2.2, "bootstrap_upper_0.8": 3.8,
        "core_bootstrap_lower_0.8": 2.2, "core_bootstrap_upper_0.8": 3.8,
        "covered_0.9": 1.0, "width_0.9": 1.0, "covered_0.8": 1.0, "width_0.8": 0.5,
    })
    row = summarize(detail, thresholds=[4.0]).iloc[0]
    assert row.events == 6 and row.nonevents == 0
    assert row.passes_isotonic_vs_bootstrap
    assert not row.rare_event_evidence
    assert row.fails_closed
    # Coverage is still reported separately rather than waived by the tail flag.
    intervals = interval_summary(detail, series="headline")
    assert len(intervals) == 4 and intervals.n.min() == 6


def test_cadence_dates_are_the_production_refit_day():
    dates = cadence_dates("2024-01-01", "2024-04-30")
    assert [d.strftime("%Y-%m-%d") for d in dates] == [
        "2024-01-15", "2024-02-15", "2024-03-15", "2024-04-15"]
    assert all(d.day == 15 for d in cadence_dates("2024-01-01", "2024-06-30"))


def test_attach_bootstrap_keeps_one_common_cohort():
    rows = _probability_rows()
    errors = rows.assign(error=rows.actual - rows.forecast)
    detail = causal_calibration(rows, errors)
    rows = rows.assign(headline_fc=2.6, core_fc=2.5, headline_persistence=2.7,
                       item_persistence_headline=2.8, core_persistence=2.6,
                       item_persistence_core=2.7, policy_id="p", model_version="m",
                       n_items_fitted=13, n_items_fallback=4,
                       **{f"prob_gt_{c:.2f}": 0.3
                          for c in (2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0)})
    for conf in (0.9, 0.8):
        rows[f"bootstrap_lower_{conf}"] = 1.0
        rows[f"bootstrap_upper_{conf}"] = 5.0
        rows[f"core_bootstrap_lower_{conf}"] = 1.0
        rows[f"core_bootstrap_upper_{conf}"] = 5.0
    merged = attach_bootstrap(rows, detail)
    assert len(merged) == len(detail)
    assert merged["bootstrap_2.0"].notna().all()
    assert np.allclose(merged["blend50_2.0"], 0.5 * merged["isotonic_2.0"] + 0.15, equal_nan=True)
