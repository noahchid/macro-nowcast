# tests for the repo-specific calibration wiring (src/nowcast/calibration_store.py)
import numpy as np
import pandas as pd
import pytest

from inflation.nowcast import calibration_store as cs


@pytest.fixture
def walkforward_csv(tmp_path):
    rows = []
    dates = pd.date_range("2019-01-01", periods=60, freq="MS")
    rng = np.random.default_rng(0)
    for te in dates:
        for h in (1, 2, 3):
            fd = te + pd.DateOffset(months=h)
            rows.append({
                "train_end": te, "forecast_date": fd, "horizon": h,
                "predicted_headline": 2.5 + 0.1 * h,
                "actual_headline": 2.5 + 0.1 * h + rng.normal(0, 0.3),
                "predicted_core": 3.0, "actual_core": 3.0 + rng.normal(0, 0.2),
            })
    path = tmp_path / "wf.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def recaps_csv(tmp_path):
    path = tmp_path / "recaps.csv"
    pd.DataFrame([{
        "target_month": "2026-04", "release_date": "2026-05-13",
        "actual_headline": 3.78, "actual_core": 2.74,
        "final_fc_headline": 2.38, "final_fc_core": 2.22,
        "error_headline": -1.40, "error_core": -0.52,
        "first_fc_headline": 2.38, "first_fc_core": 2.46, "n_days": 23,
    }]).to_csv(path, index=False)
    return path


class TestLoadErrorFrame:
    def test_merges_walkforward_and_recaps(self, walkforward_csv, recaps_csv):
        frame = cs.load_error_frame("headline", walkforward_csv, recaps_csv)
        assert {"known_time", "date", "horizon", "forecast", "actual"} <= set(frame.columns)
        recap_row = frame[frame["date"] == "2026-04-01"]
        assert len(recap_row) == 1
        assert recap_row.iloc[0]["horizon"] == 1
        assert recap_row.iloc[0]["actual"] == pytest.approx(3.78)

    def test_walkforward_wins_on_collision(self, walkforward_csv, tmp_path):
        # recap for a month the walk-forward already covers at h=1
        recap = tmp_path / "r.csv"
        pd.DataFrame([{
            "target_month": "2019-02", "release_date": "2019-03-12",
            "actual_headline": 9.99, "actual_core": 9.99,
            "final_fc_headline": 9.0, "final_fc_core": 9.0,
            "error_headline": 0.99, "error_core": 0.99,
            "first_fc_headline": 9.0, "first_fc_core": 9.0, "n_days": 20,
        }]).to_csv(recap, index=False)
        frame = cs.load_error_frame("headline", walkforward_csv, recap)
        row = frame[(frame["date"] == "2019-02-01") & (frame["horizon"] == 1)]
        assert len(row) == 1
        assert row.iloc[0]["actual"] != pytest.approx(9.99)

    def test_missing_files(self, tmp_path):
        frame = cs.load_error_frame("headline", tmp_path / "nope.csv",
                                    tmp_path / "nope2.csv")
        assert frame.empty


class TestBuildCalibrator:
    def test_real_repo_data_builds_and_calibrates(self):
        # Uses the repo's actual walk-forward CSV (n=249) — smoke + sanity.
        cal = cs.build_calibrator("headline")
        assert cal.store.n() > 100
        lo, hi = cal.interval(2.5, 1, confidence=0.90)
        assert np.isfinite(lo) and np.isfinite(hi) and lo < 2.5 < hi
        probs = cs.calibrated_threshold_probs(cal, 2.5, 1)
        vals = [probs[f"prob_gt_{c:.2f}"] for c in cs.PROB_THRESHOLDS]
        assert all(np.isfinite(v) and 0 < v < 1 for v in vals)
        assert all(a >= b for a, b in zip(vals, vals[1:]))  # monotone

    def test_core_has_no_isotonic_by_default(self):
        cal = cs.build_calibrator("core")
        assert cal.isotonic is None
        lo, hi = cal.interval(3.0, 2)
        assert lo < 3.0 < hi

    def test_covid_window_excluded(self):
        cal = cs.build_calibrator("headline", fit_isotonic=False)
        dates = cal.store.frame["date"]
        assert not ((dates >= "2020-03-01") & (dates <= "2021-06-01")).any()


class TestNowcastHorizon:
    def _macro(self, last_actual):
        idx = pd.date_range("2024-01-01", last_actual, freq="MS")
        return pd.DataFrame({"cpi_yoy": np.linspace(2, 3, len(idx))}, index=idx)

    def test_one_month_gap(self):
        macro = self._macro("2026-05-01")
        assert cs.nowcast_horizon(macro, pd.Timestamp("2026-06-01")) == 1

    def test_two_month_gap(self):
        macro = self._macro("2026-04-01")
        assert cs.nowcast_horizon(macro, pd.Timestamp("2026-06-01")) == 2

    def test_clamped_to_calibrated_range(self):
        macro = self._macro("2025-06-01")
        assert cs.nowcast_horizon(macro, pd.Timestamp("2026-06-01")) == 3
        assert cs.nowcast_horizon(macro, pd.Timestamp("2025-06-01")) == 1

    def test_no_cpi_column(self):
        assert cs.nowcast_horizon(pd.DataFrame(), pd.Timestamp("2026-06-01")) == 1


class TestApplyCalibratedIntervals:
    def test_overrides_nowcast_horizons_only(self):
        cals = cs.build_calibrators()
        idx = pd.date_range("2026-03-01", periods=6, freq="MS")
        fc = pd.DataFrame({
            "headline_fc": np.full(6, 2.5), "core_fc": np.full(6, 2.8),
            "headline_fc_lower": np.full(6, 2.4), "headline_fc_upper": np.full(6, 2.6),
            "core_fc_lower": np.full(6, 2.7), "core_fc_upper": np.full(6, 2.9),
        }, index=idx)
        out = cs.apply_calibrated_intervals(fc, cals)
        # h=1..3 replaced (conformal is much wider than the 0.2 bootstrap band)
        for i in range(3):
            w = out["headline_fc_upper"].iloc[i] - out["headline_fc_lower"].iloc[i]
            assert w > 0.3
        # h>3 untouched
        for i in range(3, 6):
            assert out["headline_fc_lower"].iloc[i] == pytest.approx(2.4)
            assert out["headline_fc_upper"].iloc[i] == pytest.approx(2.6)

    def test_widths_nondecreasing_in_horizon(self):
        cals = cs.build_calibrators()
        idx = pd.date_range("2026-03-01", periods=3, freq="MS")
        fc = pd.DataFrame({"headline_fc": np.full(3, 2.5),
                           "core_fc": np.full(3, 2.8)}, index=idx)
        out = cs.apply_calibrated_intervals(fc, cals)
        widths = (out["headline_fc_upper"] - out["headline_fc_lower"]).values
        assert widths[0] <= widths[1] <= widths[2]
