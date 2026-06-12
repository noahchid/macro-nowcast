"""Regression tests for the NFP double-differencing bug.

monthly_update.py --no-refresh loads labor_monthly.csv and re-applies the
NFP diff transform before re-saving. Historically this re-differenced the
already-differenced 'nfp' column, adding one difference order per run.
The fix stores PAYEMS levels explicitly in 'payems_level' and always
re-derives 'nfp' from it, so repeated runs are idempotent.
"""
import numpy as np
import pandas as pd
import pytest

from labor.data.fred_fetcher import apply_target_transforms, save_macro, validate_macro

CONFIG = {
    "targets": {
        "nfp": {"fred_id": "PAYEMS", "transform": "diff"},
        "unemployment": {"fred_id": "UNRATE", "transform": "level"},
    }
}


@pytest.fixture
def payems_levels_frame():
    """Frame as returned by a fresh FRED fetch: PAYEMS levels under 'nfp'."""
    dates = pd.date_range("2018-01-01", periods=60, freq="MS")
    rng = np.random.default_rng(7)
    levels = 150_000 + np.cumsum(rng.normal(150, 50, len(dates)))
    df = pd.DataFrame({"nfp": levels, "unemployment": 4.0}, index=dates)
    df.index.name = "date"
    return df


class TestApplyTargetTransforms:
    def test_levels_stored_and_nfp_is_first_diff(self, payems_levels_frame):
        out = apply_target_transforms(payems_levels_frame, CONFIG)
        assert "payems_level" in out.columns
        expected = payems_levels_frame["nfp"].diff(1)
        pd.testing.assert_series_equal(out["nfp"], expected, check_names=False)
        assert out["payems_level"].iloc[-1] > 100_000

    def test_reapplication_is_idempotent(self, payems_levels_frame):
        once = apply_target_transforms(payems_levels_frame, CONFIG)
        twice = apply_target_transforms(once, CONFIG)
        thrice = apply_target_transforms(twice, CONFIG)
        pd.testing.assert_frame_equal(once, thrice)

    def test_level_transform_targets_untouched(self, payems_levels_frame):
        out = apply_target_transforms(payems_levels_frame, CONFIG)
        assert (out["unemployment"] == 4.0).all()


class TestNoRefreshRoundTrip:
    def test_two_consecutive_no_refresh_runs_leave_nfp_unchanged(
        self, payems_levels_frame, tmp_path
    ):
        """Simulate monthly_update.py --refresh followed by two --no-refresh runs.

        Each --no-refresh run loads the saved CSV, re-applies the target
        transforms, and re-saves. 'nfp' must be identical after every cycle.
        """
        csv_path = tmp_path / "labor_monthly.csv"

        # Initial --refresh run: fetch levels, transform, save.
        macro = apply_target_transforms(payems_levels_frame, CONFIG)
        save_macro(macro, path=csv_path)
        nfp_after_refresh = macro["nfp"].copy()

        # Two consecutive --no-refresh runs: load -> transform -> save.
        for _ in range(2):
            macro = pd.read_csv(csv_path, index_col="date", parse_dates=True)
            macro = apply_target_transforms(macro, CONFIG)
            validate_macro(macro)
            save_macro(macro, path=csv_path)

        final = pd.read_csv(csv_path, index_col="date", parse_dates=True)
        np.testing.assert_allclose(
            final["nfp"].to_numpy(), nfp_after_refresh.to_numpy()
        )
        assert final["payems_level"].iloc[-1] > 100_000


class TestValidateMacro:
    def test_accepts_clean_frame(self, payems_levels_frame):
        macro = apply_target_transforms(payems_levels_frame, CONFIG)
        validate_macro(macro)  # should not raise

    def test_rejects_frame_without_level_column(self, payems_levels_frame):
        macro = apply_target_transforms(payems_levels_frame, CONFIG)
        with pytest.raises(ValueError, match="payems_level"):
            validate_macro(macro.drop(columns=["payems_level"]))

    def test_rejects_double_differenced_legacy_frame(self, payems_levels_frame):
        """Legacy corrupted shape: 'payems_level' itself holds a diff."""
        macro = apply_target_transforms(payems_levels_frame, CONFIG)
        corrupted = macro.copy()
        corrupted["payems_level"] = corrupted["payems_level"].diff(1)
        corrupted["nfp"] = corrupted["payems_level"].diff(1)
        with pytest.raises(ValueError):
            validate_macro(corrupted)

    def test_rejects_implausible_nfp_magnitudes(self, payems_levels_frame):
        macro = apply_target_transforms(payems_levels_frame, CONFIG)
        macro.loc[macro.index[-1], "nfp"] = 25_000.0  # not a plausible gain
        with pytest.raises(ValueError, match="implausible"):
            validate_macro(macro)

    def test_allows_2020_outliers(self, payems_levels_frame):
        macro = apply_target_transforms(payems_levels_frame, CONFIG)
        macro.loc["2020-04-01", "nfp"] = -20_500.0  # COVID month is exempt
        validate_macro(macro)  # should not raise

    def test_save_macro_fails_loudly_on_bad_frame(self, payems_levels_frame, tmp_path):
        macro = apply_target_transforms(payems_levels_frame, CONFIG)
        macro["payems_level"] = macro["payems_level"].diff(1)
        with pytest.raises(ValueError):
            save_macro(macro, path=tmp_path / "labor_monthly.csv")
