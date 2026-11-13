"""Production unemployment point adjustment (pre-registered candidate C)."""
import numpy as np
import pandas as pd
import pytest
import yaml

from labor.backtest import unemployment_bias as ub
from labor.nowcast.daily_engine import DailyNowcastEngine
from labor.nowcast.unemployment_adjustment import (
    METHOD, STATE_PATH, ShrinkageAdjuster, latest_released, load_adjuster, shrinkage_weight)
from shared.calibration import OOSCalibrator


def test_weight_is_clipped_origin_slope_over_window():
    last = np.full(40, 4.0)
    bridge = last + 0.3
    actual = last + 0.03          # bridge overshoots by 10x
    assert shrinkage_weight(bridge, last, actual) == pytest.approx(0.1)
    assert shrinkage_weight(bridge, last, last - 0.1) == 0.0          # clipped below
    assert shrinkage_weight(bridge, last, last + 0.9) == 1.0          # clipped above
    assert shrinkage_weight(bridge[:5], last[:5], actual[:5]) == 1.0  # too few receipts
    old = np.r_[np.full(10, 4.3), bridge[:36]]   # only the last 36 receipts count
    assert shrinkage_weight(old, np.r_[np.full(10, 4.0), last[:36]],
                            np.r_[np.full(10, 4.3), actual[:36]]) == pytest.approx(0.1)


def test_adjuster_applies_to_point_and_samples():
    adj = ShrinkageAdjuster(0.25, 36, '2026-08', '2026-09-04', 'x')
    assert adj.apply(4.5, 4.1) == pytest.approx(4.2)
    assert np.allclose(adj.apply_samples([4.1, 4.5, 4.9], 4.1), [4.1, 4.2, 4.3])
    assert np.isnan(adj.apply(4.5, np.nan))
    assert adj.stale('2027-02-01') and not adj.stale('2026-11-12')


def test_latest_released_ignores_future_rows():
    frame = pd.DataFrame({'unemployment': [4.2, 4.1, np.nan, 9.9]},
                         index=pd.to_datetime(['2026-06-01', '2026-07-01', '2026-08-01', '2026-12-01']))
    assert latest_released(frame, '2026-09-15') == (4.1, '2026-07')


def test_committed_state_loads_and_matches_its_receipts():
    adj = load_adjuster()
    assert adj is not None and adj.method == METHOD and 0.0 <= adj.weight <= 1.0
    state = yaml.safe_load(STATE_PATH.read_text())
    assert len(state['receipts']) == adj.n_receipts == state['window']


def test_tampered_state_fails_closed(tmp_path):
    state = yaml.safe_load(STATE_PATH.read_text())
    state['weight'] = 0.9
    path = tmp_path / 'state.yaml'
    path.write_text(yaml.safe_dump(state))
    with pytest.raises(ValueError, match='does not match'):
        load_adjuster(path)


class _Fixed:
    from labor.models.claims_model import FEATURE_VERSION as feature_version
    model = True

    def __init__(self, value):
        self.value = value

    def forecast_one(self, frame, today):
        return self.value

    def bootstrap_samples(self, fc, n_boot, rng):
        return fc + np.linspace(-0.3, 0.3, n_boot)


def test_engine_band_and_probabilities_follow_adjusted_point():
    monthly = pd.DataFrame({'unemployment': [4.2, 4.1]}, index=pd.to_datetime(['2026-09-01', '2026-10-01']))
    adj = ShrinkageAdjuster(0.1, 36, '2026-08', '2026-09-04', 'x')
    cal = OOSCalibrator(np.linspace(-0.2, 0.2, 60))
    engine = DailyNowcastEngine(_Fixed(np.nan), _Fixed(4.5), _Fixed(100.0), {}, unemployment_adjuster=adj)
    result = engine.compute_nowcast(pd.DataFrame(), monthly, pd.DataFrame(), pd.Timestamp('2026-11-12'),
                                    n_boot=50, calibrators={'unemployment': cal})
    assert result.unemployment_forecast == pytest.approx(4.14)
    lo, hi = cal.interval(4.14, level=0.90)
    assert result.unemployment_ci == pytest.approx((lo, hi))
    assert np.allclose(result.unemployment_samples, 4.1 + 0.1 * (4.5 + np.linspace(-0.3, 0.3, 50) - 4.1))
    audit = result.input_alignment['unemployment_adjustment']
    assert audit['levels_bridge_forecast'] == 4.5 and audit['latest_released'] == 4.1
    assert audit['latest_released_period'] == '2026-10' and audit['method'] == METHOD


def test_engine_without_adjuster_is_unchanged():
    monthly = pd.DataFrame({'unemployment': [4.1]}, index=pd.to_datetime(['2026-10-01']))
    engine = DailyNowcastEngine(_Fixed(np.nan), _Fixed(4.5), _Fixed(100.0), {})
    result = engine.compute_nowcast(pd.DataFrame(), monthly, pd.DataFrame(), pd.Timestamp('2026-11-12'), n_boot=10)
    assert result.unemployment_forecast == 4.5 and 'unemployment_adjustment' not in result.input_alignment


def _replay_frame():
    months = pd.date_range('2020-07-01', periods=50, freq='MS')
    rows = []
    for i, m in enumerate(months):
        release = m + pd.DateOffset(months=1) + pd.Timedelta(days=4)
        for day in (10, 25):
            rows.append(dict(target_period=m, release_date=release, forecast_date=m + pd.Timedelta(days=day),
                             production_comparable=True, L=4.0, P_forecast=4.3, actual_first=4.03))
    return pd.DataFrame(rows)


def test_backtest_candidate_c_uses_only_released_receipts():
    frame = ub.derive_corrections(_replay_frame())
    first = frame.iloc[0]
    assert first.C_weight == 1.0 and first.C_forecast == pytest.approx(4.3)   # no history yet
    last = frame.iloc[-1]
    assert last.C_weight == pytest.approx(0.1) and last.C_forecast == pytest.approx(4.03)


def test_write_production_state_round_trips(tmp_path):
    frame = ub.derive_corrections(_replay_frame())
    state_path, store_path = tmp_path / 'state.yaml', tmp_path / 'store.csv'
    state = ub.write_production_state(frame, 'abc', state_path=state_path, store_path=store_path)
    adj = load_adjuster(state_path)
    assert adj.weight == pytest.approx(state['weight']) == pytest.approx(0.1)
    store = pd.read_csv(store_path)
    assert len(store) == 50 and np.allclose(store.error, store.actual - store.forecast)
    # Store holds the ADJUSTED forecast's errors, not the bridge's.
    assert not np.allclose(store.forecast, 4.3)


def test_error_store_lives_outside_ci_cache_and_matches_state():
    """CI restores data/processed from cache; the adjusted store must not live there."""
    import hashlib
    from labor.nowcast.calibration_store import DATA_PROC, build_calibrator, error_store_path
    path = error_store_path('unemployment')
    assert DATA_PROC not in path.parents and path.parent == STATE_PATH.parent
    adj = load_adjuster()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == adj.error_store_sha256
    store = pd.read_csv(path)
    assert build_calibrator('unemployment').n_errors() == len(store) >= 30
    assert error_store_path('nfp').parent == DATA_PROC
