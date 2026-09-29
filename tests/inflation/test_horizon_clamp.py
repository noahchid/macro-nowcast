"""Beyond the calibrated range, inflation bands use horizon-3 released errors (item 40)."""
from types import SimpleNamespace
import pytest
from inflation import daily_update


class Calibrator:
    def __init__(self):
        self.seen = []
        self.store = SimpleNamespace(n=lambda: 40)
    def interval(self, point, h, confidence=0.9):
        self.seen.append(h)
        return point - h, point + h


def result(h):
    return SimpleNamespace(horizon=h, headline=3.0, core=2.5, confidence=0.9, headline_lower=None,
                           headline_upper=None, core_lower=None, core_upper=None, threshold_probs=None,
                           calibrated=False, core_calibrated=False)


@pytest.fixture(autouse=True)
def no_probabilities(monkeypatch):
    import inflation.nowcast.calibration_store as store
    monkeypatch.setattr(store, 'calibrated_threshold_probs', lambda cal, point, h: {'h': h})


@pytest.mark.parametrize('h,used', [(1, 1), (3, 3), (4, 3), (7, 3)])
def test_calibrator_horizon_is_clamped_to_three(h, used):
    headline, core, warnings = Calibrator(), Calibrator(), []
    res = result(h)
    daily_update.apply_calibration(res, headline, core, warnings)
    assert headline.seen == core.seen == [used]
    assert res.calibrated and res.core_calibrated and res.calibration_horizon == used
    assert (res.headline_lower, res.headline_upper) == (3.0 - used, 3.0 + used)
    assert res.threshold_probs == {'h': used}
    assert bool(warnings) == (h > 3)
    if h > 3:
        assert f'horizon {h} months exceeds' in warnings[0]


def test_missing_calibrator_or_horizon_leaves_bootstrap_fallback():
    for cal_hl, cal_cr, h in [(None, Calibrator(), 1), (Calibrator(), None, 1), (Calibrator(), Calibrator(), 0)]:
        res, warnings = result(h), []
        daily_update.apply_calibration(res, cal_hl, cal_cr, warnings)
        assert not res.calibrated and res.headline_lower is None and res.calibration_horizon is None
        assert warnings == []
