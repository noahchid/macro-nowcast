"""Production training boundaries and compatibility with legacy configs."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from labor.training import fit_available, POLICY


class RecordingModel:
    def __init__(self, frequency='monthly', success=True):
        self.config = SimpleNamespace(key='x', frequency=frequency, train_end='2022-12-01')
        self.success = success
        self.calls = []

    def fit(self, frame, train_end):
        self.calls.append((frame.copy(), train_end))
        self.residuals = frame.x.dropna()
        return self.success


def test_monthly_fit_advances_beyond_evaluation_cutoff_and_excludes_current_month():
    dates = pd.date_range('2022-01-01', '2026-10-01', freq='MS')
    data = pd.DataFrame({'x': np.arange(len(dates), dtype=float)}, index=dates)
    model = RecordingModel()
    assert fit_available(model, data, '2026-09-11')
    assert model.calls[0][1] == '2026-08-01'
    assert model.calls[0][0].index.min() == data.index.min()
    assert model.calls[0][0].index.max() == pd.Timestamp('2026-08-01')
    assert model.config.train_end == '2022-12-01'
    assert model.training_metadata['policy'] == POLICY
    assert model.training_metadata['fitted_samples']['model']['end'] == '2026-08-01'


def test_missing_target_and_future_weekly_observations_cannot_extend_fit():
    frame = pd.DataFrame({'x': [1.,2.,np.nan,np.inf,5.]},
                         index=pd.to_datetime(['2026-08-15','2026-08-22','2026-08-29','2026-09-05','2026-09-12']))
    model = RecordingModel('weekly')
    assert fit_available(model, frame, '2026-09-11')
    assert model.calls[0][1] == '2026-08-22'


def test_asof_is_eastern_and_existing_frame_is_not_mutated():
    frame = pd.DataFrame({'x': [1.,2.]}, index=pd.to_datetime(['2026-08-01','2026-09-01']))
    saved = frame.copy()
    model = RecordingModel()
    assert fit_available(model, frame, '2026-10-01T01:00:00Z')
    assert model.calls[0][1] == '2026-08-01'  # still September 30 ET
    pd.testing.assert_frame_equal(frame, saved)


def test_no_target_or_failed_fit_does_not_claim_success():
    model = RecordingModel()
    assert not fit_available(model, pd.DataFrame(), '2026-09-11')
    assert not model.calls
    frame = pd.DataFrame({'x': [1.]}, index=pd.to_datetime(['2026-08-01']))
    failed = RecordingModel(success=False)
    assert not fit_available(failed, frame, '2026-09-11')
    assert not hasattr(failed, 'training_metadata')


def test_experiment_windows_cannot_use_future_targets():
    from labor.backtest.training_policy import window
    data = pd.DataFrame({'x': range(180)}, index=pd.date_range('2012-01-01', periods=180, freq='MS'))
    frozen, end = window(data, '2025-06-01', 'frozen')
    assert end == pd.Timestamp('2022-12-01')
    assert frozen.index.max() <= end
    rolling, end = window(data, '2025-06-01', 'rolling_5')
    assert rolling.index.min() == pd.Timestamp('2020-06-01')
    assert rolling.index.max() == end
