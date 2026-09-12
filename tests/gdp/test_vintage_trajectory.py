"""Isolated vintage replay integration: no production models, files, or network."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gdp.backtest import nowcast_trajectory as trajectory


def test_snapshot_fit_key_tracks_revisions_and_schema_not_object_identity():
    frame = pd.DataFrame({'x': [1., np.nan]}, index=pd.date_range('2020-01-01', periods=2))
    key = trajectory.snapshot_fit_key(frame)
    assert key == trajectory.snapshot_fit_key(frame.copy(deep=True))
    revised = frame.copy(); revised.iloc[0, 0] = 2.
    assert key != trajectory.snapshot_fit_key(revised)
    assert key != trajectory.snapshot_fit_key(frame.rename(columns={'x': 'y'}))
    assert key != trajectory.snapshot_fit_key(frame.set_axis(frame.index + pd.Timedelta(days=1)))


@pytest.mark.parametrize('revision_source', ['monthly', 'quarterly', 'hf'])
def test_vintage_replay_refits_revisions_and_uses_only_snapshot_training(monkeypatch, revision_source):
    import gdp.nowcast.hf_adjust as hf_module
    quarters = pd.date_range('2020-01-01', periods=13, freq='QS')
    target, previous = quarters[-1], quarters[-2]
    monthly = pd.DataFrame({'x': 1.}, index=pd.date_range(quarters[0], previous + pd.offsets.QuarterEnd(), freq='MS'))
    quarterly = pd.DataFrame({'gdp_growth': 2., 'goods_growth': 3.}, index=quarters)
    quarterly.loc[previous, 'goods_growth'] = np.nan  # component release independently unavailable
    quarterly.loc[target] = 999999.  # target-quarter poison must never train any model
    daily = pd.DataFrame({'vix': 4.}, index=pd.date_range(quarters[0], previous, freq='QS'))
    refs = pd.to_datetime(['2023-02-01', '2023-02-08', '2023-02-15'])
    releases = pd.Series(quarters + pd.offsets.QuarterEnd() + pd.Timedelta(days=28), index=quarters)
    fit_panels, factor_labels, kalman_labels, hf_fits, engine_calls = [], [], [], [], []

    def provider(ref):
        m, q, d = monthly.copy(), quarterly.copy(), daily.copy()
        if ref >= refs[1]:
            {'monthly': m, 'quarterly': q, 'hf': d}[revision_source].iloc[0, 0] = 7.
        return m, q, d, {'cutoff': str(ref.date())}

    class Bridge:
        def __init__(self, *args, **kwargs):
            self.residuals_clean = pd.Series(1., index=quarters[:-1])
        def fit(self, panel, train_end):
            fit_panels.append(panel.copy())
            assert pd.Timestamp(train_end) == previous
            assert pd.isna(panel.loc[previous, 'goods_growth'])
            assert panel.loc[panel.index >= target, ['goods_growth', 'gdp_growth']].isna().all().all()
            return True

    class Factor:
        def __init__(self, *args, **kwargs): pass
        def fit(self, panel, labels):
            factor_labels.append(labels.copy())
            assert labels.index.max() == previous and labels.max() < 999999.
            return True

    class Kalman(Factor):
        def fit(self, panel, labels):
            kalman_labels.append(labels.copy())
            assert panel.index.max() < target and labels.index.max() == previous
            return True

    class HF:
        @classmethod
        def from_config(cls, config): return cls()
        def fit(self, features, residuals, mapping, **kwargs):
            hf_fits.append(features.copy())
            assert features.vix.max() <= 7.
            assert pd.Timestamp(kwargs['train_end']) == previous
            return self

    class Engine:
        def __init__(self, *args, **kwargs): pass
        def compute_nowcast(self, panel, monthly_panel, daily_panel, ref, **kwargs):
            engine_calls.append(ref)
            assert monthly_panel.index.max() < target  # early-quarter snapshot still emits requested grid row
            assert pd.isna(panel.loc[previous, 'goods_growth'])
            assert daily_panel.vix.max() <= 7.
            return SimpleNamespace(ensemble_headline=2., bridge_headline=2., factor_headline=2., kalman_headline=2., ci_lower=1., ci_upper=3., component_forecasts={'goods': 2.})

    for name, cls in [('BridgeModel', Bridge), ('FactorModel', Factor), ('KalmanDFM', Kalman), ('DailyNowcastEngine', Engine)]:
        monkeypatch.setattr(trajectory, name, cls)
    monkeypatch.setattr(trajectory, 'GDPAggregator', lambda *args: object())
    monkeypatch.setattr(hf_module, 'HFAdjuster', HF)
    monkeypatch.setattr(hf_module, 'build_hf_quarterly', lambda frame, config: frame.copy())
    monkeypatch.setattr(hf_module, 'component_feature_map', lambda config: {'goods': ['vix']})
    result = trajectory.run_trajectory(
        quarterly, monthly * 999999., daily * 999999., {'goods': object()}, {},
        pd.Series([2.], index=[target]), releases, oos_start=str(target.date()), daily_config={},
        snapshot_provider=provider, reference_grid=pd.DataFrame({'quarter': '2023-Q1', 'ref_date': refs}))
    assert engine_calls == list(refs)
    assert len(fit_panels) == len(factor_labels) == len(kalman_labels) == len(hf_fits) == 2
    assert set(result.provenance) == {'input_vintage_replay'}
    assert result.source_audit.map(json.loads).tolist() == [{'cutoff': str(ref.date())} for ref in refs]
    assert fit_panels[0].x.iloc[0] == 1.
    if revision_source == 'monthly': assert fit_panels[1].x.iloc[0] > 1.
    if revision_source == 'quarterly': assert factor_labels[1].iloc[0] == 7.
    if revision_source == 'hf': assert hf_fits[1].vix.iloc[0] == 7.
