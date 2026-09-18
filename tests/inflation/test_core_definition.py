import pickle

import numpy as np
import pandas as pd
import pytest

from inflation.models.aggregator import Aggregator, CORE_DEFINITION
from inflation.models.model_registry import build_item_configs, load_config
from inflation.nowcast import calibration_store as cs


def basket():
    config = load_config()
    return Aggregator(build_item_configs(config), config['groups'])


def test_core_points_and_samples_ignore_food_and_energy():
    agg = basket()
    points = {k: 2. for k in agg.configs}
    samples = {k: np.array([1., 2., 3.]) for k in agg.configs}
    for k, cfg in agg.configs.items():
        if cfg.group in {'food', 'energy'}:
            points[k] = 1000.
            samples[k] = np.array([np.nan, -999., 999.])
    assert agg.core(points) == pytest.approx(2.)
    np.testing.assert_allclose(agg.aggregate_samples(samples, include_energy=False), [1., 2., 3.])
    assert agg.headline(points) > 2.
    expected = sum(agg.configs[k].weight*v for k, v in points.items())/sum(c.weight for c in agg.configs.values())
    assert agg.headline(points) == pytest.approx(expected)
    interval = agg.core_interval(samples)
    assert interval['point'] == pytest.approx(2.)
    assert interval['lower'] == pytest.approx(1.1)
    assert interval['upper'] == pytest.approx(2.9)


def test_food_energy_only_cannot_produce_core():
    agg = basket()
    assert np.isnan(agg.core({'food_home': 3., 'energy': 5.}))
    assert np.isnan(agg.aggregate_samples({'energy': np.ones(10)}, include_energy=False)).all()


def test_core_error_loader_rejects_legacy_and_unstamped_rows(tmp_path):
    wf = tmp_path/'wf.csv'
    rc = tmp_path/'recaps.csv'
    pd.DataFrame([
        dict(train_end='2025-01-01', forecast_date='2025-02-01', horizon=1,
             predicted_core=2., actual_core=3., core_definition=version)
        for version in ['legacy_energy_only', CORE_DEFINITION]
    ]).to_csv(wf, index=False)
    pd.DataFrame([
        dict(target_month='2025-03', release_date='2025-04-10', final_fc_core=99., actual_core=3.),
        dict(target_month='2025-04', release_date='2025-05-10', final_fc_core=2., actual_core=3., core_definition=CORE_DEFINITION)
    ]).to_csv(rc, index=False)
    out = cs.load_error_frame('core', wf, rc)
    assert out['date'].dt.strftime('%Y-%m').tolist() == ['2025-02', '2025-04']
    pd.read_csv(wf).drop(columns='core_definition').to_csv(wf, index=False)
    assert len(cs.load_error_frame('core', wf, rc)) == 1


def test_legacy_bundle_rebuilds_only_core_calibration(tmp_path, monkeypatch):
    from inflation.nowcast.model_io import load_fitted_models
    from shared.calibration import Calibrator, ErrorStore
    old = Calibrator(store=ErrorStore(pd.DataFrame(columns=['date', 'horizon', 'error'])))
    corrected = Calibrator(store=old.store, meta={'core_definition': CORE_DEFINITION})
    monkeypatch.setattr(cs, 'build_calibrator', lambda series: corrected if series == 'core' else pytest.fail('headline rebuilt'))
    path = tmp_path/'models.pkl'
    path.write_bytes(pickle.dumps({'version': 1, 'models': {'calibrators': {'headline': 'keep', 'core': old}}}))
    models = load_fitted_models(path)
    assert models['calibrators']['core'] is corrected
    assert models['calibrators']['headline'] == 'keep'
    assert cs.compatible_calibrators(models['calibrators'])['core'] is corrected


def test_monthly_intervals_do_not_use_legacy_core_calibrator(monkeypatch):
    class Cal:
        def __init__(self, version, width):
            self.meta = {'core_definition': version}
            self.width = width
        def interval(self, point, h, confidence):
            return point-self.width, point+self.width
    monkeypatch.setattr(cs, 'build_calibrator', lambda series: Cal(CORE_DEFINITION, .5))
    frame = pd.DataFrame({'core_fc': [2.]}, index=pd.to_datetime(['2026-09-01']))
    result = cs.apply_calibrated_intervals(frame, {'core': Cal('legacy', 99.)})
    assert result.iloc[0].core_fc_lower == 1.5
    assert result.iloc[0].core_fc_upper == 2.5


def test_daily_and_monthly_paths_share_correct_core(tmp_path):
    from inflation.models.model_registry import build_models
    from inflation.forecast.forecaster import Forecaster
    from inflation.nowcast.daily_engine import DailyNowcastEngine
    from inflation.nowcast.news_decomposition import save_nowcast
    config = load_config()
    models = build_models(config)
    macro = pd.DataFrame({m.config.target_col: [100. if m.config.group in {'food', 'energy'} else 2.]
                          for m in models.values()}, index=pd.to_datetime(['2026-08-01']))
    monthly = Forecaster(models, basket()).forecast_with_intervals(macro, horizon=1, n_boot=20)
    daily = DailyNowcastEngine(models, basket(), config, {}).compute_nowcast(
        macro, pd.DataFrame(), monthly, pd.Timestamp('2026-09-17'), n_boot=20)
    assert monthly.iloc[0].core_fc == pytest.approx(2.)
    assert monthly.iloc[0].core_fc_lower == pytest.approx(2.)
    assert daily.core == pytest.approx(2.)
    np.testing.assert_allclose(daily.core_samples, 2.)
    save_nowcast(daily, tmp_path/'now.csv', tmp_path/'history.csv')
    assert pd.read_csv(tmp_path/'history.csv').iloc[0].core_definition == CORE_DEFINITION


@pytest.mark.parametrize('version', [None, CORE_DEFINITION])
def test_recap_inherits_final_forecast_definition(tmp_path, monkeypatch, version):
    from inflation.nowcast import forecast_tracker as ft
    path = tmp_path/'history.csv'
    rows = pd.DataFrame({'target_month': ['2026-08-01']*3, 'headline': [3.]*3, 'core': [2.]*3},
                        index=pd.date_range('2026-09-01', periods=3))
    if version:
        rows['core_definition'] = [None, None, version]
    rows.to_csv(path)
    monkeypatch.setattr(ft, 'RECAP_LOG', tmp_path/'recaps.csv')
    monkeypatch.setattr(ft, '_append_oos_errors', lambda recap: None)
    recap = ft.generate_recap('2026-08', path, actual_headline=3.1, actual_core=2.1)
    assert recap.core_definition == (version or 'legacy_energy_only')
    assert pd.read_csv(tmp_path/'recaps.csv').iloc[0].core_definition == recap.core_definition


def test_backtest_writer_updates_versioned_core_source(tmp_path, monkeypatch):
    from inflation.backtest.walk_forward import save_backtest_results
    target = tmp_path/'core/results.csv'
    monkeypatch.setattr(cs, 'CORE_WALKFORWARD_CSV', target)
    rows = pd.DataFrame({'core_definition': [CORE_DEFINITION, 'legacy_energy_only'], 'predicted_core': [2., 99.]})
    save_backtest_results(rows, tmp_path/'all.csv')
    assert pd.read_csv(target).predicted_core.tolist() == [2.]
