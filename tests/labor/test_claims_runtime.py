from types import SimpleNamespace
import pytest
import numpy as np
import pandas as pd
from labor.claims_runtime import compatible_calibrators, ensure_current_claims
from labor.models.claims_model import FEATURE_VERSION
from labor.nowcast.daily_engine import DailyNowcastEngine


def test_only_legacy_claims_calibration_is_quarantined():
    monthly = object()
    old = {'icsa': object(), 'nfp': monthly}
    assert compatible_calibrators(old) == {'nfp': monthly}
    assert 'icsa' in old
    verified = SimpleNamespace(feature_version=FEATURE_VERSION)
    assert compatible_calibrators({'icsa': verified})['icsa'] is verified


def test_failed_upgrade_never_returns_legacy_fit():
    old = SimpleNamespace(model=object())
    safe, repaired, warning = ensure_current_claims(old, pd.DataFrame(), '2026-09-11', fit=lambda *a, **k: False)
    assert safe is not old and safe.model is None
    assert not repaired and 'withheld' in warning


def test_upgrade_reads_current_config_and_current_model_needs_no_fit():
    old = SimpleNamespace(model=object(), config='obsolete')
    def fit(model, frame, **kwargs):
        assert model.config != 'obsolete'
        model.model = object()
        model.feature_version = FEATURE_VERSION
        return True
    safe, repaired, warning = ensure_current_claims(old, pd.DataFrame(), '2026-09-11', fit=fit)
    assert repaired and warning is None
    assert ensure_current_claims(safe, pd.DataFrame(), '2026-09-11', fit=lambda *a, **k: 1/0) == (safe, False, None)


class Model:
    model = True
    feature_version = FEATURE_VERSION
    last_feature_audit = {}
    omitted_predictors = ['vix']
    def forecast_one(self, frame, target):
        self.received_target = target
        self.received_frame = frame
        return 210000.
    def bootstrap_samples(self, forecast, n_boot, rng):
        return np.full(n_boot, forecast)


def test_explicit_target_does_not_follow_current_iso_week_or_future_rows():
    claims = Model()
    weekly = pd.DataFrame({'icsa': [210000., 999999., np.inf]}, index=pd.to_datetime(['2026-08-29','2026-09-12','2026-09-19']))
    result = DailyNowcastEngine(claims, Model(), Model(), {}).compute_nowcast(weekly, pd.DataFrame(), pd.DataFrame(), pd.Timestamp('2026-09-07'), n_boot=5, calibrators={'icsa': object()})
    assert result.claims_target_period == '2026-09-05'
    assert claims.received_target == pd.Timestamp('2026-09-05')
    assert claims.received_frame.index.max() <= pd.Timestamp('2026-09-07')
    assert result.input_alignment['claims']['feature_version'] == FEATURE_VERSION
    assert result.input_alignment['claims']['interval_method'] == 'in-sample residual bootstrap'
    assert result.input_alignment['claims']['omitted_predictors'] == ['vix']


def test_engine_does_not_call_legacy_model():
    claims = Model()
    claims.feature_version = 'old'
    result = DailyNowcastEngine(claims, Model(), Model(), {}).compute_nowcast(pd.DataFrame({'icsa':[210000]}, index=pd.to_datetime(['2026-08-29'])), pd.DataFrame(),pd.DataFrame(),pd.Timestamp('2026-09-07'), n_boot=5)
    assert np.isnan(result.claims_forecast)
    assert not hasattr(claims, 'received_target')


@pytest.mark.parametrize("withhold", [False, True])
def test_daily_archive_keeps_explicit_target_and_version(monkeypatch, tmp_path, withhold):
    from labor import daily_update
    from labor.models.model_registry import build_target_configs
    from shared import model_io, forecast_archive
    from labor.data import ensemble_outcomes
    from labor.nowcast import calibration_store, news_decomposition
    from shared.signal import MacroSignal
    (tmp_path/'labor_models.pkl').touch()
    monkeypatch.setattr(daily_update, 'DATA_PROC', tmp_path)
    monkeypatch.setattr(daily_update, 'SIGNALS_DIR', tmp_path)
    bundle = {'claims_model': Model(), 'unemployment_model': Model(), 'nfp_model': Model(),
              'target_configs': build_target_configs(), 'calibrators': {'icsa': object()}}
    monkeypatch.setattr(model_io, 'load_models', lambda p: bundle)
    monkeypatch.setattr(ensemble_outcomes, 'ensure_payroll_vintages', lambda *a, **k: {})
    monkeypatch.setattr(forecast_archive, 'snapshot_files', lambda *a, **k: {})
    monkeypatch.setattr(news_decomposition, 'save_nowcast', lambda *a, **k: None)
    saved, archived = [], []
    monkeypatch.setattr(MacroSignal, 'save', lambda self, path: saved.append(self))
    monkeypatch.setattr(forecast_archive, 'archive_signal', lambda signal, **k: archived.append(signal))
    (tmp_path/'labor_claims.json').write_text('{"date":"2026-09-07"}')
    if withhold:
        bundle['claims_model'].forecast_one = lambda *a: np.nan
    weekly = pd.DataFrame({'icsa': [210000.]}, index=pd.to_datetime(['2026-08-29']))
    output = daily_update._run_model_forecasts(weekly, pd.DataFrame(), pd.DataFrame(), {}, pd.Timestamp('2026-09-07'), '2026-09-07', fetch_allowed=False)
    if withhold:
        assert not (tmp_path/'labor_claims.json').exists()
        assert all(s.system != 'labor_claims' for s in archived)
        assert len(archived) == 2
        return
    claims = next(s for s in archived if s.system == 'labor_claims')
    assert claims.target_period == '2026-09-05'
    assert claims.components['input_alignment']['feature_version'] == FEATURE_VERSION
    assert output['headline']['claims_target_period'] == claims.target_period
    assert claims in saved


def test_weekly_refit_uses_yaml_and_quarantines_claims_errors(monkeypatch, tmp_path):
    from labor import weekly_update, training
    from labor.data import weekly_fetcher
    from labor.models import claims_model
    from labor.nowcast import calibration_store
    from shared import model_io
    (tmp_path/'labor_models.pkl').touch()
    monkeypatch.setattr(weekly_update, 'DATA_PROC', tmp_path)
    monkeypatch.setattr(weekly_fetcher, 'load_weekly_config', lambda: {})
    monkeypatch.setattr(weekly_fetcher, 'load_weekly_hf', lambda: pd.DataFrame({'icsa':[210000.]},index=pd.to_datetime(['2026-08-29'])))
    monkeypatch.setattr(weekly_fetcher, 'compute_weekly_transforms', lambda frame, config: frame)
    bundle = {'target_configs': {'icsa':'old'}, 'calibrators': {'icsa': object()}}
    monkeypatch.setattr(model_io, 'load_models', lambda p: bundle)
    monkeypatch.setattr(training, 'fit_available', lambda model, frame: (setattr(model, 'model', True), setattr(model, 'training_metadata', {}), True)[-1])
    monkeypatch.setattr(calibration_store, 'build_all_calibrators', lambda: {'icsa':object()})
    saved=[]
    monkeypatch.setattr(model_io, 'save_models', lambda b,p: saved.append(b))
    weekly_update.main(fetch=False)
    assert saved[0]['target_configs']['icsa'].key == 'icsa'
    assert saved[0]['claims_model'].config is saved[0]['target_configs']['icsa']
    assert saved[0]['calibrators'] == {}


def test_claims_band_uses_matching_released_errors_without_disturbing_other_draws():
    from labor import claims_errors as ce
    weekly = pd.DataFrame({'icsa': [200000., 210000.]}, index=pd.to_datetime(['2026-08-22', '2026-08-29']))
    today = pd.Timestamp('2026-09-09')  # Wednesday; target 2026-09-05 is released Thursday 09-10: h=1
    targets = pd.date_range('2025-06-07', periods=60, freq='W-SAT')
    errors = pd.DataFrame({'target_period': targets, 'horizon_days': 1, 'release_date': targets + pd.Timedelta(days=5),
                           'log_error': np.log(np.linspace(.9, 1.1, 60)), 'source': 'replay'})
    engine = DailyNowcastEngine(Model(), Model(), Model(), {})
    base = engine.compute_nowcast(weekly, pd.DataFrame(), pd.DataFrame(), today, n_boot=50)
    result = engine.compute_nowcast(weekly, pd.DataFrame(), pd.DataFrame(), today, n_boot=50, claims_errors=errors)
    used = ce.matching_errors(errors, 1, today)
    assert result.claims_ci == pytest.approx(ce.band(210000., used))
    assert result.input_alignment['claims']['interval_method'] == 'matching released errors (1-day bucket, n=52)'
    assert (result.claims_samples > 0).all()
    np.testing.assert_array_equal(result.nfp_samples, base.nfp_samples)
    # Four days before release has no validated bucket: fall back and say so.
    early = engine.compute_nowcast(weekly, pd.DataFrame(), pd.DataFrame(), pd.Timestamp('2026-09-06'), n_boot=50, claims_errors=errors)
    assert early.claims_ci == base.claims_ci
    assert 'no matching released errors for horizon 4 days' in early.input_alignment['claims']['interval_method']
