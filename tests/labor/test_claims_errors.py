"""Matching released-error bands for the promoted claims model (item 32)."""
import json
import numpy as np
import pandas as pd
import pytest
from labor import claims_errors as ce
from labor.models.claims_model import FEATURE_VERSION, LEGACY_FEATURE_VERSION


def ledger(n=60, horizon=1, start='2025-01-04', error=0.0):
    targets = pd.date_range(start, periods=n, freq='W-SAT')
    return pd.DataFrame({'target_period': targets, 'horizon_days': horizon,
                         'release_date': targets + pd.Timedelta(days=5),
                         'log_error': error + np.linspace(-.1, .1, n), 'source': 'replay'})


@pytest.mark.parametrize('days,bucket', [(1, 1), (2, 1), (3, 1), (6, 7), (7, 7), (4, None), (5, None), (0, None), (12, None)])
def test_horizon_buckets(days, bucket):
    assert ce.bucket(days) == bucket


def test_matching_errors_are_prior_released_same_bucket_and_windowed():
    errors = pd.concat([ledger(60, 1), ledger(60, 7, error=5.)])
    as_of = ledger(60, 1).release_date.iloc[40]
    got = ce.matching_errors(errors, 1, as_of)
    prior = errors[(errors.horizon_days == 1) & (errors.release_date < as_of)]
    assert len(got) == len(prior) == 40
    np.testing.assert_allclose(got, prior.log_error)
    late = errors.release_date.max() + pd.Timedelta(days=1)
    assert len(ce.matching_errors(errors, 1, late)) == ce.WINDOW
    assert ce.matching_errors(errors, 1, ledger(60, 1).release_date.iloc[10]) is None


def test_band_is_multiplicative_quantile_and_positive():
    errors = np.log(np.array([0.9, 1.0, 1.1] * 10))
    lo, hi = ce.band(200000., errors, confidence=.9)
    assert lo == pytest.approx(200000 * np.exp(np.quantile(errors, .05)))
    assert hi == pytest.approx(200000 * np.exp(np.quantile(errors, .95)))
    samples = ce.samples(200000., errors, 500, np.random.default_rng(1))
    assert (samples > 0).all() and set(np.round(samples, 6)) <= {180000., 200000., 220000.}


def test_first_release_records_only_latest_week_once(tmp_path):
    path = tmp_path / 'first.csv'
    weeks = pd.date_range('2026-09-05', periods=3, freq='W-SAT')
    weekly = pd.DataFrame({'icsa': [200000., 205000., 210000.]}, index=weeks)
    ce.record_first_release(weekly, path)
    revised = weekly.copy()
    revised.loc[weeks[-1], 'icsa'] = 999999.
    ce.record_first_release(revised, path)
    saved = pd.read_csv(path, parse_dates=['target_period'])
    assert saved.to_dict('records') == [{'target_period': weeks[-1], 'actual_first': 210000.}]


def write_record(root, run_date, target, point, version=FEATURE_VERSION, provenance='observed_run'):
    folder = root / 'labor_claims' / run_date
    folder.mkdir(parents=True, exist_ok=True)
    record = {'run_date': run_date, 'target_period': target, 'provenance': provenance,
              'signal': {'point_estimate': point, 'target_period': target,
                         'components': {'input_alignment': {'feature_version': version}}}}
    (folder / f'{run_date}-{version}-{provenance}-{point}.json').write_text(json.dumps(record))


def test_observed_errors_use_current_version_exact_horizons_and_first_release(tmp_path):
    root = tmp_path / 'records'
    write_record(root, '2026-09-30', '2026-09-26', 200000.)                          # Wed, h=1
    write_record(root, '2026-09-24', '2026-09-26', 190000.)                          # Thu, h=7
    write_record(root, '2026-09-28', '2026-09-26', 180000.)                          # Mon, h=3: not a seed horizon
    write_record(root, '2026-09-30', '2026-09-26', 1.0, version=LEGACY_FEATURE_VERSION)
    write_record(root, '2026-10-07', '2026-10-03', 200000.)                          # not yet released
    write_record(root, '2026-09-30', '2026-09-26', 1.0, provenance='restated')        # later rerun of a past date
    first = pd.DataFrame({'target_period': pd.to_datetime(['2026-09-26']), 'actual_first': [220000.]})
    got = ce.observed_errors(root, first).sort_values('horizon_days')
    assert got.horizon_days.tolist() == [1, 7]
    np.testing.assert_allclose(got.log_error, np.log([220000 / 200000, 220000 / 190000]))
    assert (got.source == 'observed').all()
    assert (got.release_date == pd.Timestamp('2026-10-01')).all()


def test_seed_is_production_spec_released_errors():
    seed = ce.load_seed()
    assert set(seed.horizon_days) == {1, 7}
    assert (seed.release_date > seed.target_period).all()
    assert not seed.duplicated(['target_period', 'horizon_days']).any()
    assert np.isfinite(seed.log_error).all()
