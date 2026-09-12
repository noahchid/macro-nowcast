import copy
from types import SimpleNamespace

import pandas as pd
import pytest

from labor.ensemble_history import build_history, refresh_history
from shared.forecast_archive import archive_signal


def receipt(day='2026-08-20', emitted='2026-08-20T16:00:00Z', record_id='one', **changes):
    record = dict(system='labor_payrolls', provenance='observed_run', run_date=day,
                  emitted_at=emitted, target_period='2026-08', record_id=record_id,
                  signal={'components': {'nfp_ensemble': {'ols': 120., 'ridge': 140.}}})
    record.update(changes)
    return record


def outcomes(actual=100., released='2026-09-04'):
    return pd.DataFrame([dict(target='nfp', target_period='2026-08-01',
                              release_date=released, actual_first=actual)])


def test_latest_monthly_pair_once_and_error_sign():
    early = receipt()
    late = receipt('2026-08-31', '2026-08-31T20:00:00Z', 'two')
    history = build_history([late, early, late], outcomes(), '2026-09-05')
    assert len(history) == 1 and history[0]['record_id'] == 'two'
    assert history[0]['target_period'] == '2026-08'
    assert (history[0]['ols_error'], history[0]['ridge_error']) == (20., 40.)
    same_time = receipt('2026-08-31', '2026-08-31T20:00:00Z', 'zzz')
    assert build_history([same_time, late], outcomes(), '2026-09-05')[0]['record_id'] == 'zzz'


def test_release_day_and_emission_calendar_guards():
    valid = receipt('2026-08-31', '2026-09-01T02:00:00Z')  # Still August 31 in NY.
    assert len(build_history([valid], outcomes(), '2026-09-05')) == 1
    assert build_history([valid], outcomes(), '2026-09-04') == []
    assert build_history([receipt('2026-08-31', '2026-09-01T05:00:00Z')], outcomes(), '2026-09-05') == []
    assert build_history([receipt('2026-08-20', '2026-08-20T16:00:00')], outcomes(), '2026-09-05') == []
    assert build_history([receipt()], outcomes(released='2026-08-20'), '2026-09-05') == []
    assert build_history([receipt()], outcomes(released='2026-10-01'), '2026-09-05') == []
    assert build_history([receipt()], outcomes(released='2026-08-21'), '2026-08-20') == []


@pytest.mark.parametrize('changes', [dict(provenance='restated'), dict(provenance='imported'),
                                    dict(system='labor_unemployment'), dict(target_period='2026-09'),
                                    dict(record_id=''), dict(emitted_at='invalid')])
def test_rejects_nonprospective_or_invalid_receipts(changes):
    assert build_history([receipt(**changes)], outcomes(), '2026-09-05') == []


@pytest.mark.parametrize('value', [None, float('nan'), float('inf'), '120', True])
def test_both_finite_numeric_component_forecasts_required(value):
    record = receipt()
    record['signal']['components']['nfp_ensemble']['ridge'] = value
    assert build_history([record], outcomes(), '2026-09-05') == []


def test_prior_scores_frozen_validated_and_not_anonymous():
    previous = build_history([receipt()], outcomes(), '2026-09-05')
    newer = receipt('2026-08-31', '2026-08-31T20:00:00Z', 'two')
    assert build_history([newer], outcomes(actual=999.), '2026-10-01', previous) == previous
    assert build_history([], [], '2026-10-01', previous) == previous
    assert build_history([], [], '2026-09-04', previous) == []
    invalid = copy.deepcopy(previous)
    invalid[0]['ols_error'] = 999.
    assert build_history([], [], '2026-10-01', invalid + [4., {'ols_error': 3.}]) == []
    assert build_history([], [], '2026-10-01', previous + invalid) == previous


def test_duplicate_normalized_outcomes_rejected():
    duplicate = outcomes().copy()
    duplicate['target_period'] = '2026-08'
    with pytest.raises(ValueError, match='Duplicate'):
        build_history([receipt()], pd.concat([outcomes(), duplicate]), '2026-09-05')


class Model:
    def __init__(self, previous=None):
        self.learning_history = previous or []
    def set_learning_history(self, values):
        self.learning_history = values


def test_missing_sources_retain_dated_history(tmp_path):
    prior = build_history([receipt()], outcomes(), '2026-09-05')
    model = Model(prior)
    status = refresh_history(model, '2026-09-06', tmp_path/'absent', tmp_path/'none.parquet')
    assert model.learning_history == prior
    assert status['preserved_targets'] == 1 and status['new_targets'] == 0
    assert status['status'] == 'degraded' and len(status['warnings']) == 1


def test_local_archive_and_same_vintage_payroll_difference(tmp_path):
    root = tmp_path/'archive'
    signal = dict(system='labor_payrolls', date='2026-08-20', target_period='2026-08',
                  components={'nfp_ensemble': {'ols': 120., 'ridge': 140.}})
    archive_signal(signal, archive_root=root, emitted_at=pd.Timestamp('2026-08-20T16:00:00Z'), code={})
    # Prior month's revised level at the release must be used, not its first level.
    vintages = pd.DataFrame(dict(date=pd.to_datetime(['2026-07-01','2026-07-01','2026-08-01']),
                                realtime_start=pd.to_datetime(['2026-08-07','2026-09-04','2026-09-04']),
                                value=[1000., 1020., 1120.]))
    path = tmp_path/'PAYEMS.parquet'
    vintages.to_parquet(path)
    model = Model()
    status = refresh_history(model, '2026-09-05', root, path)
    assert status['new_targets'] == 1 and status['status'] == 'ready'
    assert model.learning_history[0]['actual_first'] == 100.
    assert model.learning_history[0]['ols_error'] == 20.


def test_archive_runtime_preserves_earliest_scored_version(tmp_path):
    first = build_history([receipt()], outcomes(), '2026-09-05')
    changed = build_history([receipt()], outcomes(actual=999.), '2026-09-05')
    archive = tmp_path/'archive'
    for day, history in [('2026-09-05', first), ('2026-09-06', changed)]:
        signal = dict(system='labor_payrolls', date=day, target_period='2026-09', components={})
        archive_signal(signal, archive_root=archive, emitted_at=pd.Timestamp(day+'T16:00:00Z'), code={},
                       runtime={'nfp_learning_history': history})
    model = Model(changed)
    refresh_history(model, '2026-09-07', archive, tmp_path/'none')
    assert model.learning_history == first
    # No later emission may be read when rebuilding an earlier as-of day.
    earlier = Model()
    refresh_history(earlier, '2026-09-05', archive, tmp_path/'none')
    assert earlier.learning_history == []


def test_overflow_errors_and_premature_embedded_scores_rejected(tmp_path):
    enormous = receipt()
    enormous['signal']['components']['nfp_ensemble'] = {'ols': 1e308, 'ridge': 1e308}
    assert build_history([enormous], outcomes(actual=-1e308), '2026-09-05') == []
    history = build_history([receipt()], outcomes(), '2026-09-05')
    archive = tmp_path/'archive'
    archive_signal(dict(system='labor_payrolls', date='2026-09-04', target_period='2026-09'),
                   archive_root=archive, emitted_at=pd.Timestamp('2026-09-04T16:00:00Z'), code={},
                   runtime={'nfp_learning_history': history})
    model = Model()
    refresh_history(model, '2026-09-07', archive, tmp_path/'none')
    assert model.learning_history == []  # Claimed frozen score existed on release day.


def test_invalid_archive_receipt_retains_model_history(tmp_path):
    prior = build_history([receipt()], outcomes(), '2026-09-05')
    archive = tmp_path/'records/labor_payrolls/2026-09-05'
    archive.mkdir(parents=True)
    (archive/'bad.json').write_text('{"record_id":"bad"}')
    model = Model(prior)
    status = refresh_history(model, '2026-09-07', tmp_path, tmp_path/'none')
    assert model.learning_history == prior
    assert any('could not be validated' in message for message in status['warnings'])


def test_missing_final_pair_does_not_backtrack():
    earlier = receipt()
    latest = receipt('2026-08-31', '2026-08-31T20:00:00Z', 'final')
    latest['signal']['components'] = {}
    assert build_history([earlier, latest], outcomes(), '2026-09-05') == []
    latest['signal']['components'] = {'nfp_ensemble': {'ols': 120., 'ridge': float('nan')}}
    assert build_history([latest, earlier], outcomes(), '2026-09-05') == []


def test_missing_archive_is_quiet_expected_cold_start(tmp_path):
    path = tmp_path/'PAYEMS.parquet'
    pd.DataFrame(columns=['date', 'realtime_start', 'value']).to_parquet(path)
    status = refresh_history(Model(), '2026-09-07', tmp_path/'absent', path)
    assert status['status'] == 'awaiting_paired_outcomes'
    assert status['warnings'] == [] and not status['archive_available']
    assert status['archive_records'] == 0
