import pandas as pd
import pytest
from labor.data.release_outcomes import release_table, fetch_vintages
from labor.backtest.release_adapter import adapt_forecasts


def vintages(rows):
    return pd.DataFrame(rows, columns=['date', 'realtime_start', 'value'])


def test_payroll_delta_uses_previous_level_at_same_vintage():
    frame = vintages([
        ('2023-01-01', '2023-02-03', 1000),
        ('2023-01-01', '2023-03-10', 1050),
        ('2023-02-01', '2023-03-10', 1200),
        ('2023-01-01', '2023-04-07', 1060),
        ('2023-02-01', '2023-04-07', 1230),
        ('2023-02-01', '2024-01-01', 9999)])
    result = release_table(frame, 'nfp', '2023-05-01', '2023-02-01').iloc[0]
    assert result.actual_first == 150  # Not 1200 - first January level = 200.
    assert result.actual_revised == 170
    assert result.release_date == '2023-03-10'
    assert result.revised_as_of == '2023-05-01'


def test_payroll_missing_prior_vintage_cannot_borrow_future():
    frame = vintages([('2023-01-01', '2023-04-01', 1000),
                      ('2023-02-01', '2023-03-10', 1200)])
    assert release_table(frame, 'nfp', '2023-05-01').empty


@pytest.mark.parametrize('target', ['unemployment', 'icsa'])
def test_levels_first_valid_release_and_cutoff(target):
    frame = vintages([('2023-01-01', '2023-02-01', '.'),
                      ('2023-01-01', '2023-02-03', 4.0),
                      ('2023-01-01', '2023-03-03', 4.1),
                      ('2023-01-01', '2023-04-03', 4.2)])
    row = release_table(frame, target, '2023-03-31').iloc[0]
    assert row.actual_first == 4.0
    assert row.actual_revised == 4.1
    assert row.release_date == '2023-02-03'


def test_duplicate_vintages_rejected():
    row = ('2023-01-01', '2023-02-03', 4.0)
    with pytest.raises(ValueError, match='Duplicate'):
        release_table(vintages([row, row]), 'unemployment', '2023-03-31')


def test_cache_is_used_without_credentials_or_requests(tmp_path, monkeypatch):
    monkeypatch.delenv('FRED_API_KEY', raising=False)
    path = tmp_path/'ICSA_2023-01-01_2023-03-31.csv'
    vintages([('2023-01-07', '2023-01-12', 200000)]).to_csv(path, index=False)
    assert len(fetch_vintages('ICSA', '2023-01-01', '2023-03-31', tmp_path)) == 1


def test_adapter_preserves_unknown_run_time_and_revised_input_provenance():
    original = pd.DataFrame({'date': ['2023-01-01'], 'forecast': [150], 'actual': [160]})
    result = adapt_forecasts(original, 'nfp')
    assert result.as_of.isna().all()
    assert result.horizon_bucket.iloc[0] == 'unknown_as_of'
    assert result.input_vintage.iloc[0] == 'revised_cache'
    assert result.actual_cached.iloc[0] == 160
    assert 'target_period' not in original


def test_monthly_snapshot_excludes_same_day_and_future_releases():
    from labor.backtest.release_vintage_replay import monthly_snapshot
    from labor.data.fred_fetcher import _collect_fred_series, _load_config
    ids = set(_collect_fred_series(_load_config()).values()) | {'CCSA'}
    frames = {sid: vintages([('2023-01-01', '2023-02-03', 1000),
                             ('2023-01-01', '2023-03-10', 1100),
                             ('2023-02-01', '2023-03-10', 1200)]) for sid in ids}
    for frame in frames.values():
        frame['date'] = pd.to_datetime(frame.date)
        frame['realtime_start'] = pd.to_datetime(frame.realtime_start)
    before = monthly_snapshot(frames, pd.Timestamp('2023-03-10'))
    assert before.payems_level.dropna().iloc[-1] == 1000
    after = monthly_snapshot(frames, pd.Timestamp('2023-03-11'))
    assert after.nfp.loc['2023-02-01'] == 100
    assert before.index.max() == pd.Timestamp('2023-01-01')


def test_monthly_snapshot_requires_all_configured_predictors():
    from labor.backtest.release_vintage_replay import monthly_snapshot
    with pytest.raises(ValueError, match='Missing required predictor'):
        monthly_snapshot({}, pd.Timestamp('2023-03-10'))


def test_baseline_never_sees_target_release():
    from labor.backtest.release_vintage_replay import vintage_baselines
    frame = vintages([('2023-01-01', '2023-02-03', 4),
                      ('2023-02-01', '2023-03-10', 50)])
    frame['date'] = pd.to_datetime(frame.date)
    frame['realtime_start'] = pd.to_datetime(frame.realtime_start)
    result = vintage_baselines(frame, 'unemployment', pd.Timestamp('2023-02-01'),
                              pd.Timestamp('2023-03-10'))
    assert result['last_known'] == 4


def test_manifest_retains_content_addressed_inputs_across_cache_updates(tmp_path):
    import hashlib
    from labor.backtest.release_vintage_replay import snapshot_manifest
    source = tmp_path/'ICSA.parquet'
    source.write_bytes(b'original cache')
    output = tmp_path/'report'
    first = snapshot_manifest(output, {'ICSA': source})['raw_vintages']['ICSA']
    source.write_bytes(b'new cache')
    second = snapshot_manifest(output, {'ICSA': source})['raw_vintages']['ICSA']
    assert first['sha256'] == hashlib.sha256(b'original cache').hexdigest()
    assert first['snapshot_path'] != second['snapshot_path']
    assert (output/first['snapshot_path']).read_bytes() == b'original cache'
    assert (output/second['snapshot_path']).read_bytes() == b'new cache'
