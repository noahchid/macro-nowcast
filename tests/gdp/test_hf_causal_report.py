import json

import numpy as np
import pandas as pd
import pytest

from gdp.backtest.hf_causal_report import evaluate, prepare_panel, training_rows, gate_choice


def panel(n=32):
    rows = []
    for i, quarter in enumerate(pd.date_range('2010-01-01', periods=n, freq='QS')):
        for offset in [40, 47]:
            value = np.sin(i*1.7) + (offset-40)*.001
            rows.append(dict(component='goods', target_quarter=quarter,
                             forecast_date=quarter+pd.Timedelta(days=offset),
                             label_release_date=quarter+pd.offsets.QuarterEnd()+pd.Timedelta(days=28),
                             horizon=2, baseline_kind='primary', baseline=2., actual_first=2.+value,
                             hf__x=value))
    return pd.DataFrame(rows)


def test_training_uses_released_labels_same_horizon_unique_quarters():
    data = prepare_panel(panel())
    current = next(data.tail(1).itertuples())
    # One prior label is delayed beyond the current forecast; another is a
    # fallback baseline with a different residual-generating process.
    delayed = data.target_quarter.unique()[-2]
    data.loc[data.target_quarter == delayed, 'label_release_date'] = current.forecast_date
    excluded = data.target_quarter.unique()[-3]
    data.loc[data.target_quarter == excluded, 'baseline_kind'] = 'release_fallback'
    out = training_rows(data, current, ['hf__x'], window=20)
    assert len(out) == 20 and out.target_quarter.is_unique
    assert (out.label_release_date < current.forecast_date).all()
    assert (out.forecast_date < current.forecast_date).all()
    assert not out.target_quarter.isin([delayed, excluded, current.target_quarter]).any()
    assert (out.horizon == current.horizon).all()
    assert (out.elapsed_days == current.elapsed_days).all()


def test_future_outcomes_and_features_cannot_change_earlier_predictions():
    original = panel()
    cutoff = original.target_quarter.unique()[25]
    first = evaluate(original, {'goods': ['x']}, min_obs=8, gate_quarters=4)
    changed = original.copy()
    changed.loc[changed.label_release_date >= cutoff, 'actual_first'] = 99999.
    changed.loc[changed.forecast_date >= cutoff, 'hf__x'] = 99999.
    second = evaluate(changed, {'goods': ['x']}, min_obs=8, gate_quarters=4)
    columns = ['baseline', 'expanding', 'rolling20', 'gated', 'gate_selected']
    pd.testing.assert_frame_equal(first.loc[first.forecast_date < cutoff, columns],
                                  second.loc[second.forecast_date < cutoff, columns])
    assert first.gate_selected.notna().any()
    for row in first.itertuples():
        if row.expanding_fit:
            assert row.expanding_latest_label_release < row.forecast_date
            assert len(json.loads(row.expanding_training_quarters)) == row.expanding_quarters


def test_missing_trained_feature_suppresses_adjustment_without_prefix_fallback():
    data = panel(20)
    data['hf__y'] = data.hf__x**2
    data.loc[data.index[-1], 'hf__y'] = np.nan
    out = evaluate(data, {'goods': ['x', 'y']}, min_obs=8, gate_quarters=4)
    final = out.iloc[-1]
    assert not final.expanding_fit and final['expanding'] == final.baseline
    assert not final.rolling20_fit and final.gated == final.baseline


def test_gate_cannot_count_repeated_runs_as_independent_released_quarters():
    data = prepare_panel(panel(2))
    current = next(prepare_panel(panel(4)).tail(1).itertuples())
    history = []
    for row in data.itertuples():
        for _ in range(50):
            history.append(dict(component=row.component, horizon=row.horizon,
                                target_quarter=row.target_quarter, label_release_date=row.label_release_date,
                                actual_first=3., baseline=0., expanding=3., rolling20=3.,
                                expanding_fit=True, rolling20_fit=True))
    chosen, audit = gate_choice(history, current, min_quarters=3)
    assert chosen is None
    assert audit['checks']['expanding']['quarters'] == 2


def test_duplicate_forecast_keys_rejected():
    data = panel(2)
    with pytest.raises(ValueError, match='Duplicate'):
        prepare_panel(pd.concat([data, data.iloc[:1]], ignore_index=True))


def test_report_refuses_a_panel_that_does_not_match_its_manifest(tmp_path):
    from gdp.backtest.hf_causal_report import run
    path = tmp_path/'panel.csv'
    panel(2).to_csv(path, index=False)
    path.with_suffix('.manifest.json').write_text(json.dumps({'panel_sha256': 'invalid'}))
    with pytest.raises(ValueError, match='checksum'):
        run(path, tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_gate_ranks_candidates_on_shared_dates():
    current = next(prepare_panel(panel(5)).tail(1).itertuples())
    history = []
    for i, quarter in enumerate(pd.date_range('2010-01-01', periods=3, freq='QS')):
        history.append(dict(component='goods', horizon=2, target_quarter=quarter,
                            label_release_date=quarter+pd.Timedelta(days=100),
                            baseline=0., actual_first=1., expanding=1., rolling20=0.5,
                            expanding_fit=True, rolling20_fit=i != 0))
    chosen, audit = gate_choice(history, current, min_quarters=3)
    assert chosen is None
    assert audit['dates'] == 2
    assert {v['quarters'] for v in audit['checks'].values()} == {2}


def test_versioned_state_reproduces_adjustment():
    import hashlib
    from gdp.nowcast.hf_adjust import HFAdjuster
    data = panel(12)
    result = evaluate(data, {'goods': ['x']}, min_obs=8, gate_quarters=4)
    row = result.iloc[-1]
    encoded = row.expanding_state
    assert hashlib.sha256(encoded.encode()).hexdigest() == row.expanding_state_sha256
    state = json.loads(encoded)
    assert state['horizon'] == 2 and state['research_only']
    model = HFAdjuster.from_dict(state['model'])
    values, _, _ = model.adjust({'goods': row.baseline}, pd.Series({'hf__x': data.iloc[-1].hf__x}))
    assert values['goods'] == pytest.approx(row['expanding'])
