"""#42 production-conditions replay: as-of levels and the pre-registered gate."""
import numpy as np
import pandas as pd
from inflation.backtest.index_basket_release_causal import asof_levels, gate, months_between


def vintage(values):
    """values: [(observation month, released on, value)]"""
    return pd.DataFrame([{'date': pd.Timestamp(d), 'realtime_start': pd.Timestamp(r), 'value': v}
                         for d, r, v in values])


def test_asof_levels_use_only_values_released_before_cutoff_including_revisions():
    frame = vintage([('2012-12-01', '2013-01-16', 100.), ('2013-01-01', '2013-02-21', 101.),
                     ('2013-01-01', '2013-03-15', 101.5), ('2013-02-01', '2013-03-15', 102.)])
    levels = asof_levels({'X': frame}, pd.Timestamp('2013-03-15'), ids={'X': 'headline'})
    # Released on the cutoff day is not yet known; the earlier January print stands.
    assert levels.headline.to_dict() == {pd.Timestamp('2012-12-01'): 100., pd.Timestamp('2013-01-01'): 101.}
    later = asof_levels({'X': frame}, pd.Timestamp('2013-03-16'), ids={'X': 'headline'})
    assert later.loc['2013-01-01', 'headline'] == 101.5 and later.loc['2013-02-01', 'headline'] == 102.


def test_months_between():
    assert months_between('2024-03-15', '2024-01-01') == 2


def summary(values):
    rows = []
    for (panel, series, metric, window), (legacy, candidate) in values.items():
        rows += [dict(panel=panel, series=series, metric=metric, window=window, arm='legacy', value=legacy),
                 dict(panel=panel, series=series, metric=metric, window=window, arm='candidate', value=candidate)]
    return pd.DataFrame(rows)


def passing():
    values = {}
    for series in ('headline', 'core'):
        for panel in ('production_frozen', 'causal_expanding'):
            values[(panel, series, 'mae', 'all')] = (.30, .29)
            values[(panel, series, 'interval_score_90')] = None
        values[('causal_expanding', series, 'mae', 'shock2020_2021')] = (.50, .54)
    values = {k: v for k, v in values.items() if v is not None}
    for panel in ('production_frozen', 'causal_expanding'):
        for series in ('headline', 'core'):
            values[(panel, series, 'interval_score_90', 'all')] = (1.0, .9)
        values[(panel, 'headline', 'mean_brier', 'all')] = (.05, .04)
    return values


def test_gate_passes_only_when_every_requirement_holds():
    values = passing()
    assert gate(summary(values))['promote']
    shock = dict(values)
    shock[('causal_expanding', 'core', 'mae', 'shock2020_2021')] = (.50, .56)   # 12% worse
    result = gate(summary(shock))
    assert not result['3_shock_2020_2021_within_10pct'] and not result['promote']
    brier = dict(values)
    brier[('production_frozen', 'headline', 'mean_brier', 'all')] = (.05, np.nan)
    assert not gate(summary(brier))['5_brier']
