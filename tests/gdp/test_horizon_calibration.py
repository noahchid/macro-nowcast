import numpy as np
import pandas as pd
import pytest
from gdp.backtest.horizon_calibration import panel_from_trajectory, interval_metrics


def test_panel_retains_known_release_and_excludes_decision_day():
    data = pd.DataFrame({'quarter':['2026-Q1']*3,'ref_date':['2026-04-20','2026-04-29','2026-04-30'],
                         'days_to_release':[9,0,-1],'nowcast':[2.]*3,'actual_advance':[1.5]*3})
    result = panel_from_trajectory(data)
    assert len(result) == 1
    assert result.iloc[0].release_date == '2026-04-29'
    assert result.iloc[0].target_period == '2026-01-01'
    assert result.iloc[0].horizon == '8-21d'


def test_interval_score_penalizes_misses_and_reports_missing_bounds():
    data = pd.DataFrame({'actual_advance':[0.,3.,0.], 'lower':[-1.,-1.,np.nan], 'upper':[1.,1.,np.nan]})
    result = interval_metrics(data,'lower','upper',.9)
    assert result['expected'] == 3 and result['n'] == 2
    assert result['coverage'] == .5
    assert result['width'] == 2.
    assert result['interval_score'] == pytest.approx(22.)
