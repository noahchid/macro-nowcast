import json
import numpy as np
import pandas as pd
from gdp.models.bridge_model import ComponentConfig
from gdp.backtest.government_validation import component_forecasts, baselines, component_metrics


def sample():
    rng=np.random.default_rng(53);dates=pd.date_range('2006-01-01',periods=60,freq='QS')
    frame=pd.DataFrame({'government_growth':rng.normal(2,1,60),'gov_employment_mom':rng.normal(0,.1,60),
                        'federal_expenditures_qoq':rng.normal(1,.5,60)},index=dates)
    cfg=ComponentConfig('government','Government',22,.17,'government','multivariate',
                        predictors=[{'name':'gov_employment','transform':'mom','lag':0},
                                    {'name':'federal_expenditures','freq':'quarterly','transform':'qoq','lag':0},
                                    {'name':'_ar1','lag':1}])
    return frame,cfg


def test_lagged_fiscal_backup_uses_bounded_released_source():
    panel,cfg=sample();target=panel.index[-1]
    panel.loc[panel.index[-2:],'federal_expenditures_qoq']=np.nan
    rows=component_forecasts(panel,target,panel.index[-2],cfg)
    by={r['policy']:r for r in rows}
    assert np.isnan(by['primary']['forecast'])
    candidate=by['lagged_fiscal_backup']
    assert candidate['fallback_used'] and np.isfinite(candidate['forecast'])
    audit=json.loads(candidate['feature_audit'])
    lag=next(r for r in audit if r['feature']=='federal_expenditures_lag1')
    assert lag['used_quarter']==str(panel.index[-3].date()) and lag['max_carry_quarters']==1
    panel.loc[panel.index[-3],'federal_expenditures_qoq']=np.nan
    by={r['policy']:r for r in component_forecasts(panel,target,panel.index[-2],cfg)}
    assert np.isnan(by['lagged_fiscal_backup']['forecast'])


def test_candidate_does_not_read_target_quarter_or_future_values():
    panel,cfg=sample();target=panel.index[-1]
    first=component_forecasts(panel,target,panel.index[-2],cfg)
    changed=panel.copy();changed.loc[target,'government_growth']=1e9
    changed.loc[target+pd.DateOffset(months=3),:]=1e9
    second=component_forecasts(changed,target,panel.index[-2],cfg)
    np.testing.assert_allclose([r['forecast'] for r in first],[r['forecast'] for r in second])


def test_baselines_keep_missing_calendar_quarters():
    panel,_=sample();target=panel.index[-1]
    expected=panel.loc[panel.index[-5:-1],'government_growth'].mean()
    assert baselines(panel,target)['mean4']==expected
    broken=panel.drop(panel.index[-3])
    assert np.isnan(baselines(broken,target)['mean4'])


def test_new_holes_are_scored_separately_from_paired_accuracy():
    rows=pd.DataFrame([{'quarter':'2025-Q4','ref_date':date,'policy':policy,'forecast':forecast,'actual_first':0.}
                       for date,policy,forecast in [('2025-12-01','primary',np.nan),('2025-12-01','backup',10.),
                                                    ('2025-12-02','primary',1.),('2025-12-02','backup',1.)]])
    scores=component_metrics(rows)
    scores=scores[(scores.window=='all')&(scores.policy=='backup')].set_index('scope')
    assert scores.loc['paired_primary','mae']==1
    assert scores.loc['primary_missing','mae']==10
    assert scores.loc['available','mae']==5.5


def test_released_baseline_carry_is_bounded_and_mean_stays_contiguous():
    panel,_=sample();target=panel.index[-1]
    panel.loc[panel.index[-2],'government_growth']=np.nan
    values=baselines(panel,target)
    assert np.isnan(values['last_growth'])
    assert values['last_released_bounded']==panel.government_growth.iloc[-3]
    assert np.isfinite(values['released_mean4_bounded'])
    panel.loc[panel.index[-3],'government_growth']=np.nan
    assert np.isnan(baselines(panel,target)['last_released_bounded'])
