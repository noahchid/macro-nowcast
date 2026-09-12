import numpy as np
import pandas as pd
import pytest
from labor.backtest.ensemble_learning import inverse_mse_weights, compare, payroll_baselines


def pairs():
    return pd.DataFrame({'target_period': ['2023-01-01','2023-02-01'],
        'forecast_date': ['2023-01-25','2023-02-25'],
        'release_date': ['2023-02-03','2023-03-03'],
        'ols': [101.,101.], 'ridge': [103.,103.], 'actual_first': [100.,100.]})


def test_weights_exclude_release_day_and_need_complete_window():
    frame=pairs()
    w1,w2,known=inverse_mse_weights(frame, '2023-03-03', window=2)
    assert (w1,w2)==(.5,.5)
    assert len(known)==1
    w1,w2,known=inverse_mse_weights(frame, '2023-03-04', window=2)
    assert w1==pytest.approx(.9)
    assert w2==pytest.approx(.1)


def test_nonfinite_pairs_and_duplicate_targets_not_independent_errors():
    frame=pairs()
    frame.loc[0,'ridge']=np.nan
    assert len(inverse_mse_weights(frame,'2023-04-01',window=2)[2])==1
    frame=pairs()
    with pytest.raises(ValueError,match='one forecast per target'):
        inverse_mse_weights(pd.concat([frame,frame.iloc[[0]]]),'2023-04-01')


def test_compare_uses_latest_target_month_pair_not_following_month_release_eve():
    frame=pairs().iloc[[0]].copy()
    late=frame.copy();late['forecast_date']='2023-02-02';late['ols']=10000.
    future=pairs().iloc[[1]].copy()
    frame=pd.concat([frame,late,future],ignore_index=True)
    frame['actual_revised']=100.;frame['last_known']=100.;frame['mean_3m']=100.
    frame['days_to_release']=(pd.to_datetime(frame.release_date)-pd.to_datetime(frame.forecast_date)).dt.days
    report=compare(frame,window=1)
    last=report[(report.target_period=='2023-02-01') & (report.model=='adaptive')].iloc[0]
    assert last.ols_weight==pytest.approx(.9)
    assert last.learning_pairs==1
    assert last.production_eligible


def test_payroll_baselines_use_same_vintage_difference_and_three_calendar_months():
    frame=pd.DataFrame({'date':pd.to_datetime(['2022-12-01','2023-01-01','2023-02-01','2023-03-01','2023-04-01']),
        'realtime_start':pd.to_datetime(['2023-01-06','2023-02-03','2023-03-03','2023-04-07','2023-05-05']),
        'value':[1000.,1100.,1220.,1360.,99999.]})
    baselines=payroll_baselines(frame,'2023-05-05','2023-04-01')
    assert baselines['last_known']==140.
    assert baselines['mean_3m']==120.


def test_month_bootstrap_retains_pairing_and_reports_missing_candidates():
    from labor.backtest.ensemble_learning import paired_month_bootstrap
    rows=[]
    for month,forecast in [('2023-01-01',1.),('2023-02-01',5.),('2023-03-01',np.nan)]:
        for model,value in [('equal',2.),('adaptive',forecast)]:
            rows.append(dict(target_period=month,forecast_date=month,model=model,forecast=value,
                actual_first=0.,learning_pairs=12,production_eligible=True))
    result=paired_month_bootstrap(pd.DataFrame(rows),'adaptive')
    assert result['n_expected_dates']==3
    assert result['n_common_dates']==2
    assert result['months']==2
    assert result['mae_change_candidate_minus_equal']==1.
    assert result['descriptive_90pct_interval']==[-1.,3.]
