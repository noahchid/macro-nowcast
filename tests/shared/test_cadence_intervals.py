import numpy as np
import pandas as pd
import pytest
from shared.cadence_intervals import reconstruct, interval_history


def panel():
    dates=pd.date_range('2015-01-01',periods=40,freq='MS')
    return pd.DataFrame({'target':'nfp','policy':'scheduled','target_period':dates,
        'forecast_date':dates+pd.Timedelta(days=20),'release_date':dates+pd.offsets.MonthBegin()+pd.Timedelta(days=5),
        'calibration_refresh_date':dates+pd.Timedelta(days=15),'forecast':100.,'actual_first':np.arange(40)+100.,
        'ci_lower':90.,'ci_upper':110.,'production_target_match':True})


def test_future_and_unreleased_outcomes_never_calibrate_earlier_bands():
    data=panel();original=reconstruct(data);changed=data.copy()
    cutoff=data.forecast_date.iloc[35]
    changed.loc[changed.release_date>=cutoff,'actual_first']=9e9
    result=reconstruct(changed)
    cols=['forecast_date','policy','method','lower','upper','n_errors']
    pd.testing.assert_frame_equal(original.loc[original.forecast_date<=cutoff,cols],result.loc[result.forecast_date<=cutoff,cols])
    assert (result.history_last_release.dropna()<result.loc[result.history_last_release.notna(),'calibration_refresh_date']).all()


def test_last_matching_receipt_selected_before_removing_failure():
    data=panel();duplicate=data.iloc[[0]].copy();duplicate.forecast_date+=pd.Timedelta(days=1);duplicate.forecast=np.nan
    data=pd.concat([data,duplicate],ignore_index=True)
    row=data.iloc[35]
    known=interval_history(data,row)
    assert data.target_period.iloc[0] not in set(known.target_period)
    data.loc[data.target_period==data.target_period.iloc[1],'production_target_match']=False
    assert data.target_period.iloc[1] not in set(interval_history(data,row).target_period)


def test_claims_keeps_bootstrap_and_future_refresh_is_rejected():
    data=panel();data.target='icsa';result=reconstruct(data)
    assert set(result.interval_source)=={'residual_bootstrap'}
    data.loc[0,'calibration_refresh_date']=data.forecast_date.iloc[0]+pd.Timedelta(days=1)
    with pytest.raises(ValueError,match='Future'):reconstruct(data)


def test_monthly_small_sample_guard_and_signed_bias_shift():
    result=reconstruct(panel());selected=result[result.method=='production_method_reconstruction']
    assert selected.iloc[0].interval_source=='residual_bootstrap'
    assert selected.iloc[-1].interval_source=='reconstructed_pooled_oos'
    assert selected.iloc[-1].lower>100.


def test_summary_does_not_score_dates_missing_an_entire_policy():
    from shared.cadence_intervals import summarize
    data=panel();other=data.copy();other.policy='direct'
    rows=reconstruct(pd.concat([data,other],ignore_index=True))
    full=summarize(rows)
    first=rows.forecast_date.min()
    dropped=rows[~((rows.policy=='direct')&(rows.forecast_date==first))]
    summary=summarize(dropped)
    key=(summary.window=='all_prerelease')&(summary.scope=='fixed_grid')
    baseline=(full.window=='all_prerelease')&(full.scope=='fixed_grid')
    assert set(summary.loc[key,'paired_dates'])=={int(full.loc[baseline,'paired_dates'].iloc[0])-1}
