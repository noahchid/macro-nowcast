import numpy as np
import pandas as pd

from labor.backtest.claims_causal import weekly_snapshot, legacy_recursive, FINANCE


def frame(dates, releases, values):
    return pd.DataFrame({'date':pd.to_datetime(dates),'realtime_start':pd.to_datetime(releases),'value':values})


def test_weekly_snapshot_uses_only_available_vintages_and_completed_financial_weeks():
    weekly=frame(['2026-08-22','2026-08-29'],['2026-08-27','2026-09-03'],[210000.,220000.])
    financial=frame(['2026-08-28','2026-09-01','2026-09-02'],['2026-08-28','2026-09-01','2026-09-03'],[1.,9.,100.])
    frames={'ICSA':weekly,'CCSA':weekly,**{sid:financial for sid in FINANCE.values()}}
    snapshot=weekly_snapshot(frames,pd.Timestamp('2026-09-03'))
    assert snapshot.icsa.dropna().index.max()==pd.Timestamp('2026-08-22')
    assert snapshot.vix.dropna().index.max()==pd.Timestamp('2026-08-29')
    assert snapshot.vix.dropna().iloc[-1]==1.


def test_legacy_multistep_rolls_forward_only_own_predictions_and_keeps_inputs():
    panel=pd.DataFrame({'icsa':[100.,101.]},index=pd.to_datetime(['2026-08-15','2026-08-22']))
    original=panel.copy(deep=True);dates=[]
    class Model:
        def forecast_one(self, data, day):
            dates.append(day)
            return data.icsa.dropna().iloc[-1]+1
    predicted=legacy_recursive(Model(),panel,pd.Timestamp('2026-09-12'))
    assert predicted==104. and len(dates)==3
    assert dates[0]==pd.Timestamp('2026-08-29') and dates[-1]==pd.Timestamp('2026-09-12')
    pd.testing.assert_frame_equal(panel,original)


def test_financial_comparison_uses_common_dates_not_longer_baseline_history():
    from labor.backtest.claims_causal import paired_scores
    rows=[]
    for period in ['2025-01-04','2025-01-11']:
        for name in ['legacy_core','corrected_core','last_known','last_four_week_mean','ar1','corrected_financial_experimental']:
            rows.append({'target_period':period,'horizon_days':1,'model':name,'actual_first':100.,
                         'forecast':np.nan if name=='corrected_financial_experimental' and period=='2025-01-04' else 110.})
    scores=paired_scores(pd.DataFrame(rows))
    assert set(scores.query('cohort == "core_and_baselines"').n)=={2}
    assert set(scores.query('cohort == "financial_common"').n)=={1}
    assert set(scores.mae)=={10.}


def test_paired_before_2023_excludes_later_and_missing_forecasts():
    from labor.backtest.claims_causal import paired_scores
    rows=[]
    for period in ['2022-12-17','2022-12-24','2023-01-07']:
        for name in ['legacy_core','corrected_core','last_known','last_four_week_mean','ar1']:
            rows.append({'target_period':period,'horizon_days':7,'model':name,'actual_first':100.,
                         'forecast':np.nan if name=='corrected_core' and period=='2022-12-24' else 110.})
    scores=paired_scores(pd.DataFrame(rows))
    selected=scores.query('cohort == "core_and_baselines" and window == "before_2023"')
    assert len(selected)==5
    assert set(selected.n)=={1}
    assert set(selected.mae)=={10.}
