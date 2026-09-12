import pandas as pd
from labor.backtest.cadence_replay import gate_events,inference_monthly,weekly_snapshot


def vintages(rows):
    frame=pd.DataFrame(rows,columns=['date','realtime_start','value'])
    frame[['date','realtime_start']]=frame[['date','realtime_start']].apply(pd.to_datetime)
    return frame


def test_gate_release_day_excluded_then_weekday_refit_not_only_fifteenth():
    frames={'PAYEMS':vintages([('2023-01-01','2023-02-03',100),('2023-02-01','2023-03-03',102)]),
            'UNRATE':vintages([('2023-01-01','2023-02-03',3.5)])}
    events=gate_events(frames,'2023-03-01','2023-03-07')
    byday={str(e['date'].date()):e for e in events}
    assert byday['2023-03-01']['monthly_refit']
    assert not byday['2023-03-03']['monthly_refit']
    assert byday['2023-03-06']['monthly_refit']
    assert byday['2023-03-02']['claims_refit']
    assert not byday['2023-03-07']['claims_refit']


def test_weekend_fifteenth_gate_and_month_change():
    frames={sid:vintages([('2022-11-01','2022-12-02',100)]) for sid in ['PAYEMS','UNRATE']}
    events=gate_events(frames,'2023-01-13','2023-02-01')
    byday={str(e['date'].date()):e for e in events}
    assert '2023-01-15' in byday
    assert not byday['2023-01-15']['monthly_refit']
    assert byday['2023-02-01']['monthly_refit']


def test_current_month_proxy_preserves_other_periods_and_no_future_release():
    frames={sid:vintages([('2023-02-25','2023-03-02',200),('2023-03-04','2023-03-09',999)]) for sid in ['ICSA','CCSA']}
    cutoff=pd.Timestamp('2023-03-09');weekly=weekly_snapshot(frames,cutoff)
    monthly=pd.DataFrame({'nfp':[100],'icsa_monthly_avg':[190]},index=pd.to_datetime(['2023-02-01']))
    result,audit=inference_monthly(monthly,weekly,cutoff)
    assert result.loc['2023-02-01','icsa_monthly_avg']==190
    assert result.loc['2023-03-01','icsa_monthly_avg']==200
    assert pd.isna(result.loc['2023-03-01','nfp'])
    assert audit['icsa_monthly_avg']['method']=='last_week_proxy'


def test_replay_holds_coefficients_but_refreshes_inference_and_intervals(monkeypatch):
    import numpy as np
    import labor.backtest.cadence_replay as module
    class Model:
        _using_fallback=False
        last_feature_audit={}
        def __init__(self,config):pass
        def forecast_one(self,panel,period):return self.fit_value+float(panel.x.iloc[-1])
        def bootstrap_samples(self,forecast,n_boot,rng):return np.full(n_boot,forecast)
    def fit(model,panel,as_of):
        model.fit_value=float(pd.Timestamp(as_of).day);return True
    monkeypatch.setattr(module,'BridgeModel',Model)
    monkeypatch.setattr(module,'EnsembleNFPModel',Model)
    monkeypatch.setattr(module,'ClaimsModel',Model)
    monkeypatch.setattr(module,'fit_available',fit)
    monkeypatch.setattr(module,'monthly_snapshot',lambda frames,day:pd.DataFrame({'x':[day.day]},index=[day.replace(day=1)]))
    monkeypatch.setattr(module,'weekly_snapshot',lambda frames,day:pd.DataFrame({'icsa':[],'ccsa':[]},index=pd.DatetimeIndex([])))
    monkeypatch.setattr(module,'gate_events',lambda *a:[{'date':pd.Timestamp('2023-03-01'),'monthly_refit':True,'claims_refit':True,'calibration_refresh':True,'reason':'cold'}])
    outcomes=pd.DataFrame([{'target':'unemployment','target_period':'2023-03-01','release_date':'2023-04-07','actual_first':3.5}])
    rows,receipts=module.replay({},outcomes,start='2023',horizons=(28,14),n_boot=5)
    cadence=rows[rows.model=='cadence']
    assert cadence.fit_date.unique().tolist()==['2023-03-01']
    assert cadence.forecast.tolist()==[11,25]
    assert rows[rows.model=='every_cutoff'].forecast.tolist()==[20,48]
    assert (rows.ci90_lower==rows.forecast).all()
    assert (rows.calibration_refresh_date=='2023-03-01').all()
