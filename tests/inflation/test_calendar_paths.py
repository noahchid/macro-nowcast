import numpy as np
import pandas as pd
import pytest

from inflation.data.calendar import monthly_frame, release_at, next_release_month
from inflation.data.transforms import compute_yoy_mom
from inflation.models.item_model import ItemConfig, ItemModel
from inflation.models.aggregator import Aggregator
from inflation.forecast.forecaster import Forecaster
from inflation.nowcast.daily_engine import DailyNowcastEngine


def model(key='a', predictors=None):
    cfg = ItemConfig(key,key,'TEST',1.,'core_goods',key+'_yoy','multivariate',
                     predictors=predictors or [{'name':'_ar1','lag':1}])
    result = ItemModel(cfg)
    result.model = object()
    result.predict_value = lambda features: features[key+'_ar1'] + 1
    return result


def engine(models, daily=False):
    configs = {k:m.config for k,m in models.items()}
    mapping = {'predictor_item_map':{'oil_yoy':{'daily_series':'oil','items':list(models)}}} if daily else {}
    return DailyNowcastEngine(models,Aggregator(configs,{'core_goods':list(models)}),{},mapping)


def test_training_lag_is_a_calendar_month_and_duplicate_months_fail():
    m = model()
    macro = pd.DataFrame({'a_yoy':[1.,3.,4.]},index=pd.to_datetime(['2026-01-01','2026-03-01','2026-04-01']))
    result = m.prepare_features(macro)
    assert list(result.index) == [pd.Timestamp('2026-04-01')]
    assert result.iloc[0].a_ar1 == 3.
    with pytest.raises(ValueError,match='same calendar'):
        monthly_frame(pd.DataFrame({'x':[1,2]},index=pd.to_datetime(['2026-01-01','2026-01-31'])))


def test_yoy_and_mom_preserve_calendar_gaps_without_filling():
    index = pd.date_range('2025-01-01','2026-03-01',freq='MS')
    data = pd.DataFrame({'x':np.arange(len(index))+100.},index=index).drop(pd.Timestamp('2025-02-01'))
    result = compute_yoy_mom(data)
    assert np.isnan(result.loc['2025-03-01','x_mom'])
    assert np.isnan(result.loc['2026-02-01','x_yoy'])
    assert result.loc['2026-01-01','x_yoy'] == pytest.approx(12.)


def test_ar3_exact_month_and_exogenous_carry_never_uses_a_later_month():
    m = model(predictors=[{'name':'_ar3','lag':3},{'name':'wage','lag':3}])
    macro = pd.DataFrame({'a_yoy':[4.,6.,99.],'wage':[5.,np.nan,999.]},
                         index=pd.to_datetime(['2026-05-01','2026-06-01','2026-07-01']))
    f = m.forecast_features(macro,pd.Timestamp('2026-09-01'))
    assert f['a_ar3'] == 6.
    assert f['wage_lag3'] == 5.
    assert m.last_feature_provenance['wage_lag3'] == dict(required_month='2026-06',source_month='2026-05',status='carried',carry_months=1)
    f = m.forecast_features(macro.drop(pd.Timestamp('2026-06-01')),pd.Timestamp('2026-09-01'))
    assert np.isnan(f['a_ar3'])


def test_ragged_monthly_items_bridge_their_own_tail():
    models = {'a':model('a'),'b':model('b')}
    macro = pd.DataFrame({'a_yoy':[1.,np.nan],'b_yoy':[9.,10.]},index=pd.to_datetime(['2026-07-01','2026-08-01']))
    result = Forecaster(models,engine(models).aggregator).forecast(macro,horizon=2)
    assert list(result.index) == list(pd.to_datetime(['2026-09-01','2026-10-01']))
    assert result.a_fc.tolist() == [3.,4.]
    assert result.b_fc.tolist() == [11.,12.]


@pytest.mark.parametrize('asof,expected,last,horizon,next_month',[
    ('2026-09-11 08:29:59',3.,'2026-07-01',2,'2026-08-01'),
    ('2026-09-11 08:30:00',51.,'2026-08-01',1,'2026-09-01'),
    ('2026-09-12 07:00:00',51.,'2026-08-01',1,'2026-09-01'),
])
def test_daily_release_boundary_masks_future_cache_and_bridges(asof,expected,last,horizon,next_month):
    m = model(predictors=[{'name':'_ar1','lag':1},{'name':'oil_yoy','lag':0}])
    macro = pd.DataFrame({'a_yoy':[1.,50.],'cpi_yoy':[1.,50.]},index=pd.to_datetime(['2026-07-01','2026-08-01']))
    daily = pd.DataFrame({'oil':[10.,11.,12.,999.]},index=pd.to_datetime(['2025-08-01','2025-09-01','2026-08-01','2026-09-12']))
    result = engine({'a':m},True).compute_nowcast(macro,daily,pd.DataFrame(),pd.Timestamp(asof),compute_intervals=False)
    assert result.headline == expected
    assert result.horizon == horizon
    assert result.last_observed_cpi_month == pd.Timestamp(last)
    assert result.next_unpublished_month == pd.Timestamp(next_month)
    detail = result.feature_provenance['a']['2026-09']['a_ar1']
    assert detail['required_month'] == '2026-08'
    assert detail['status'] == ('recursive' if horizon == 2 else 'observed')


def test_next_release_target_and_stale_ingestion_are_distinct():
    m = model()
    macro = pd.DataFrame({'a_yoy':[1.],'cpi_yoy':[1.]},index=pd.to_datetime(['2026-07-01']))
    e = engine({'a':m})
    before = e.compute_nowcast(macro,pd.DataFrame(),pd.DataFrame(),pd.Timestamp('2026-09-11 08:00'),compute_intervals=False,target_mode='next_release')
    after = e.compute_nowcast(macro,pd.DataFrame(),pd.DataFrame(),pd.Timestamp('2026-09-11 09:00'),compute_intervals=False,target_mode='next_release')
    assert before.target_month == pd.Timestamp('2026-08-01') and before.headline == 2.
    assert after.target_month == pd.Timestamp('2026-09-01') and after.headline == 3.
    assert after.horizon == 2  # schedule passing is not evidence of an ingested actual


def test_wrong_month_saved_forecast_is_not_used():
    e = engine({'a':model()})
    forecast = pd.DataFrame({'a_fc':[99.]},index=pd.to_datetime(['2026-01-01']))
    assert np.isnan(e._carry_forward('a',forecast,pd.Timestamp('2026-09-01')))


def test_no_unknown_release_date_is_invented_and_timezone_boundary_matches():
    assert release_at('2026-12-01') is None
    assert next_release_month('2026-09-11T12:29:59Z') == pd.Timestamp('2026-08-01')
    assert next_release_month('2026-09-11T12:30:00Z') == pd.Timestamp('2026-09-01')


def test_fallback_ar1_uses_dated_recursion_even_if_original_model_had_no_ar():
    m = model(predictors=[{'name':'wage','lag':6}]);m._using_fallback = True
    macro = pd.DataFrame({'a_yoy':[1.]},index=pd.to_datetime(['2026-07-01']))
    assert m.forecast_one(macro,pd.Timestamp('2026-09-01'),history={pd.Timestamp('2026-08-01'):8.}) == 9.
    assert m.last_feature_provenance['a_ar1']['status'] == 'recursive'


def test_uncovered_historical_calendar_does_not_point_years_ahead():
    assert next_release_month('2019-01-01') is None


def test_history_keeps_daily_keys_and_serializes_calendar_provenance(tmp_path):
    import json
    from inflation.nowcast.news_decomposition import save_nowcast, load_yesterday_nowcast, compute_news
    m = model()
    macro = pd.DataFrame({'a_yoy':[1.],'cpi_yoy':[1.]},index=pd.to_datetime(['2026-08-01']))
    e = engine({'a':m})
    result = e.compute_nowcast(macro,pd.DataFrame(),pd.DataFrame(),pd.Timestamp('2026-09-17 12:00'),compute_intervals=False)
    current, history = tmp_path/'current.csv',tmp_path/'history.csv'
    save_nowcast(result,current,history)
    again = e.compute_nowcast(macro,pd.DataFrame(),pd.DataFrame(),pd.Timestamp('2026-09-17 15:00'),compute_intervals=False)
    save_nowcast(again,current,history)
    stored = pd.read_csv(history)
    assert len(stored) == 1
    assert json.loads(stored.iloc[0].feature_provenance)['a']['2026-09']['a_ar1']['required_month'] == '2026-08'
    previous = load_yesterday_nowcast(current)
    result.target_month = pd.Timestamp('2026-10-01')
    news = compute_news(result,previous,{'a':m.config},pd.DataFrame())
    assert news.is_first_run and news.headline_delta == 0.


def test_report_labels_current_target_and_next_unpublished_separately():
    from inflation.nowcast.report import format_daily_report, format_html_report
    from inflation.nowcast.news_decomposition import compute_news
    m = model()
    macro = pd.DataFrame({'a_yoy':[1.],'cpi_yoy':[1.]},index=pd.to_datetime(['2026-07-01']))
    r = engine({'a':m}).compute_nowcast(macro,pd.DataFrame(),pd.DataFrame(),pd.Timestamp('2026-09-10'),compute_intervals=False)
    for column in ['breakeven_5y','breakeven_10y','exp_cleveland_1y']:
        macro[column] = np.nan
    news = compute_news(r,None,{'a':m.config},pd.DataFrame())
    for render in [format_daily_report,format_html_report]:
        text = render(r,news,macro)
        assert 'September 2026 CPI' in text
        assert 'Next unpublished CPI: August 2026' in text


def test_near_term_reports_drop_the_horizon_mismatched_cleveland_comparison():
    from inflation.nowcast.report import format_daily_report, format_html_report
    from inflation.nowcast.news_decomposition import compute_news
    m = model()
    macro = pd.DataFrame({'a_yoy':[1.],'cpi_yoy':[1.]},index=pd.to_datetime(['2026-07-01']))
    macro['breakeven_5y'] = 2.4
    macro['breakeven_10y'] = 2.3
    macro['exp_cleveland_1y'] = 3.1
    r = engine({'a':m}).compute_nowcast(macro,pd.DataFrame(),pd.DataFrame(),pd.Timestamp('2026-09-10'),compute_intervals=False)
    news = compute_news(r,None,{'a':m.config},pd.DataFrame())
    text = format_daily_report(r,news,macro)
    html = format_html_report(r,news,macro)
    for rendered in (text, html):
        assert 'Cleveland' not in rendered
    assert '5Y TIPS' in text
    assert 'TIPS Breakeven' in html


def test_recap_uses_only_forecasts_known_before_publication(tmp_path, monkeypatch):
    from inflation.nowcast import forecast_tracker as tracker
    path = tmp_path/'history.csv'
    pd.DataFrame({'target_month':['2026-08-01']*4,'headline':[1.,2.,3.,99.],
                  'core':[1.,2.,3.,99.], 'calendar_policy':['calendar_paths_v1']*4,
                  'asof':['2026-09-08T07:00:00-04:00','2026-09-09T07:00:00-04:00',
                          '2026-09-11T08:29:59-04:00','2026-09-11T08:30:00-04:00']},
                 index=pd.to_datetime(['2026-09-08','2026-09-09','2026-09-11','2026-09-11'])).to_csv(path)
    monkeypatch.setattr(tracker,'_save_recap',lambda recap:None)
    result = tracker.generate_recap('2026-08',path,actual_headline=2.,actual_core=2.)
    assert result.n_days_tracked == 3
    assert result.final_forecast_headline == 3.
    assert result.calendar_policy == 'calendar_paths_v1'


def test_default_asof_uses_current_instant_not_start_of_day():
    start = pd.Timestamp.now(tz='America/New_York')
    result = engine({'a':model()}).compute_nowcast(pd.DataFrame(),pd.DataFrame(),pd.DataFrame(),compute_intervals=False)
    end = pd.Timestamp.now(tz='America/New_York')
    assert start <= result.asof <= end
