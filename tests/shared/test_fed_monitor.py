"""Decision cutoffs, three-view rendering, vintage safety and model isolation."""
from datetime import date, datetime
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fed.monitor import ET, MEETINGS, build_monitor, decision_days, next_meeting, postmortem, score_from_probs
from fed.model import FEATURES, features, fit, nowcast_features, predict
from fed.data import asof_series, parse_calendar
from fed.market import benchmark, parse_settlements
from fed.render import html_card, text_section


def now(d, hour=10):
    return datetime.fromisoformat(d).replace(hour=hour, tzinfo=ET)


def fake_views(data_dir, day, meeting, results):
    probs = results.get('probs', {'cut': .2, 'hold': .7, 'hike': .1})
    views = {key: {'available': True, 'label': label, 'probabilities': dict(probs), 'inputs': {}}
             for key, label in [('observed', 'Observed data'), ('nowcast', 'With nowcasts'), ('market', 'Market pricing')]}
    rates = pd.Series([3.75, results.get('actual_rate', 3.5)], index=pd.to_datetime(['2026-09-15', '2026-09-17']))
    return views, rates.loc[:day.isoformat()], []


@pytest.fixture
def monitor_views(monkeypatch):
    monkeypatch.setattr('fed.live.views', fake_views)


def test_calendar_boundaries():
    assert next_meeting(date(2026,9,16)) == date(2026,9,16)
    assert next_meeting(date(2026,9,17)) == date(2026,10,28)
    assert next_meeting(date(2026,12,10)) == date(2027,1,27)
    assert next_meeting(date(2028,1,27)) is None


@pytest.mark.parametrize('p,score', [({'cut':1.,'hold':0.,'hike':0.},0),
    ({'cut':0.,'hold':1.,'hike':0.},50), ({'cut':0.,'hold':0.,'hike':1.},100),
    ({'cut':.5,'hold':0.,'hike':.5},50)])
def test_score_endpoints(p, score):
    assert score_from_probs(p) == score


def test_invalid_probability():
    with pytest.raises(ValueError):
        score_from_probs({'cut':float('nan'),'hold':1.,'hike':0.})


def test_reruns_freeze_and_rollover(tmp_path, monitor_views):
    reports = tmp_path/'reports'
    first=build_monitor({},tmp_path,reports,now=now('2026-09-15'))
    repeat=build_monitor({},tmp_path,reports,now=now('2026-09-15',11))
    assert first['commentary']==repeat['commentary']
    morning=build_monitor({},tmp_path,reports,now=now('2026-09-16'))
    frozen=build_monitor({'probs':{'cut':1.,'hold':0.,'hike':0.}},tmp_path,reports,now=now('2026-09-16',15))
    assert frozen['views']==morning['views']
    history=json.loads((tmp_path/'fed_decision_history.json').read_text())
    assert len(history)==2
    after=build_monitor({},tmp_path,reports,now=now('2026-09-17'))
    assert after['meeting_date']=='2026-10-28'
    assert after['postmortem']['actual']=='cut'
    assert len(after['postmortem']['views'])==3
    assert all(v['probability_of_actual']==.2 for v in after['postmortem']['views'].values())
    assert 'Rolled forward' in after['commentary'][0]
    ev=json.loads((tmp_path/'fed_live_validation.json').read_text())
    assert ev['paired_meetings']==1
    assert len({r['forecast_as_of'] for r in ev['forecasts']})==1


def test_first_after_decision_unavailable(tmp_path, monitor_views):
    res=build_monitor({},tmp_path,tmp_path/'reports',now=now('2026-09-16',15))
    assert not res['available']
    assert not (tmp_path/'fed_decision_history.json').exists()


def test_historical_reruns_never_enter_live_history(tmp_path, monitor_views):
    res=build_monitor({},tmp_path,tmp_path/'reports',run_date='2026-09-15',now=now('2026-09-17'))
    assert not res['eligible_for_review']
    assert not (tmp_path/'fed_decision_history.json').exists()


@pytest.mark.parametrize('value,action', [(3.5,'cut'),(3.75,'hold'),(4.,'hike')])
def test_actual_moves(value,action):
    rates=pd.Series([3.75,value],index=pd.to_datetime(['2026-09-15','2026-09-17']))
    review=postmortem(date(2026,9,17),[],rates)
    assert review['actual']==action
    assert review['status']=='unscored'


def test_missing_actual_not_hold():
    rates=pd.Series([3.75],index=pd.to_datetime(['2026-09-15']))
    assert postmortem(date(2026,9,17),[],rates)['status']=='pending'


def test_email_three_meters_cid_and_escape(tmp_path,monitor_views):
    res=build_monitor({},tmp_path,tmp_path/'reports',now=now('2026-09-15'))
    res['commentary']=['<script>bad</script>']
    html=html_card(res,email=True)
    assert 'src="cid:2026-09-15_fed_gauge.png"' in html
    assert '<script>' not in html
    for label in ('Observed data','With nowcasts','Market pricing'):
        assert label in html and label in text_section(res)
    assert (tmp_path/'reports'/res['gauge_file']).stat().st_size>1000


def test_vintages_exclude_future_revisions_and_same_day_releases():
    frame=pd.DataFrame({'date':pd.to_datetime(['2020-01-01']*3),
                        'realtime_start':pd.to_datetime(['2020-02-01','2020-03-01','2020-04-01']),
                        'value':[100.,110.,120.]})
    assert asof_series(frame,'2020-03-01').iloc[-1]==100
    assert asof_series(frame,'2020-03-02').iloc[-1]==110


def test_calendar_excludes_unscheduled_cancelled_and_parses_cross_month():
    html='<h5>Jan/Feb 31-1 Meeting - 2017</h5><h5>March 15 (unscheduled) Meeting - 2017</h5><h5>March 17-18 (cancelled) Meeting - 2017</h5>'
    assert parse_calendar(html,2017)==['2017-02-01']


def training_rows(n=80):
    rng=np.random.default_rng(42)
    x=rng.normal(size=(n,len(FEATURES)))
    rows=pd.DataFrame(x,columns=FEATURES)
    rows['actual']=np.where(x[:,0]>.4,'hike',np.where(x[:,0]<-.4,'cut','hold'))
    rows['meeting_date']=pd.date_range('2005-01-01',periods=n,freq='MS').strftime('%Y-%m-%d')
    return rows


def test_serialized_model_normalizes_and_responds_to_features():
    rows=training_rows()
    model=json.loads(json.dumps(fit(rows)))
    low={k:0. for k in FEATURES};high=dict(low)
    low['core_pce_yoy']=-2.; high['core_pce_yoy']=2.
    assert predict(model,high)['hike']>predict(model,low)['hike']
    assert sum(predict(model,low).values())==pytest.approx(1)
    assert all(v>0 for v in predict(model,low).values())


def test_nowcast_substitution_never_mutates_observed_features():
    base={k:0. for k in FEATURES}
    ss={'unemployment':pd.Series([4.,4.1,4.2,4.3],index=pd.date_range('2026-05-01',periods=4,freq='MS')),
        'payrolls':pd.Series([1000.,1100.,1200.],index=pd.date_range('2026-06-01',periods=3,freq='MS'))}
    changed,used=nowcast_features(base,ss,{'inflation':{'headline':{'core':4.}},'labor':{'headline':{'unemployment_forecast':5.,'nfp_forecast':-100.}},'gdp':{'headline':{'nowcast':-2.}}})
    assert all(v==0 for v in base.values())
    assert changed['core_cpi_yoy']==4
    assert changed['gdp_saar']==-2
    assert changed['payrolls_3m']==pytest.approx(100/3)
    assert len(used)==4


def quote(path,day='09/04/2026',price=96.36):
    folder=path/'fed_market_quotes';folder.mkdir(exist_ok=True)
    (folder/'quote.json').write_text(json.dumps({'tradeDate':day,'settlements':[{'month':'SEP 26','settle':str(price)}]}))


def market_series():
    return {k:pd.Series([v],index=pd.to_datetime(['2026-09-04'])) for k,v in [('rate',3.75),('effr',3.64)]}


def test_market_flat_future_means_hold(tmp_path):
    quote(tmp_path)
    view=benchmark(tmp_path,date(2026,9,7),date(2026,9,16),market_series())
    assert view['available']
    assert view['probabilities']['hold']==pytest.approx(1)
    assert view['market_as_of']=='2026-09-04'


def test_stale_or_future_market_not_displayed(tmp_path):
    quote(tmp_path,'08/01/2026')
    assert not benchmark(tmp_path,date(2026,9,7),date(2026,9,16),market_series())['available']
    quote(tmp_path,'09/07/2026')
    assert not benchmark(tmp_path,date(2026,9,7),date(2026,9,16),market_series())['available']


def test_all_three_views_without_fitted_model_or_data(tmp_path):
    from fed.live import views
    result,_,_=views(tmp_path,date(2026,9,7),date(2026,9,16),{})
    assert set(result)=={'observed','nowcast','market'}
    assert not any(v['available'] for v in result.values())


def test_walkforward_excludes_labels_unavailable_at_cutoff():
    from fed.backtest import walk_forward
    rows=training_rows(65)
    rows['forecast_date']=(pd.to_datetime(rows.meeting_date)-pd.Timedelta(days=7)).dt.strftime('%Y-%m-%d')
    rows['label_known_date']=(pd.to_datetime(rows.meeting_date)+pd.Timedelta(days=1)).dt.strftime('%Y-%m-%d')
    rows['actual_bps']=0
    rows['days_to_meeting']=7
    result=walk_forward(rows,min_meetings=60)
    assert len(result)>0
    assert all(result.trained_through<result.forecast_date)


def test_market_quote_cannot_cross_decision_day(tmp_path):
    quote(tmp_path,'09/16/2026')
    view=benchmark(tmp_path,date(2026,9,17),date(2026,10,28),market_series())
    assert not view['available']
    assert 'decision occurred' in view['reason']


def test_old_nowcast_target_is_excluded():
    base={k:0. for k in FEATURES}
    s=pd.Series([100.,101.,102.,103.],index=pd.date_range('2026-05-01',periods=4,freq='MS'))
    ss={'cpi':s,'gdp':s,'unemployment':s,'payrolls':s}
    x,used=nowcast_features(base,ss,{'inflation':{'headline':{'core':7.,'target_month':'2026-06'}}})
    assert used==[] and x==base


def test_labor_nowcast_uses_target_month_for_three_month_anchor():
    base={k:0. for k in FEATURES}
    ss={'unemployment':pd.Series([4.,4.1,4.2,4.3],index=pd.date_range('2026-05-01',periods=4,freq='MS')),
        'payrolls':pd.Series(dtype=float)}
    x,used=nowcast_features(base,ss,{'labor':{'date':'2026-09-07','headline':{'unemployment_forecast':4.6,'nfp_forecast':20.}}})
    assert x['unemployment_change']==pytest.approx(.5)  # September minus June
    assert used==['unemployment_change']


def test_three_way_evaluation_requires_common_record(tmp_path,monitor_views):
    from fed.evaluate import evaluate
    record=build_monitor({},tmp_path,tmp_path/'reports',now=now('2026-09-15'))
    record['views']['market']['available']=False
    _,rates,_=fake_views(tmp_path,date(2026,9,17),date(2026,10,28),{})
    assert evaluate([record],rates,date(2026,9,17))['paired_meetings']==0


def test_runner_includes_monitor_and_email_image(tmp_path,monitor_views,monkeypatch):
    import sys
    from types import ModuleType
    from runner import daily
    import fed.monitor as monitor
    monkeypatch.setattr(daily,'REPORTS_DIR',tmp_path)
    monkeypatch.setattr(daily,'SIGNALS_DIR',tmp_path/'signals')
    # Daily monitoring has independent archive/blob defaults: isolate these too.
    import runner.operational_monitor as operations
    real_monitor = operations.monitor_run
    monkeypatch.setattr(operations, 'monitor_run', lambda results, errors, as_of:
        real_monitor(results, errors, as_of, data_dir=tmp_path/'operational-data',
                     report_dir=tmp_path/'operational-reports', archive_root=tmp_path/'operational-archive',
                     blob_root=tmp_path/'operational-blobs', source_checks=[]))
    sample={'text':'system text','headline':{},'signals':[]}
    for name in ('inflation','labor','gdp'):
        module=ModuleType(f'{name}.interface')
        module.daily_nowcast=lambda **kwargs:dict(sample,today_nowcast={'headline':2.,'date':'2026-09-15'})
        monkeypatch.setitem(sys.modules,f'{name}.interface',module)
    module=ModuleType('gdp.nowcast.news_decomposition')
    module.load_yesterday_nowcast=lambda *args,**kwargs:None
    module.save_nowcast=lambda *args,**kwargs:None
    monkeypatch.setitem(sys.modules,module.__name__,module)
    record=build_monitor({},tmp_path/'data',tmp_path,now=now('2026-09-15'))
    monkeypatch.setattr(monitor,'build_monitor',lambda *args,**kwargs:record)
    monkeypatch.setattr(daily,'_build_desk',lambda *args:None)  # never render into the repo's results/
    out=daily.main(fetch=False,run_date='2026-09-15')
    assert out['errors']=={}
    assert list((tmp_path/'operational-archive/operations/2026-09-15').glob('*.json'))
    assert 'Market pricing' in out['text_path'].read_text()
    assert 'src="2026-09-15_fed_gauge.png"' in out['html_path'].read_text()
    assert 'src="cid:2026-09-15_fed_gauge.png"' in (tmp_path/'2026-09-15_macro_nowcast_email.html').read_text()


def test_robust_transform_resists_single_extreme_training_observation():
    rows = training_rows()
    rows.loc[0, 'payrolls_3m'] = -1e9
    artifact = fit(rows)
    i = FEATURES.index('payrolls_3m')
    assert artifact['preprocessing'] == 'robust'
    assert artifact['clip'] == 5.
    assert artifact['scale'][i] < 5.
    values = {k: 0. for k in FEATURES}
    capped = dict(values, payrolls_3m=artifact['mean'][i]-5*artifact['scale'][i])
    extreme = dict(values, payrolls_3m=-1e12)
    assert predict(artifact, extreme) == pytest.approx(predict(artifact, capped))


def test_cold_cache_seed_and_newer_fit_preservation(tmp_path):
    from fed.backtest import seed_model
    seed = fit(training_rows())
    path = tmp_path/'release.json'
    path.write_text(json.dumps(seed))
    data = tmp_path/'data'
    seed_model(data, path)
    assert json.loads((data/'fed_model.json').read_text()) == seed
    newer = dict(seed, trained_through='2026-09-16')
    (data/'fed_model.json').write_text(json.dumps(newer))
    seed_model(data, path)
    assert json.loads((data/'fed_model.json').read_text()) == newer
    (data/'fed_model.json').write_text(json.dumps(dict(newer, version='old-version')))
    seed_model(data, path)
    assert json.loads((data/'fed_model.json').read_text()) == seed


def test_missing_rate_input_leaves_postmortem_pending(tmp_path):
    from fed.live import load_series
    series, _, warnings = load_series(tmp_path, date(2026,9,20))
    assert any('rate' in w for w in warnings)
    assert postmortem(date(2026,9,20),[],series['rate'])['status']=='pending'


def test_display_leads_with_probability_not_balance_score():
    from fed.monitor import commentary
    view = {'available': True, 'label': 'Market pricing', 'probabilities': {'cut': 0., 'hold': .3, 'hike': .7},
            'score': 85.0, 'call': 'hike', 'market_as_of': '2026-09-28'}
    record = {'meeting_date': '2026-10-28', 'as_of': '2026-09-29', 'views': {'market': view}, 'commentary': [], 'method': 'm'}
    text = text_section(record)
    assert 'Market pricing: Hold 30% · Hike 70%' in text and '/100' not in text and '85' not in text
    card = html_card(record)
    assert 'Hold 30% · Hike 70%' in card and '/100' not in card
    old = dict(view, probabilities={'cut': 0., 'hold': .32, 'hike': .68}, score=84.0)
    now = {'meeting_date': '2026-10-28', 'views': {'market': view}}
    before = {'schema_version': 2, 'meeting_date': '2026-10-28', 'as_of': '2026-09-25', 'views': {'market': old}}
    assert commentary(now, before)[0] == 'Market pricing: Hold 32% → 30%, Hike 68% → 70% since 2026-09-25.'


def test_all_dials_headline_the_same_outcomes_and_flag_disagreement():
    from fed.render import focus_outcomes, headline, disagreement
    def view(cut, hold, hike):
        p = {'cut': cut, 'hold': hold, 'hike': hike}
        return {'available': True, 'probabilities': p, 'call': max(p, key=p.get), 'score': 0}
    views = {'observed': view(.004, .292, .704), 'nowcast': view(.004, .299, .698), 'market': view(0., .82, .18)}
    record = {'meeting_date': '2026-10-28', 'as_of': '2026-10-08', 'views': views, 'commentary': [], 'method': 'm'}
    focus = focus_outcomes(record)
    assert focus == ('hold', 'hike')
    assert [headline(v, focus) for v in views.values()] == ['Hold 29% · Hike 70%', 'Hold 30% · Hike 70%',
                                                         'Hold 82% · Hike 18%']
    assert disagreement(record) == 'Models favor HIKE (70%); market favors HOLD (82%).'
    text = text_section(record)
    assert 'Models favor HIKE (70%); market favors HOLD (82%).' in text
    assert 'Models favor' in html_card(record)
    agree = dict(record, views={k: view(0., .3, .7) for k in views})
    assert disagreement(agree) is None


def test_gdp_input_follows_the_quarterly_release_cycle(tmp_path):
    # Training uses the latest published GDP at any age; live must not drop it after
    # 180 days (Q2 dated 1 Apr is still the latest until Q3's late-October release).
    from fed.live import load_series
    rows = [{'date': f'2026-{m:02d}-01', 'realtime_start': '2026-09-30', 'value': v}
            for m, v in [(1, 100.), (4, 101.)]]
    folder = tmp_path/'fed_vintages'; folder.mkdir()
    from shared.vintage import write_cache
    write_cache(pd.DataFrame(rows), folder/'GDPC1.parquet', 'GDPC1', {'pagination_complete': True})
    series, _, warnings = load_series(tmp_path, date(2026, 10, 19))
    assert len(series['gdp']) and not any('gdp' in w for w in warnings)
    series, _, warnings = load_series(tmp_path, date(2027, 3, 1))   # 334 days: genuinely stale
    assert series['gdp'].empty and any('Fed observed input gdp' in w for w in warnings)


def fomc_store(*days):
    return {'schema_version': 1, 'sources': {'fomc': {'events': [
        {'release_id': 'fomc', 'reference': d[:7], 'at': f'{d}T14:00:00-05:00', 'source': 'fomc'} for d in days]}}}


def test_decision_days_prefer_official_future():
    store = fomc_store('2027-10-27', '2027-11-17')
    days = decision_days(store, today=date(2026, 11, 14))
    assert date(2027, 11, 17) in days and date(2027, 12, 8) not in days
    assert date(2026, 12, 9) not in days  # store future wins entirely
    assert date(2026, 10, 28) in days  # seed past retained
    assert list(days) == sorted(days)


def test_decision_days_seed_past_only_for_years_without_official_events():
    days = decision_days(fomc_store('2026-05-06', '2027-11-17'), today=date(2026, 11, 14))
    assert date(2026, 5, 6) in days and date(2026, 9, 16) not in days   # 2026 is officially covered
    days = decision_days(fomc_store('2027-11-17'), today=date(2026, 11, 14))
    assert date(2026, 9, 16) in days                                       # no official 2026 events


def test_decision_days_drop_seed_dates_the_official_page_removed():
    from shared.release_calendar.parsers import parse_fomc
    html = (Path(__file__).parent/'fixtures'/'calendar'/'fomc.html').read_text()
    store = {'schema_version': 1, 'sources': {'fomc': {'events': list(parse_fomc(html))}}}
    days = decision_days(store, today=date(2027, 12, 10))
    assert date(2027, 10, 27) not in days and date(2027, 12, 8) not in days
    assert date(2027, 11, 17) in days and date(2026, 12, 9) in days


def test_decision_days_fall_back_to_seed_when_store_empty():
    assert decision_days({'schema_version': 1, 'sources': {}}, today=date(2026, 11, 14)) == MEETINGS
    assert decision_days(fomc_store('2026-05-06'), today=date(2026, 11, 14))[-1] == MEETINGS[-1]


def test_decision_days_never_raises_on_bad_store():
    assert decision_days({'sources': 'junk'}, today=date(2026, 11, 14)) == MEETINGS
    assert decision_days({'sources': {'fomc': {'events': [{'at': 5}]}}}, today=date(2026, 11, 14)) == MEETINGS


def test_next_meeting_uses_decision_days(monkeypatch):
    monkeypatch.setattr('fed.monitor.decision_days', lambda *a, **k: (date(2030, 1, 2), date(2030, 3, 4)))
    assert next_meeting(date(2030, 1, 3)) == date(2030, 3, 4)
