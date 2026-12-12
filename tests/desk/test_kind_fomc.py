from datetime import date, datetime

from desk.kinds import fomc
from desk.records import ET

MEETING = date(2026, 12, 9)


def _view(label, call, hike=0.6, available=True):
    probs = {'cut': 0.0, 'hold': round(1 - hike, 4), 'hike': hike} if available else None
    return {'available': available, 'label': label, 'probabilities': probs,
            'call': call if available else None}


def _rec(generated_at, meeting='2026-12-09', eligible=True, hike=0.6, postmortem=None):
    return {'schema_version': 2, 'generated_at': generated_at, 'meeting_date': meeting,
            'eligible_for_review': eligible, 'postmortem': postmortem,
            'views': {'observed': _view('Observed data', 'hike', hike),
                      'nowcast': _view('With nowcasts', 'hold', hike),
                      'market': _view('Market pricing', 'hike', 1.0)}}


def _pm(meeting='2026-12-09', status='scored', bps=25):
    return {'meeting_date': meeting, 'status': status, 'actual_bps': bps, 'actual': 'hike'}


def test_ids_and_release_time():
    assert fomc.event_id(MEETING) == 'fomc-2026-12-09'
    assert fomc.title(MEETING) == 'FOMC · December 2026'
    assert fomc.release_at(MEETING) == datetime(2026, 12, 9, 14, tzinfo=ET)


def test_preview_picks_last_pre_2pm_eligible_record():
    history = [
        _rec('2026-12-07T22:49:00-05:00', hike=0.5),
        _rec('2026-12-09T13:59:59-05:00', hike=0.7),
        _rec('2026-12-09T14:00:00-05:00', hike=0.9),   # at 2pm: frozen out
        _rec('2026-12-09T15:30:00-05:00', hike=0.95),
        _rec('2026-12-09T09:00:00-05:00', eligible=False, hike=0.1),
        _rec('2026-12-09T09:00:00-05:00', meeting='2027-01-27', hike=0.2),
    ]
    out = fomc.build_preview(MEETING, history, 3.75)
    assert out['views']['observed']['probabilities']['hike'] == 0.7
    assert out['current_range'] == '3.50–3.75%'
    assert out['generated_at'] == '2026-12-09T13:59:59-05:00'
    assert [v['label'] for v in out['views'].values()] == ['Observed data', 'With nowcasts', 'Market pricing']
    assert out['views']['nowcast']['call'] == 'hold'


def test_preview_naive_is_eastern_and_utc_converted():
    # 18:30 UTC = 13:30 ET (inside); 19:30 UTC = 14:30 ET (frozen)
    history = [_rec('2026-12-09T18:30:00+00:00', hike=0.3), _rec('2026-12-09T19:30:00+00:00', hike=0.8),
               _rec('2026-12-09T13:45:00', hike=0.4)]
    out = fomc.build_preview(MEETING, history, None)
    assert out['views']['observed']['probabilities']['hike'] == 0.4
    assert out['generated_at'] == '2026-12-09T13:45:00'
    assert out['current_range'] is None


def test_preview_none_without_eligible_pre_2pm_record():
    history = [_rec('2026-12-09T14:05:00-05:00'), _rec('2026-12-08T10:00:00-05:00', eligible=False)]
    assert fomc.build_preview(MEETING, history, 3.75) is None
    assert fomc.build_preview(MEETING, [], 3.75) is None


def test_preview_unavailable_view_has_no_probabilities():
    rec = _rec('2026-12-08T10:00:00-05:00')
    rec['views']['market'] = _view('Market pricing', None, available=False)
    out = fomc.build_preview(MEETING, [rec], 3.75)
    assert out['views']['market'] == {'label': 'Market pricing', 'call': None, 'probabilities': None}


def test_review_nasdaq_decision_only_pending_scores():
    out = fomc.build_review(MEETING, [_rec('2026-12-08T10:00:00-05:00')], '3.75%')
    assert out['decision'] == '3.75%'
    assert out['postmortem'] is None
    assert out['pending'] == ['scores']


def test_review_nothing_pending_decision():
    out = fomc.build_review(MEETING, [_rec('2026-12-08T10:00:00-05:00')], None)
    assert out['decision'] is None and out['pending'] == ['decision']


def test_review_scored_postmortem_clears_pending():
    # real data carries the previous meeting's postmortem on newer records: only a matching one counts
    history = [
        _rec('2026-12-10T08:00:00-05:00', postmortem=_pm('2026-10-28', bps=0)),
        _rec('2026-12-10T09:00:00-05:00', postmortem=_pm('2026-12-09', bps=25)),
        _rec('2026-12-10T10:00:00-05:00', postmortem=_pm('2026-10-28', bps=0)),
    ]
    out = fomc.build_review(MEETING, history, None)
    assert out['postmortem']['meeting_date'] == '2026-12-09'
    assert out['decision'] == '+25 bp'
    assert out['pending'] == []


def test_review_prefers_nasdaq_string_and_unscored_postmortem_pending():
    history = [_rec('2026-12-10T09:00:00-05:00', postmortem=_pm(status='pending', bps=None))]
    out = fomc.build_review(MEETING, history, '3.75%')
    assert out['decision'] == '3.75%'
    assert out['pending'] == ['scores']


def _rates(points):
    import pandas as pd
    return pd.Series([v for _, v in points], index=pd.to_datetime([d for d, _ in points]))


def test_rate_decision_hike_hold_cut():
    for after, expected in ((4.00, '+25 bp'), (3.75, '+0 bp'), (3.50, '-25 bp')):
        rates = _rates([('2026-12-07', 3.75), ('2026-12-08', 3.75), ('2026-12-10', after), ('2026-12-11', after)])
        assert fomc.rate_decision(rates, MEETING) == expected


def test_rate_decision_ignores_the_meeting_day_row():
    rates = _rates([('2026-12-08', 3.75), ('2026-12-09', 3.50), ('2026-12-10', 3.75)])
    assert fomc.rate_decision(rates, MEETING) == '+0 bp'


def test_rate_decision_missing_side_or_nan_is_none():
    import math
    assert fomc.rate_decision(_rates([('2026-12-08', 3.75)]), MEETING) is None
    assert fomc.rate_decision(_rates([('2026-12-10', 3.75)]), MEETING) is None
    assert fomc.rate_decision(_rates([('2026-12-08', math.nan), ('2026-12-10', 3.75)]), MEETING) is None
    assert fomc.rate_decision(_rates([('2026-12-08', 3.75), ('2026-12-10', math.nan)]), MEETING) is None
    assert fomc.rate_decision(None, MEETING) is None


def test_review_decision_priority_nasdaq_then_postmortem_then_rate():
    pm = [_rec('2026-12-10T09:00:00-05:00', postmortem=_pm(bps=25))]
    assert fomc.build_review(MEETING, pm, '3.75%', rate_decision='-25 bp')['decision'] == '3.75%'
    assert fomc.build_review(MEETING, pm, None, rate_decision='-25 bp')['decision'] == '+25 bp'
    out = fomc.build_review(MEETING, [], None, rate_decision='-25 bp')
    assert out['decision'] == '-25 bp' and out['pending'] == ['scores']
    assert fomc.build_review(MEETING, [], None)['pending'] == ['decision']
