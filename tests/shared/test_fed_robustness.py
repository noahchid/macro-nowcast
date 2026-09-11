import pandas as pd
import pytest
from fed.robustness import paired_brier


def rows():
    return pd.DataFrame([dict(meeting_date=f'2025-0{i}-15', forecast_date=f'2025-0{i}-14',
        days_to_meeting=1, actual='hold', model=m, p_cut=p, p_hold=1-2*p, p_hike=p)
        for i in range(1,5) for m,p in [('observed',.1),('prior',.2)]])


def test_paired_delta_and_deterministic_blocks():
    result = paired_brier(rows(), block=2, draws=100)
    assert result['delta_brier'] == pytest.approx(-.18)
    assert result['interval_95'] == pytest.approx([-.18,-.18])
    assert result == paired_brier(rows(), block=2, draws=100)


def test_pairing_requires_identical_outcomes_and_complete_coverage():
    with pytest.raises(ValueError, match='identical'):
        paired_brier(rows().iloc[:-1])
    frame = rows()
    frame.loc[0,'actual']='hike'
    with pytest.raises(ValueError, match='identical'):
        paired_brier(frame)


def test_no_duplicate_or_pooled_lead_pseudoreplication():
    frame=rows()
    with pytest.raises(ValueError, match='Duplicate'):
        paired_brier(pd.concat([frame,frame.iloc[:1]]))
    frame.loc[0,'days_to_meeting']=7
    with pytest.raises(ValueError, match='each lead'):
        paired_brier(frame)
