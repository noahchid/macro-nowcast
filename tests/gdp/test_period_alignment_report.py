"""Paired-screen reports must retain comparable windows and verified artifacts."""
import hashlib
import json

import pandas as pd
import pytest

from gdp.backtest.period_alignment_report import summarize, run


def test_development_and_covid_scores_keep_the_same_paired_rows():
    frame=pd.DataFrame({'quarter':['2020-Q2','2023-Q1','2025-Q1'],
        'actual_advance':[1.,2.,3.]})
    for column in ('frozen_bridge','old_bridge','aligned_bridge','frozen_headline_fixed_weights','old_headline','aligned_headline_fixed_weights'):
        frame[column]=[5.,3.,2.]
    result=summarize(frame,['2020-Q2'])
    assert set(result.query('window == "ex_covid_development"').n)=={2}
    assert set(result.query('window == "covid"').n)=={1}
    assert set(result.query('window == "since_2025"').n)=={1}
    assert set(result.query('window == "ex_covid_development"').mae)=={1.}
    assert set(result.query('window == "covid"').mae)=={4.}


def test_modified_reference_grid_rejected_before_model_fitting(tmp_path):
    grid=tmp_path/'grid.csv';grid.write_text('quarter,bridge\n2025-Q1,1\n')
    grid.with_suffix('.manifest.json').write_text(json.dumps({'trajectory_sha256':hashlib.sha256(grid.read_bytes()).hexdigest()}))
    grid.write_text('quarter,bridge\n2025-Q1,99\n')
    with pytest.raises(AssertionError):run(grid,tmp_path/'output')


def test_score_excludes_release_day_and_later_but_keeps_reproduction_inputs():
    frame=pd.DataFrame({'quarter':['2025-Q1']*3,'ref_date':['2025-04-29','2025-04-30','2025-05-01'],
                        'release_date':['2025-04-30']*3,'actual_advance':[2.]*3})
    for column in ('frozen_bridge','old_bridge','aligned_bridge','frozen_headline_fixed_weights','old_headline','aligned_headline_fixed_weights'):
        frame[column]=[3.,100.,100.]
    result=summarize(frame,[])
    assert len(frame)==3
    assert set(result.n)=={1} and set(result.mae)=={1.}
