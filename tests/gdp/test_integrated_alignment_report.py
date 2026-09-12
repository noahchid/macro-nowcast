import numpy as np
import pandas as pd

from gdp.backtest.integrated_alignment_report import interval_metrics, paired_quarter_bootstrap


def test_interval_score_penalizes_misses_and_reports_invalid_rows():
    frame=pd.DataFrame({'actual_advance':[2.,4.,1.], 'ci_lower':[1.,1.,np.nan], 'ci_upper':[3.,3.,2.]})
    result=interval_metrics(frame)
    assert result['n']==2 and result['missing_or_invalid']==1
    assert result['coverage_90']==.5 and result['mean_width']==2.
    assert result['mean_interval_score_90']==12.  # scores2 and22


def test_paired_quarter_resampling_preserves_identical_policy_zero_difference():
    baseline=pd.DataFrame({'quarter':['2025-Q1']*3+['2025-Q2'],
        'nowcast':[1.,2.,3.,4.], 'actual_advance':[2.,2.,2.,3.]})
    result=paired_quarter_bootstrap(baseline,baseline.copy(),n_draws=100)
    assert result['n_quarters']==2
    assert result['delta_mae_integrated_minus_baseline']==0.
    assert result['ci95']==[0.,0.]
