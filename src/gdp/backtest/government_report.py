"""Summarize same-vintage government experiments, including the production target."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd
from shared.paths import ROOT
from shared.signal import _json_safe
from gdp.backtest.vintage_replay import score_comparison


def finalize(output):
    output=Path(output)
    rows=pd.read_csv(output/'component_predictions.csv')
    from gdp.backtest.government_validation import component_metrics
    current=rows[rows.production_target_match.eq(True)]
    component_metrics(current).to_csv(output/'component_current_target_summary.csv',index=False)
    availability=pd.read_csv(output/'fiscal_availability.csv')
    # Compare actual vintage availability to the approximate policy, without
    # changing the vintage-based model input or pretending it is an official lag.
    q=pd.to_datetime(availability.latest_observation).dt.to_period('Q')
    approx=q.dt.end_time.dt.normalize()+pd.Timedelta(days=120)
    availability['approximate_availability']=approx
    availability['actually_available_but_120day_mask_withholds']=pd.to_datetime(availability.ref_date)<approx
    availability.to_csv(output/'fiscal_availability.csv',index=False)
    point=rows.pivot(index=['quarter','ref_date'],columns='policy',values='forecast')
    holes=point[point.primary.isna()].reset_index()
    headline={}
    for policy in ('primary','employment_ar_backup','lagged_fiscal_backup'):
        path=output/f'headline_{policy}.csv'
        if path.exists():headline[policy]=pd.read_csv(path)
    comparisons={}
    if len(headline)==3:
        baseline=headline['primary']
        for policy in ('employment_ar_backup','lagged_fiscal_backup'):
            candidate=headline[policy]
            mask=baseline.production_target_match.eq(True)
            comparisons[policy]=score_comparison(baseline[mask].copy(),candidate[mask].copy())
    text=json.dumps(_json_safe(comparisons),indent=2).replace('revised_lag_baseline','primary').replace('input_vintage','candidate')
    (output/'headline_current_target_summary.json').write_text(text)
    summary={'schema':'government-validation-summary/1','component_dates':len(point),'component_quarters':point.index.get_level_values('quarter').nunique(),
             'primary_missing_dates':holes[['quarter','ref_date']].to_dict('records'),
             'fiscal_mask_audit':{'rows':len(availability),'latest_available_reference_withheld_by_120day_proxy':int(availability.actually_available_but_120day_mask_withholds.sum()),
                                 'interpretation':'Availability difference only; not a measured score improvement.'},
             'headline_dates':len(headline.get('primary',[])),
             'headline_current_target_dates':int(headline['primary'].production_target_match.eq(True).sum()) if headline else 0,
             'decision':'No promotion. Fallback gains come from only one missing-input quarter; stronger evidence and shutdown-sensitive sources are required.',
             'followups':['Evaluate archival public construction and government payroll detail or monthly fiscal outlays with correct GDP mapping; transfers and total outlays are not interchangeable with real government GDP.',
                          'Test bounded last-released/mean baselines on untouched fallback events and full headline intervals before promotion.',
                          'Versioned daily calibration and probability validation remain separate from residual-bootstrap replay.'],
             'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'src/gdp/backtest/government_validation.py']},
             'executed_initial_source_sha256':hashlib.sha256((output/'executed_initial_source.py').read_bytes()).hexdigest()}
    (output/'summary.json').write_text(json.dumps(_json_safe(summary),indent=2))
    return summary


if __name__=='__main__':
    from gdp.backtest.government_validation import OUTPUT
    print(json.dumps(_json_safe(finalize(OUTPUT)),indent=2))
