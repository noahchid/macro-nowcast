import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from labor.backtest.claims_causal import paired_scores
p=Path('results/backtest/claims_causal');d=pd.read_csv(p/'predictions.csv');r=json.loads((p/'report.json').read_text())
paired_scores(d).to_csv(p/'paired_summary.csv',index=False)
missing=d[(d.model=='corrected_core') & d.forecast.isna()].copy()
missing['reason']=missing.feature_audit.map(lambda a:json.loads(a)[-1]['status'])
missing.drop(columns=['feature_audit']).to_csv(p/'missing_forecasts.csv',index=False)
rows=[]
core=d[d.model=='corrected_core'].copy()
keys=['target_period','horizon_days']
core['carry_subset']=np.where(core.projected_carry_features.fillna(0)>0,'projected_external_carry','no_projected_external_carry')
for subset in core.carry_subset.unique():
 selected=d.merge(core.loc[core.carry_subset==subset,keys],on=keys)
 scores=paired_scores(selected);scores['carry_subset']=subset;rows.append(scores)
pd.concat(rows).to_csv(p/'carry_paired_summary.csv',index=False)
source=Path('src/labor/models/claims_model.py')
checks={'corrected_source_current_matches':hashlib.sha256(source.read_bytes()).hexdigest()==r['corrected_source_sha256'], 'inputs_unchanged':all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==r['input_sha256'][sid] for sid,path in r['input_files'].items())}
assert all(checks.values())
r['postprocessed_audit']={**checks,'missing_corrected_core':len(missing),'missing_reason_counts':missing.reason.value_counts().to_dict(),'missing_steps':sorted(missing.steps.unique().tolist()),'missing_last_known_targets':sorted(missing.last_known_target.unique().tolist()),'negative_forecasts':d.assign(negative=d.forecast.lt(0)).groupby('model').negative.sum().to_dict(),'financial_training_confound':'BBB vintages start September 2023; full-financial fits use much shorter complete-case histories. A matched recent-window core comparison is required before attributing improvement to financial predictors.', 'carry_definition':'At least one external feature projected forward in corrected-core feature audit; compared policies share the exact target/horizon subset.', 'model_audit_counts':{name:{'forecasts_using_projected_carry':int(g.projected_carry_features.fillna(0).gt(0).sum()),'projected_carry_features':int(g.projected_carry_features.fillna(0).sum()),'forecasts_with_omitted_predictors':int(g.omitted_predictors.fillna('[]').map(lambda s:bool(json.loads(s))).sum()),'fallbacks':int(g.fallback.sum())} for name,g in d.groupby('model')}}
(p/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False))
print(json.dumps(r['postprocessed_audit'],indent=2))
print(d[d.model=='corrected_financial_experimental'].query('status == "ok"').groupby('horizon_days').target_period.agg(['min','max','count']))
