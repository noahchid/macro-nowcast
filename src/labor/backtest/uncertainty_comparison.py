"""Summarize uncertainty candidates on identical dates across all methods/windows."""
import pandas as pd
from shared.paths import BACKTEST_DIR


def run():
    rows=[];prows=[]

    for system,folder in [('gdp',BACKTEST_DIR/'uncertainty/gdp'),('labor',BACKTEST_DIR/'labor_horizon_calibration')]:
     intervals=pd.read_csv(folder/'intervals.csv');probs=pd.read_csv(folder/'probabilities.csv')
     for sample,start,end in [('since2023','2023-01-01',None),('since2025','2025-01-01',None),('development','1900-01-01','2023-01-01')]:
      for kind,df,levelcol,metric,cols in [('interval',intervals,'level','interval_score',['covered','width','interval_score']),('probability',probs,'threshold','brier',['brier'])]:
       d=df[df.target_period>=start]
       if end:d=d[d.target_period<end]
       for (target,level),part in d.groupby(['target',levelcol]):
        keys=['target_period','forecast_date','horizon']
        common=part.pivot(index=keys,columns=['method','window'],values=metric).dropna().index
        for (method,window),group in part.groupby(['method','window']):
         p=group.set_index(keys).reindex(common)
         row={'system':system,'sample':sample,'target':target,levelcol:level,'method':method,'window':window,'n':len(p),'unique_periods':p.index.get_level_values('target_period').nunique()}
         row.update({c:p[c].mean() for c in cols})
         (rows if kind=='interval' else prows).append(row)
    pd.DataFrame(rows).to_csv(BACKTEST_DIR/'uncertainty/interval_comparison.csv',index=False)
    pd.DataFrame(prows).to_csv(BACKTEST_DIR/'uncertainty/probability_comparison.csv',index=False)
    x=pd.DataFrame(rows); print(x[(x['sample']=='since2023')&(x.level==.9)].to_string(index=False))


if __name__ == "__main__":
    run()
