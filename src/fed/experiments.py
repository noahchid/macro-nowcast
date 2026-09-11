"""Reproduce development comparisons; never selects a live model automatically."""
import json
import pandas as pd
from fed.backtest import walk_forward
from fed.model import metrics
from shared.paths import DATA_PROC, BACKTEST_DIR


def run():
    panel = pd.read_csv(DATA_PROC / 'fed_training_panel.csv')
    rows = []
    summary = {}
    for name, preprocessing, weighting in [('v2_standard', 'standard', None),
                                          ('v3_robust', 'robust', None),
                                          ('robust_balanced', 'robust', 'balanced')]:
        tested = walk_forward(panel, preprocessing=preprocessing, class_weight=weighting, test_leads=(1,))
        tested = tested.loc[tested.model == 'observed'].copy()
        tested['model'] = name
        rows.append(tested)
        summary[name] = metrics(tested)
    pd.concat(rows).to_csv(BACKTEST_DIR / 'fed_candidates.csv', index=False)
    (BACKTEST_DIR / 'fed_candidates.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    run()
