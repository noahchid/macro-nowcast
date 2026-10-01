# GDP causal HF promotion — #26 progress, September 17

**Research infrastructure and archive diagnosis completed; #26 remains open.**
No production HF caller was replaced. The old per-date development panel cannot
establish matching production-cadence or prospective headline/interval/probability
skill, so it does not justify promotion.

The research gate now evaluates expanding and rolling candidates on identical
released, fitted forecast dates, averaging errors by economic quarter. This closes
the candidate-specific denominator gap in #17. Each fitted research state now saves
its full serialized HF model, component, horizon, forecast/target dates, training
quarters, latest label release, schema and SHA-256 identity. Gate receipts record
schema, shared date count, quarters, scores and selection. States are explicitly
research-only, not historical production model receipts.

Replayed all **3,899** eligible component forecasts. All gated predictions are
unchanged; **97** adjustments remain. The two candidates happened to share fit
availability in this dataset, but a regression test now prevents unfair comparisons
when they differ. Since 2023, services MAE remains **1.253 → 1.205** and net exports
**0.901 → 0.882**, in component units. This is reused development evidence, not an
untouched holdout, headline GDP gain, or interval/probability result.

## Archive and early-horizon findings

- Credit spread `BAMLC0A0CM` contains **796** archived rows, September 12, 2023
  through September 10, 2026. Its hash-verified retrieval requested observations
  since 2004, reports complete pagination and preserves missing values. The saved
  response itself has no earlier observations. This rules out truncation within
  this saved completed response; it does not prove older vintages never existed
  elsewhere. Nonresidential training remains below the unchanged 16-quarter gate.
- Goods has **0/168** primary forecasts in month 1 and **5/168** in month 2;
  the other dates use release fallbacks. The recorded first-quarter example lacks
  current-quarter real PCE. This is an availability/model-regime issue, not simply
  an empty prediction. Do not train a primary-bridge adjustment on fallback errors.
- Net exports has no primary forecasts in months 1–2: **100 AR** and **236 release
  fallback** rows. It has 96 primary rows in month 3 and 135 after quarter end.
  Preserve separate baseline regimes in any future causal training specification.
- Of 163 missing baselines across all components, **157 are government** (143 in
  month 1); most early goods/trade exclusions are finite fallback forecasts.
  Government availability/robustness remains linked to #25/#35.

## Remaining promotion gates

1. Freeze a candidate specification and evaluation boundary before collecting new
   results. Existing 2016–2026 development quarters cannot be relabeled holdout.
2. Replay the exact quarterly production refit cadence and current daily target,
   or collect prospective shadow forecasts; persist horizon states and predictions.
3. Evaluate each baseline regime separately on common dates. Earlier credit-spread
   sources require genuine archival evidence and source contracts; do not replace
   missing historical vintages with revised current observations or lower the gate.
4. Refit the complete headline ensemble and compatible weights/calibration for
   each policy. Require point, interval coverage/width/score and probability evidence,
   including stress periods and missing-input cases. Coordinate #21/#24/#31/#34.

Reproduce:

```sh
PYTHONPATH=src .venv/bin/python -m gdp.backtest.hf_causal_report --output results/backtest/gdp_hf_causal/shared_gate
PYTHONPATH=src .venv/bin/python -m gdp.backtest.hf_coverage_audit
```

Original #17 outputs are preserved. New outputs live in `shared_gate/` and
`coverage_audit.json`. **18 focused tests pass**, including future-label isolation,
unique-quarter validation, unequal candidate availability and serialized-state
prediction reproduction. No source download, production refit, email or deployment.

## Headline effect and decision — September 30 (closed; production kept)

`PYTHONPATH=src .venv/bin/python -m gdp.backtest.hf_headline_effect` compares
three arms on the 370 vintage-replay dates against first-release GDP, holding
ensemble weights fixed. The replayed nowcasts already include production's HF
adjustments (services, nonresidential, residential and goods), while the causal
baseline has none, so the candidate must **replace** production's adjustments:

| MAE, pp (RMSE) | Current production HF | No HF | Causal candidate |
|---|---|---|---|
| All dates (370) | **2.548** (5.204) | 2.585 (5.266) | 2.571 (5.263) |
| Since 2023 (131) | 1.435 (**1.808**) | 1.474 (1.837) | **1.432** (1.819) |
| Dates the candidate adjusts (53) | 1.487 (1.925) | 1.542 (1.971) | **1.440** (1.931) |

Production's HF layer (refit at each date on the bridge's in-sample residuals)
already improves headline over no adjustment. The causal candidate adjusts only
services and net exports, on 53 dates; elsewhere it drops production's useful
adjustments. It is worse overall and ties since 2023 even on the development data
it was chosen on, so no shadow capture was built. An earlier estimate in this
session stacked the candidate on top of production's adjustments (since-2023 MAE
1.402); that was double counting and is withdrawn.

**Decision (user, 2026-09-30): close #26 and keep production's HF layer.** The
research states, gates and audits above remain for any future candidate that
covers all four production-adjusted components.
