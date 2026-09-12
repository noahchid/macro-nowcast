# Phase 1 Calibration Validation — GDP

Expanding evaluation over the last 8 ex-COVID quarters (2024-04-01 … 2026-01-01); everything scored at quarter t is fit only on ex-COVID walk-forward data from quarters strictly before t.

## Before / after

Columns: before = current bootstrap (in-sample residuals); platt = existing Platt layer on the bootstrap probs; after = new OOS-error scheme; after_platt = new scheme + expanding Platt shift; wired = what ships to the daily report.

| metric | target | before | after | before_width | after_width | platt | after_platt | climatology | wired |
|---|---|---|---|---|---|---|---|---|---|
| coverage_90 | 0.900 | 1.000 | 0.875 | 10.729 | 5.724 |  |  |  |  |
| coverage_80 | 0.800 | 1.000 | 0.750 | 8.132 | 4.369 |  |  |  |  |
| brier_gt_0.0 |  | 0.155 | 0.118 |  |  | 0.128 | 0.120 | 0.120 | 0.155 |
| brier_gt_1.0 |  | 0.266 | 0.226 |  |  | 0.244 | 0.229 | 0.201 | 0.266 |
| brier_gt_2.0 |  | 0.286 | 0.355 |  |  | 0.290 | 0.355 | 0.315 | 0.286 |
| brier_gt_3.0 |  | 0.305 | 0.317 |  |  | 0.314 | 0.326 | 0.268 | 0.305 |

## Gate (on the wired configuration)

- coverage_90_in_[0.80,0.98]: PASS
- coverage_80_in_[0.68,0.92]: PASS
- wired_brier_<=_baseline_all_thresholds: PASS

**Gate: PASS**

## Probability decision (Platt replace-vs-compose, decided empirically)

- mean Brier, raw bootstrap (in-sample residuals): 0.2529
- mean Brier, existing Platt layer on bootstrap:   0.2439
- mean Brier, new OOS scheme alone:                0.2540
- mean Brier, new OOS scheme + Platt shift:        0.2575
- mean Brier, climatology (reported, not gated):   0.2260

**Decision: KEEP** — wired probabilities are UNCHANGED (raw bootstrap): no candidate — the new OOS scheme, the existing Platt layer, or their composition — beat the in-sample baseline at every threshold on this window, so only the conformal intervals are wired and the threshold probabilities stay as they were. Revisit at the next quarterly refit as OOS quarters accumulate.
