# Legacy inflation challengers — post-port model changes from fed-inflation-forecast

## Question

macro-nowcast's 17-item CPI system was copied from `fed-inflation-forecast` at
`1733a38` (2026-06-11; the legacy history later carries the same change rebased as
`128cef9`). The legacy repo kept changing its models until it was retired on
2026-08-12. Do any of those later changes improve macro-nowcast when they are
judged by macro-nowcast's own release-causal, vintage-aware evidence rather than
the legacy repo's revised-data bakeoff?

## Inventory of legacy post-port changes

Every substantive legacy commit after the port (`git log 128cef9..0f62448`,
excluding daily-run and data-refresh commits):

| Legacy commit | Change |
| --- | --- |
| `419b923` 06-19 | Dynamic bracket spectrum for report market probabilities |
| `e4ce621`, `66f4b6c`, `a5ab2ad`, `7c63c61` 07-04..07-09 | External-source refresh hardening, Manheim skip handling, CI non-fatal pushes |
| `4a456c3`, `cfe9e1b` 07-04..07-06 | Challenger registry + bakeoff (`challengers.yaml`, `challenger_bakeoff.py`), TSA fetcher, TSA airfares variant grid |
| `c57782a` 07-06 | Food-at-home, transport services, medical services and insurance challengers |
| `82920aa` 07-06 | Shadow-candidate review tool (`challenger_review.py`) |
| `c946dba` 07-06 | Promotes food_home (AR1 + PPI final demand lag 3) and mv_insurance (+ new-vehicle CPI lag 12) |
| `ddbbdbe` 07-19 | "Post-June audit": services simplification, residual-bucket targets, mv_insurance re-spec, energy month-last resampling, long-horizon predictor mean reversion, report/audit changes |

What `ddbbdbe` changed and why, reconstructed from its diff and the legacy
`docs/model_governance.md`:

* **Services (why: the June 2026 miss; wage/claims "added no nowcast-horizon
  signal").** medical_services, recreation_services and food_away went from
  `wages_ahe_yoy` lag 6 + `icsa_yoy` lag 1 + AR1 to AR1 + AR3; education_comm and
  other_services went to AR1 only. ICSA was unmapped from those items in
  `daily_sources.yaml`. Evidence: revised-data expanding walk-forward over
  2015–26, 2019–26 and 2023–26; no significance test.
* **mv_insurance (why: the transport-minus-airfares residual is not insurance).**
  The target moved to the direct BLS NSA index `CUUR0000SETE` (BLS API only).
  On that new target the 07-06 spec (used-vehicle CPI lag 12 + new-vehicle CPI
  lag 12 + AR1) was re-bakeoffed to used-vehicle lag **24** + new-vehicle lag 12
  + AR1, because the lag-12 used-vehicle coefficient turned negative on the direct
  target. So the legacy spec in its final state is used24 + new12 + AR1 on a
  different target; the spec at promotion (`c946dba`) was used12 + new12 + AR1
  on the residual target that macro-nowcast still uses.
* **other_core_goods** derived from the published core-goods aggregate
  `CUSR0000SACL1E` instead of from core CPI.
* **Energy:** gasoline and Henry Hub gas resampled to month-**last** (fetch and
  daily serving) to match how energy v2 lags were selected; legacy reported
  2015–26 OOS energy MAE 1.48 → 1.34.
* **Long horizon:** `meta.exog_projection` holds exogenous predictors flat for six
  months beyond the origin and then reverts them to a 10-year mean (half-life
  12 months). Only horizons beyond the predictor lag window change.
* **Pipeline/report:** corrected CPI release dates, immutable nowcast history with
  audit hashes, residual-inclusive recap attribution, post-release staleness
  warning, swapped interval-calibration verdict labels, a `confidence: low` flag
  for other_services, and an update-type taxonomy in the report.

Classification (A = already in macro-nowcast, S = superseded by later
macro-nowcast work, C = genuine candidate, N = not a candidate):

| # | Change | Class | Reason |
| --- | --- | --- | --- |
| 1 | food_home AR1 + `ppi_fd_yoy` lag 3 (`c946dba`) | C | Not in macro-nowcast (food_home is AR1-only). PPIFID vintages archived. |
| 2 | mv_insurance + `cpi_new_mv_yoy` lag 12, on used lag 12 + AR1 (`c946dba`) | C | Not in macro-nowcast; evaluated on macro-nowcast's residual target. |
| 3 | mv_insurance used lag 24 + new lag 12 + AR1 (`ddbbdbe`) | C | Selected on the direct target; tested here on the production target. |
| 4 | mv_insurance direct target `CUUR0000SETE` (`ddbbdbe`) | S | Basket accounting belongs to #37/#42. The legacy basket counts transportation services, airfares and insurance together (#37), so a better insurance target does not remove the double count. Not on FRED/ALFRED. |
| 5 | other_core_goods from `CUSR0000SACL1E` (`ddbbdbe`) | S | #37's reconciled candidate anchors the goods residual on the same aggregate; #37/#42 replays did not promote it. Legacy itself reported no headline/core accuracy change. |
| 6 | medical_services AR1 + AR3 (`ddbbdbe`) | C | macro-nowcast still uses wage/claims. |
| 7 | recreation_services AR1 + AR3 (`ddbbdbe`) | C | Same. |
| 8 | food_away AR1 + AR3 (`ddbbdbe`) | C | Same. |
| 9 | education_comm AR1 only (`ddbbdbe`) | C | Same. |
| 10 | other_services AR1 only (`ddbbdbe`) | C | Same. |
| 11 | Energy gasoline/nat gas month-last (`ddbbdbe`) | C | macro-nowcast fetch, daily serving and the vintage replay all use month-mean while `energy_v2_data.py` selected lags on month-last. |
| 12 | airfares + TSA throughput vs 2019, lag 1 (legacy shadow) | C | No TSA source in macro-nowcast. |
| 13 | medical_services + physician PPI lag 6 (legacy shadow, HOLD) | C | Cheap: PCU621111621111 vintages archived. |
| 14 | rent + ZORI lag 6 (legacy monitored) | N | Failed the legacy gate; ZORI loading retired in macro-nowcast (`9c9aad2`); no vintages; local file ends 2025-12. |
| 15 | Other `challengers.yaml` research rows (transport gasoline/PPI/TSA, insurance PPI, TSA YoY/MoM variants, food PPI-all/gasoline) | N | Failed the legacy gate or were never advanced. Lag neighbours of 1, 2 and 12 are used below only for out-of-sample lag checks. |
| 16 | `exog_projection` mean reversion (`ddbbdbe`) | C, not evaluated | Touches only horizons > 6 months beyond the origin. The emailed nowcast uses horizons 1–3; only the monthly refit report prints a 12-month path. |
| 17 | CPI release-calendar correction (`ddbbdbe`) | S | #39 verified schedule (`f902b6c`) and refresh (`ae8d1a7`). |
| 18 | Immutable nowcast history with audit hashes (`ddbbdbe`) | S | Durable forecast archive (`c5e8e1d`), release-vintage scorecards (`1980563`), policy/model IDs (#38, `98da0bf`). |
| 19 | Post-release macro staleness warning (`ddbbdbe`) | S | Freshness notices (`881b4dd`) and operational monitoring (`81f7b33`). |
| 20 | Residual-inclusive recap attribution (`ddbbdbe`) | C (reporting) | `forecast_tracker.fetch_actual_items` still returns NaN for residual items. Reporting only. |
| 21 | Swapped interval-calibration verdict labels (`ddbbdbe`) | C (bug) | Same swap in `inflation/backtest/walk_forward.py`. Report text only. |
| 22 | other_services `confidence: low` flag and report taxonomy (`ddbbdbe`) | S / N | The report was rebuilt in the unified email (`8f01f06`, `a1dbd5a`); the flag is cosmetic. |
| 23 | ICSA daily-map cleanup + map guard test (`ddbbdbe`) | Contingent | Needed only if the services change (6–10) is adopted. |
| 24 | Bracket spectrum (`419b923`) | N | Market-bracket report framing; the house convention excludes market framing. |
| 25 | External refresh / CI hardening (`e4ce621`, `66f4b6c`, `a5ab2ad`, `7c63c61`) | S | macro-nowcast has its own refresh/CI (`881b4dd`, `94c1524`, Manheim fixes `4c4b8f3`). |
| 26 | Challenger registry, bakeoff and review tools (`4a456c3`, `82920aa`) | Tooling | Assessed at the end. |

## Pre-registered evaluation (written 2026-11-12, before any replay ran)

**Harness.** Item 28's release-causal replay (`release_causal_probability.run_panel`),
exactly as in the electricity comparison: archived ALFRED vintages, 15th-of-month
cadence, current-month target, first-release targets (item targets: first-release
item YoY; residual items: the production identity on first-release levels). Arms
differ only in the candidate item's specification; everything else, including
the bootstrap seed, is identical. Panels:

* `production_frozen` — live policy (frozen December 2022 cutoff), 2023-01 → 2026-08;
* `causal_expanding` — expanding refit, 2019-01 → 2026-08;
* `causal_expanding_long` — expanding refit, 2016-01 → 2026-08. This is new and
  supplementary: it adds item-level power. Electricity price vintages start
  2019-07, so energy is not gated on it.

**Real-time inputs.** ALFRED series enter only after their release day. TSA
checkpoint counts are not on ALFRED. They are published daily for the previous
day, so a day's count is available from the next day, and a month's mean is used
only once the month is complete. Recent overlap between the legacy archive and a
fresh tsa.gov pull is exact, so revision risk is treated as negligible. Energy
month-last uses the same ALFRED daily vintages, with the last released value in
the month instead of the mean.

**Candidates and lag checks.** Each primary candidate is fixed in advance as the
legacy spec. Neighbouring lags are run only to check the legacy choice out of
sample; a neighbour that scores better is reported, **not** substituted.

| Candidate | Primary | Lag/structure checks |
| --- | --- | --- |
| food_home | AR1 + ppi_fd lag 3 | ppi_fd lag 1, 2, 6 |
| mv_insurance (a) | used lag 12 + new lag 12 + AR1 | new lag 6, 18 |
| mv_insurance (b) | used lag 24 + new lag 12 + AR1 | — |
| medical / recreation / food_away | AR1 + AR3 | AR1 only |
| education_comm / other_services | AR1 only | AR1 + AR3 |
| medical_services | champion + ppi_physician lag 6 | — |
| energy | gasoline and nat gas month-last | — |
| airfares | champion + tsa_pax_vs_2019 lag 1 | lag 2, 3 |

**A candidate clears if it meets all five requirements:**

1. **Item gain.** Item MAE is at least 5% lower than the champion's on both
   `production_frozen` and `causal_expanding`.
2. **Significance.** One-sided Diebold–Mariano test on absolute-error
   differentials (Newey–West variance, Harvey–Leybourne–Newbold small-sample
   correction) gives p < 0.10 on the longest eligible panel: `causal_expanding_long`,
   or `causal_expanding` for energy and TSA. A circular block bootstrap (block 6)
   is reported as a check.
3. **Stability.** On that same panel, item MAE is lower in both halves of the
   targets and in at least two-thirds of calendar years with six or more scored
   targets.
4. **Aggregate.** With only this candidate swapped in, headline MAE does not rise
   on `production_frozen` or `causal_expanding`. Core MAE must not rise either,
   except for food and energy items, which core excludes by construction.
5. **Real time.** Every input is available before the forecast date, and
   production has, or can cheaply add, a source for it.

TSA history starts in 2019. An expanding fit therefore needs 24 training rows and
falls back to AR(1) until early 2021. On `causal_expanding`, TSA requirements 1–3
are scored only on cadences where the candidate is actually fitted, and the
fallback rows are reported separately.

A services change that clears applies only to its own item. The ICSA map cleanup
(#23) follows only if every ICSA consumer is dropped. Candidates that clear go into
a separate final commit with production `cpi_items.yaml` changes; the calibration
gate must pass on that commit. A candidate that fails stays out, and the failing
evidence is recorded below.
