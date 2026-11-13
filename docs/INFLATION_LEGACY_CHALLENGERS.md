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

## Result (run 2026-11-12): one candidate clears — other_services AR(1)

`PYTHONPATH=src python -m inflation.backtest.legacy_challengers` (about 8 CPU-minutes;
`--from-cache` rescores the saved replay). Replay rows are in
`results/backtest/inflation_legacy_challengers/`. Score tables and `report.json`
are committed in [`docs/inflation-legacy-challengers/`](inflation-legacy-challengers/)
with vintage-receipt and input hashes. The baseline reproduces the electricity
replay exactly: production headline 0.2307 / core 0.1297 (n=43), expanding
0.2004 / 0.1757 (n=91). The long panel is 0.1714 / 0.1493 (n=127).

### Gate outcome

Item MAE gain = 1 − candidate/champion MAE against first-release item YoY. DM p is
one-sided, on the significance panel (long, or expanding for TSA/energy). Years =
calendar years improved out of years with at least six targets. Aggregate Δ =
candidate − champion MAE in pp (production / expanding).

| Candidate | Item gain prod / exp / long | DM p | Halves | Years | Headline Δ | Core Δ | Verdict |
| --- | --- | ---: | --- | ---: | --- | --- | --- |
| food_home + PPI FD lag 3 | +3.3% / +13.6% / +11.9% | 0.054 | +, + | 7/11 | −0.0017 / −0.0021 | excluded | fails 1, 3 |
| mv_insurance + new-veh lag 12 (`c946dba`) | +4.3% / +1.7% / +1.6% | 0.068 | +, + | 6/11 | **+0.0036 / +0.0022** | **+0.0036 / +0.0016** | fails 1, 3, 4 |
| mv_insurance used 24 + new 12 (`ddbbdbe`) | +6.8% / +3.2% / +3.2% | 0.020 | +, + | 9/11 | **+0.0079 / +0.0034** | **+0.0076 / +0.0025** | fails 1, 4 |
| medical AR1 + AR3 | +17.7% / +17.2% / +13.2% | 0.016 | +, + | 7/11 | −0.0022 / −0.0023 ¹ | −0.0019 / −0.0051 ¹ | fails 3 (7/11 < 2/3) |
| recreation AR1 + AR3 | +5.4% / +12.3% / +9.4% | 0.085 | +, + | 6/11 | +0.0007 / −0.0009 ¹ | −0.0001 / **+0.0025** ¹ | fails 3, 4 |
| food_away AR1 + AR3 | +27.1% / +34.1% / +31.7% | 0.055 | +, + | 6/11 | −0.0051 / −0.0027 ¹ | excluded | fails 3 |
| education AR1 only | −0.6% / +1.1% / +1.0% | 0.244 | +, + | 5/11 | −0.0001 / −0.0001 | −0.0002 / **+0.0001** | fails 1–4 |
| **other_services AR1 only** | **+16.0% / +7.1% / +7.0%** | **0.027** | +, + | **8/11** | **−0.0058 / −0.0035** | **−0.0021 / −0.0018** | **clears** |
| medical + physician PPI lag 6 | +0.7% / +2.2% / +0.6% | 0.358 | −, + | 8/11 | −0.0018 / −0.0011 | −0.0021 / −0.0010 | fails 1, 2, 3 |
| airfares + TSA vs 2019 lag 1 | −0.6% / −1.5% ² | 0.621 | −, − | 2/6 | −0.0006 / −0.0029 | +0.0011 / −0.0034 | fails 1–4 |
| energy month-last gas/nat gas | −3.8% / +5.5% | 0.194 | +, − | 4/8 | −0.0034 / **+0.0054** | excluded | fails 1–4 |

¹ AR(3) needs October 2025 CPI, which BLS never published, so the 2026-01-15
cadence has no AR(3) forecast. The replay drops a missing item and renormalizes
the basket. Production (#41) holds the item at its last rate instead. Shown here
is that production-equivalent fill. With renormalization, medical's production-panel
core Δ is **+0.0035** and headline +0.0015, and food_away's headline gain shrinks to
−0.0009. The gate as registered uses renormalization. The fill changes no verdict:
medical, recreation and food_away fail requirement 3 either way.
² TSA on the expanding panels is scored on the 66 cadences from 2021 on where
the candidate is actually fitted (pre-registered). The long panel adds no TSA
rows.

Item RMSE agrees in direction with item MAE for every primary except TSA and
energy, where RMSE improves while MAE worsens on one panel. The block bootstrap p
is within 0.04 of the DM p everywhere (`item_scores.csv`).

### Lag and structure checks (out of sample; not substituted)

| Item | Variant: item gain prod / exp / long | Reading |
| --- | --- | --- |
| food_home PPI FD | lag 1: +5.5 / +11.9 / +6.9%; lag 2: +4.5 / +13.6 / +9.2%; **lag 3**: +3.3 / +13.6 / +11.9%; lag 6: −4.9 / +1.9 / −0.8% | Lags 1–3 are interchangeable; lag 6 fails. Lag 3 is defensible but no lag clears requirement 1 under the production policy. |
| mv_insurance new-vehicle | lag 6: +3.1 / +1.0 / +0.7%; **lag 12**: +4.3 / +1.7 / +1.6%; lag 18: −5.6 / −0.8 / −0.3% | Lag 12 is the best item lag. Every lag is within noise of the aggregate. |
| medical / recreation / food_away | AR1 only: −1.1 / +2.1 / +1.8%; −3.8 / +9.2 / +7.6%; +3.3 / +24.7 / +26.4% | AR1 + AR3 beats AR1 only for all three; the AR3 term carries the gain. |
| education / other_services | AR1 + AR3: +2.1 / +3.2 / +1.7%; +15.2 / +5.1 / +4.9% | Education: neither helps. other_services: AR1 is better on the item over the expanding panels; aggregates are similar (fill: −0.0054 / −0.0038 headline). |
| airfares TSA | lag 2: −9.2 / −4.2%; lag 3: −8.1 / −2.7% | Lag 1 is least bad; every lag loses. |

### Reading by candidate

* **other_services → AR(1) clears every requirement.** Under the production
  frozen fit, the wage term is negative (−0.51, p=0.10). The ICSA term is fitted
  mostly on 2020, when claims YoY exceeded +2,000%. Removing both cuts item MAE
  in all four production-panel years and in 8 of 11 long-panel years (2019, 2021
  and 2024 are worse). The aggregate gain is small and not significant on its own
  (headline DM p 0.13 / 0.11). It does not hurt either aggregate on either panel,
  under either missing-item policy. Caveats: AR(1) here is nearly persistence
  (item MAE 2.689 vs persistence 2.681), and it adds a −0.66 pp item bias on the
  production panel, which is about −0.01 pp of headline at a 1.5% weight. The item
  is still a noisy plug (#37), not a measured index. The change removes a harmful
  regression, not a new signal.
* **Services simplification as legacy shipped it.** Swapping all five `ddbbdbe`
  service specs together (production missing-item fill), headline MAE falls
  0.2307 → 0.2169 on the production panel (DM p 0.03), 0.2004 → 0.1957 expanding
  and 0.1714 → 0.1678 long. Core falls 0.1297 → 0.1233, 0.1757 → 0.1717 and
  0.1493 → 0.1465. This bundle was **not pre-registered**, and three of its five
  items individually miss the stability rule. Medical misses by one year (7 of 11),
  and food_away has a +27–34% item gain but wins only 6 of 11 years. Treat this as
  the strongest lead for a separately pre-registered bundle test, not as evidence
  for promotion.
* **food_home PPI final demand.** The legacy +16.1% largely disappears under
  production's frozen fit (+3.3%; the second half of 2023–26 regresses). It
  survives on expanding fits (+12–14%), so it is a training-policy question (#38)
  rather than a predictor that works under production's policy. The gain is
  concentrated in 2021–23; 2026 is worse (−0.16 pp). Headline gains are about
  −0.002 pp.
* **mv_insurance.** Both legacy specs improve the synthetic residual target a
  little and **worsen headline and core** on both panels. That is the case the
  task warned about: an item gain that turns into an aggregate loss. #40 measured
  this residual's errors at −0.91 correlation with other_services, so an
  insurance gain is offset in the basket. The `ddbbdbe` used-lag-24 spec was chosen on a
  different (direct BLS) target; on macro-nowcast's target it adds +0.55 pp item
  bias and costs about +0.008 pp of production headline MAE.
* **Energy month-last.** The legacy 2015–26 gain (1.48 → 1.34) does not
  replicate release-causally: −3.8% on the production panel, +5.5% expanding
  (driven by 2021), and expanding headline worsens by +0.005 pp. Month-mean stays.
  This covers the monthly-cadence path only. The intra-month daily path also
  averages month-to-date, and it has no vintages (#44).
* **Airfares TSA.** The legacy review's own warning shows up again: the
  candidate regresses in 2024 (2.44 → 3.02 pp) and gains in 2023 and 2026. The
  net is no improvement, and lags 2–3 are worse. Not adopted; no TSA fetcher is
  needed.
* **Medical physician PPI lag 6** (legacy HOLD): +0.6–2.2% item gain, not
  significant. Aggregate effect is slightly favourable but immaterial.

## Decision

* **Propose** `other_services` → AR(1) only. **Not committed.** The task required
  the inflation calibration gate to pass on any spec commit, and that gate cannot
  currently run on any revision (see below). The proposed change is two hunks:
  in `cpi_items.yaml`, set other_services to
  `model: {type: "ar1_only", predictors: [], fallback: "ar1"}`; in
  `daily_sources.yaml`, remove `other_services` from `icsa_yoy.items` (#23 in the
  inventory). ICSA stays mapped for medical, education, recreation and food_away,
  which still use it. A replay of the production panel from that edited config
  reproduces the substituted result exactly (headline 0.2249, core 0.1276; n=43).
  A live-config guard, committed here, already requires every daily-mapped item to
  consume its predictor, so the second hunk cannot be forgotten.
* **Do not adopt** food_home PPI, either mv_insurance spec, energy month-last,
  TSA airfares, physician PPI, or the education change. Do not promote the
  services bundle on this evidence. Follow-up #48 pre-registers a bundle-level
  test.
* **Ported:** the interval-verdict label fix (inventory #21; separate commit).
  **Not ported:** `exog_projection` (#16). It cannot change any emitted horizon
  (1–3 months); revisit only if a 12-month path is ever emailed. Residual recap
  attribution (#20) is a reporting improvement worth a small follow-up. It
  inherits the overlapping-basket problem, so it should wait for #42/#45.
* **Challenger tooling (inventory #26): not ported.** The legacy bakeoff scores
  revised data with one-step fitted values. It also uses the actual lag-1 target,
  current-vintage predictors and an expanding refit regardless of production
  policy. The review tool adds in-sample HAC significance and coefficient-sign
  stability, which are not out-of-sample evidence. The release-causal harness plus
  pre-registration already covers more than both. The registry idea is still
  worth keeping: candidates in one table, a status per candidate, and promotion
  as a separate edit. `legacy_challengers.CANDIDATES` is already that table. If
  more challengers arrive, move it into a YAML file and reuse this module, rather
  than port the legacy scripts.

## Calibration gate cannot run (pre-existing; found here)

`calibration_validation.py` raises `Mismatched calibration forecasts` on this
branch, on its unmodified base `72243a0`, and with every calibration input
byte-identical to the main checkout's. The last saved passing output in the main
checkout is dated 2026-09-12. The cause: since #36 (`9beac77`), `load_error_frame("core")`
reads the corrected-core store `results/backtest/inflation_core_v2/walkforward_results.csv`
(`cpi_ex_food_energy_v2`). The gate's reference table is still the legacy, untagged
`results/backtest/walkforward_results.csv`. On their 249 shared keys, core forecasts
differ by up to 1.89 pp and headline forecasts by up to 1.55 pp. The gate reads
neither `cpi_items.yaml` nor any model, so it could not have tested this spec change
anyway. Repair requires rebuilding or re-pointing the reference walk-forward store.
That changes production calibration inputs, so it is out of scope here; it is
TODO #49.

## Limits

* **Small development panels.** The production panel has 43 scored targets, and
  none is an untouched holdout. The expanding panels overlap the production one.
  Using three panels with one significance test per candidate limits but does not
  remove multiple-testing risk: across 11 primaries at p < 0.10, about one false
  pass is expected by chance. other_services' pass rests on p = 0.027 plus
  consistent direction on all panels.
* **Monthly cadence only.** The intra-month daily path (energy, airfares,
  transport, and every ICSA-mapped service item) has no vintages (#44). For
  other_services, production currently refreshes the item intra-day because of
  ICSA. After the change it follows the monthly path, which is what was replayed.
* **Residual targets** (mv_insurance, other_services) are reconstructions from
  the production identity on first-release levels, inside the overlapping
  basket. A basket change (#42/#45) would require re-testing them.
* **Manheim** has no vintages, so used_vehicles is AR(1) in every arm, unchanged
  from item 28.
* **TSA** is not vintaged. Its real-time rule rests on next-day posting and an
  exact 184-day overlap between the legacy archive and a fresh pull, not on an
  archive. The local copy is `data/processed/tsa_throughput.csv` (gitignored).
* **Calibration.** Changing a spec changes the training policy ID. The existing
  error stores were built on the old spec and would need rebuilding with any
  promotion, after #49 restores the gate.

## Reproduce

```sh
# TSA daily counts (only needed for the airfares arms): copy the legacy archive
# to data/processed/tsa_throughput.csv and extend it from tsa.gov.
PYTHONPATH=src .venv/bin/python -m inflation.backtest.legacy_challengers       # replay + score
PYTHONPATH=src .venv/bin/python -m inflation.backtest.legacy_challengers --from-cache
PYTHONPATH=src .venv/bin/python -m pytest tests/inflation/test_legacy_challengers.py -q
```
