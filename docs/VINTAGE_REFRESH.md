# Staged legacy vintage-cache refresh — item 33

Item 23 found 25 ALFRED archives without retrieval receipts. They were re-fetched
into an isolated stage with the shared bounded/paginated client, compared with
the originals, and replaced only where the comparison validated. Originals are
kept byte-for-byte. Affected evidence was rebuilt on identical forecast dates.

```sh
PYTHONPATH=src .venv/bin/python -m shared.vintage_refresh --end 2026-09-29   # stage + compare
PYTHONPATH=src .venv/bin/python -m shared.vintage_refresh --compare-only     # re-compare staged
PYTHONPATH=src .venv/bin/python -m shared.vintage_refresh --apply            # replace validated
```

Stage: `data/processed/vintage_refresh/`; originals: `.../originals/`; comparison:
`results/backtest/vintage_refresh/comparison.{csv,json}`.

## How archives were compared

Within each original's release window, both archives are first **compacted**:
a row that repeats the previous value for the same observation is dropped (it
never changes an as-of lookup; a value restated after a missing release is kept).
Old fetches recorded such repeats; the shared client records changes and splits
long ranges. Raw key differences are kept in the report alongside.

| Status | Meaning | Replaced? |
|---|---|---|
| `identical_within_window` | same change events; refresh may extend past the window | yes |
| `original_incomplete` | refresh adds events the original lacked; nothing lost, no value conflicts | yes |
| `original_later_availability` | every "lost" event reappears with the same value at an earlier release date | yes |
| `conflict` | lost events or conflicting values | no |

## Result: 24 replaced, 1 kept

- **12 identical:** GDP growth rate (both copies), GDPNow, CCSA, DFEDTAR, JOLTS
  (3 series), MANEMP, PAYEMS, TEMPHELPS, UMCSENT.
- **11 original incomplete:** AWHAETP (36), BAA10Y (271), CPILFESL (1), DGS2 (267),
  GDPC1 (1), ICSA (4), PCEPILFE (15), T5YIE (253), UNRATE (1), T10Y2Y (267),
  VIXCLS (200). Almost all added events are explicit missing values (holidays,
  withdrawn prints) that the old fetcher discarded (item 23's "missing values not
  preserved"). ICSA also gains two finite restatements in 2018–2019.
- **1 later availability:** DFEDTARU. The original stamped 1,109 target-range values
  from 2008-12-16 to 2011-12-29 as first known on 2012-01-01; the refresh has the
  same values known 1–3 days after each date, which is correct.
- **Kept: BAMLC0A4CBBB** (claims research BBB spread). The refresh has lost the
  first 14 days (from 2023-09-12) because FRED serves ICE BofA series only for a
  rolling three-year window. The original holds history FRED no longer provides,
  so it stays, still marked legacy-unverified.

**No first-release label changed** in any replaced archive. Inventory after
replacement: 70 verified, 1 legacy (`python -m shared.vintage_audit`).

## Evidence rebuilt on identical dates

Denominator and label effects are reported separately from model effects.

**Claims chain (#11 → #22 → #32 → promotion → production seed).** The ICSA/CCSA
replacements changed pinned input hashes, so the whole chain was rerun with the
original arguments (start 2015-01-01, as-of 2026-09-12). This also repaired the
chain: #32 had changed `claims_model.py`, which the #22 harness pins, so #22 could
not be rerun before.

- Denominator: 609 → 610 target weeks. The added week (ending 2026-09-05, released
  2026-09-10) is new data: the old ICSA archive predates that release although the
  replay cutoff is 2026-09-12. Two forecasts whose cutoffs now see a withdrawn ICSA
  print lose a complete input, so some all-period cells shrink by two (e.g. 551 → 549).
- Labels: no first-release value changed.
- #11: of 14,616 shared forecasts, 20 changed (legacy-core and AR(1) comparison arms only).
- #22: since-2023 corrected-core 1-day MAE 19.48K → 19.43K; conclusions unchanged.
- #32: gate verdict identical (log/Huber and four-week mean pass); holdout MAE for
  log/Huber 9.27K → 9.23K (1 day), 12.57K → 12.53K (28 days); refit reproduction 4e-9.
- Production seed (`src/labor/config/claims_error_seed.csv`): 1,209 shared rows
  identical; 4 rows removed (2018-11-24, 2019-07-06 ×2, 2019-07-13), 2 added
  (2026-09-05). Live bands as of 2026-09-29 are unchanged.

**Fed model (`docs/fed-validation/`).** Rebuilt with the original build date
(2026-09-10): the same 119 meetings, identical outcome labels and baselines.
Observed-model one-day Brier 0.2917 → 0.2911, seven-day accuracy 81.5% → 80.7%
(one meeting), 30-day Brier 0.2676 → 0.2698. Robustness intervals keep their
signs (e.g. one-day Brier improvement vs prior −0.124 → −0.125). The inputs changed
through DFEDTARU's corrected availability dates and restored missing-value events.

**Not rebuilt:** labor release-vintage and cadence replays (PAYEMS identical;
UNRATE gains one missing-value event; their first-release labels are unchanged),
GDP evidence (both GDP archives identical within their windows).

## Production caches

This refresh replaced local caches. CI keeps its own `data/processed` in the
Actions cache, so its copies of these archives stay legacy until the same staged
refresh runs there (`--end` today, review `comparison.csv`, then `--apply`). The
committed evidence and claims seed above ship with the code.
