# Official inflation calendar refresh — TODO #43

The daily inflation pipeline now refreshes the official BLS CPI and BEA Personal
Income and Outlays schedules, at most once per day per source. It validates reference
months, schedule years, release timestamps, Eastern timezone/DST, duplicates and
chronology before changing the active schedule. CPI report/recap/target logic and
the PCE release signal share the same retained schedule objects.

A successful refresh preserves verified past releases and replaces upcoming coverage
with the official parsed events. Rescheduling and removed future dates appear in
receipts. Empty, malformed, inaccessible or contradictory sources cannot overwrite
the last verified schedule. The report surfaces failures, verification age over seven
days, missing upcoming months, exhausted coverage and coverage ending within 14 days
(45 before 2026-11-14). The PCE refresh also merges BEA's next-year schedule
(`https://www.bea.gov/news/schedule/next-year`); a next-year failure alone is
recorded as `next_year_error` in the receipt and does not fail the refresh.
Unknown dates remain unknown. The no-fetch path loads retained state without network
requests or writes. Corrupt caches fall back to the checked seed with a warning.

The cache is `data/processed/inflation_release_calendar.json`; per-source receipts
are in `data/processed/inflation_calendar_receipts/`. Receipts contain attempt time,
source URL, response checksum, parsed events and changes, or a sanitized failure
reason. The daily workflow persists both with other generated state. The checked
seed is source-controlled and contains only independently verified dates.

Sources checked September 17, 2026:

- [BLS CPI schedule](https://www.bls.gov/schedule/news_release/cpi.htm).
- [BEA release schedule](https://www.bea.gov/news/schedule), matching exactly
  **Personal Income and Outlays**, excluding GDP/state PCE releases.

The PCE audit corrects August's release to September 30 and September's to October
29, 2026. It retains the verified November 25 and December 23 releases and removes
unverified historical/future dates from the former hard-coded dictionary. A January
release takes its year from the BEA schedule header, not the prior-year reference
month in the release title.

The isolated live-fetch check succeeded for BEA (four upcoming releases). **BLS
returned HTTP 403 from this environment**; the check retained all 13 verified CPI
releases and emitted the expected warning. This is an observed operational limitation,
not a successful CPI refresh claim. The deployed environment will retry daily and
keep reporting the failure until the official source is reachable. No alternative
or extrapolated schedule silently substitutes for it.

Evidence is under `results/backtest/inflation_calendar_refresh_v1/`. Nine tests cover
parsing, DST, year rollover, malformed input, independent source failure, retained
last-good state, request throttling, no-fetch behavior, rescheduling/removal receipts,
coverage warnings, corrupt cache recovery and shared consumer state. No deployment.

Validation: **898 tests passed**, with 29 existing warnings.
