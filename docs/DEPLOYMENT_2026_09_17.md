# September 17 nowcaster deployment batch

The user authorized this production push after backlog item 25.

- Prior production code/history: `8548bb8329e79a09311366ba95577f54d973fe50`.
- Prior production cache: `macro-data-35259305226-1` (cache ID 7816664141).
- Initial integrated release: `134c977ccffe6d0d16feb888ef60c78fddc88dd2`.
- Deployment fixes: `a0362f8`; integrated production revision `bbe3161`.
- Local validation after fixes: 842 tests passed, 29 existing dependency/legacy-cache warnings.
- Production daily records were merged before each push; research-only replacement
  models remain unpromoted. Durable external storage (#14) remains optional and
  unconfigured; existing cache and workflow-artifact retention remain in use.

## Issues found by deployment checks

The initial forced refit completed but lacked `gdp_quarterly_advance.csv`, causing
GDP to silently use the existing equal-weight fallback. GDP refits now fetch and
validate first-release outcomes before fitting and save the outcome table
atomically. Offline refits require an existing valid outcome table. First-finite
outcome selection now retains its own release date rather than combining a later
value with an earlier missing event's date.

The first email-disabled daily check failed in inflation commentary because
source-date metadata was treated as a numeric news value. News decomposition
now excludes `_source_date` columns; a regression test exercises the actual
Timestamp case. No email was sent during either validation attempt.

## Verification runs

- [Initial CI](https://github.com/noahchid/macro-nowcast/actions/runs/35283663320): passed.
- [Initial refit](https://github.com/noahchid/macro-nowcast/actions/runs/35283671710): completed with the missing-outcome weighting fallback described above.
- [Initial smoke test](https://github.com/noahchid/macro-nowcast/actions/runs/35283884344): failed; email disabled; failure corrected above.
- [Corrected CI](https://github.com/noahchid/macro-nowcast/actions/runs/35284281132): passed.
- [Corrected refit](https://github.com/noahchid/macro-nowcast/actions/runs/35284281018): passed; 86 dated first-release GDP outcomes validated; ensemble weights rebuilt (bridge 0.22, factor 0.28, Kalman 0.50).

- [Corrected email-disabled smoke test](https://github.com/noahchid/macro-nowcast/actions/runs/35284963915): passed. All systems completed; fitted-artifact and finite-signal validation passed; email send skipped; report and archive artifacts uploaded.

The final operational report has no system errors, model-check failures or
source-health notices, and its latest-snapshot archive status is `ok`. The email
HTML references the generated 1344×496 Fed gauge PNG correctly. The Fed market
benchmark is withheld because its settlements predate the latest decision;
fresh post-decision quotes and the rate baseline are still required. This is
an intentional stale-data guard, not a deployment failure. Calibration history
has no matured observed errors yet; it will accumulate as outcomes arrive.

The successful smoke run committed current signals and receipts as `1fcab37`.

Rollback requires compatible code **and** fitted models. Restoring only an old
code revision while retaining a newer cache does not establish compatibility.
The cache key above records the pre-batch checkpoint; cache retention is not a
long-term storage guarantee.
