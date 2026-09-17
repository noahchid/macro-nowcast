# Vintage cache contracts — item 23

Completed locally on 2026-09-16. This changes archive retrieval and validation;
it does not promote a forecasting model or establish improved forecast accuracy.

## Retrieval and consumers

GDP's paginated ALFRED client now lives in `shared.vintage`. The generic GDP,
Fed and labor outcome fetchers share pagination, recursive request splitting
when vintage limits are exceeded, explicit request bounds and sanitized transport
errors. Declared counts must stay stable, pages cannot end early or exceed the
count, and conflicting observation/release keys fail validation. See the
[FRED observations API contract](https://fred.stlouisfed.org/docs/api/fred/series_observations.html).

Normalization retains explicit missing-value release events. A withdrawal at a
later release stays missing in an as-of lookup or latest-revised outcome; it no
longer resurrects an older finite value. First-release labor labels retain their
existing first-finite-release definition. Payroll changes also respect missing
previous-month levels at the release cutoff.

Live Fed inputs, labor history, operational monitoring and the cadence, ensemble,
claims causal and claims selection research consumers now validate cache receipts.
GDP's existing stricter research validation remains in place. New labor replay
snapshot manifests embed retrieval receipts and snapshot the shared client code.
The immutable payroll blend replay still checks its original snapshot hashes;
that legacy research evidence has not been retrospectively certified.

## Receipt meaning and compatibility

New writes preserve request audit metadata, series identity, missing-value
preservation and a SHA-256 hash of the saved bytes. Custom fetchers without a
pagination audit remain unverified. Receipt identity/hash mismatches fail closed.
Requested ranges extending beyond receipt bounds are marked insufficient.
Caches without receipts remain readable offline, with explicit runtime warnings;
reading them does not manufacture receipts. Receipt status is attached to loaded
frames and included in labor outcome source provenance.

Validation precedes replacement. Individual files are replaced atomically, but
the data and manifest are not a single filesystem transaction: interruption
between replacements produces a detectable hash mismatch requiring repair.

“Verified” describes the recorded bounded retrieval and matching bytes. It does
not independently prove the publisher has every historical release, establish
current freshness, or recover events omitted from older caches. Dates do not
provide intraday publication ordering. Observation validity endpoints are no
longer treated as retrieval timestamps in labor outcome provenance.

## Read-only inventory and validation

Run `PYTHONPATH=src .venv/bin/python -m shared.vintage_audit` to regenerate
`results/backtest/vintage_contract_audit/inventory.json`.

The inventory covers four current GDP/Fed/claims cache directories: **71 files,
46 verified, 25 legacy unverified, zero invalid**. No source caches were refreshed
or overwritten. Unverified does not mean proven incomplete. Item 33 tracks staged
refresh and affected scorecard rebuilding; retention/storage stays under item 14.
Previously saved scorecards are unchanged and are not newly validated by this work.

The full suite passes **825 tests**. New regression coverage checks missing-event
round trips, withdrawal semantics, legacy labeling, hash/identity rejection,
failed-write preservation, bounded requests, overfull pages and sanitized errors.
Existing pagination tests cover splitting, multiple pages and changing/short counts.
Warnings include intentional legacy fixture warnings and existing dependency
warnings. No live-data refresh, production refit, deployment or email send occurred.
