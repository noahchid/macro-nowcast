# Forecast receipts

GDP and model-based labor daily runs append receipts beneath
`records/<system>/<run_date>/<sha256>.json`. Existing receipts are never replaced;
reruns preserve separate versions. The receipt holds the original signal, actual
UTC emission time, run date, target, code revision/source digest, runtime options,
and hashes of explicitly selected model, input, configuration and calibration files.
No environment files or directory trees are captured.

`observed_run` means emission occurred on the signal's date in America/New_York.
It does **not** establish that emission preceded a target's release. Scorecards
must compare actual emission time with actual publication time. Backdated runs
are `restated`; imported old signals are `imported`, even if their date happens
to equal today's date. Neither is prospective historical forecast evidence.
Historical revised-data replay cannot reconstruct a forecast actually issued then.

Snapshot bytes are content-addressed under ignored
`data/processed/forecast_archive_blobs/<hash-prefix>/<sha256>`. They persist in the
Actions data cache and are uploaded with receipts as per-run artifacts with a
90-day retention request. Git retains small receipts permanently. Cache eviction
and artifact expiry can eventually remove snapshot bytes; permanent external
blob storage remains necessary for indefinite exact replay. Hashes and receipts
remain auditable even if corresponding blobs have expired. Source code is
identified by git revision plus digest, but uncommitted source is not archived.

Read receipts with `shared.forecast_archive.iter_records()`, which verifies
content hashes. Never deserialize pickle snapshots from an untrusted archive.
