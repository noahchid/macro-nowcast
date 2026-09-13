# Durable forecast snapshots (#14)

Implemented and tested locally; **deferred by user on 2026-09-13**.
No activation or deployment is planned now. Neither this
checkout nor GitHub repository configuration has a storage destination. The local
inventory on 2026-09-12 contained no forecast/operational receipts to backfill.
Production retention therefore still depends on its existing git receipts,
Actions cache and 90-day artifacts until a bucket is configured and an upload
and recovery check succeed.

## What is retained

The optional S3-compatible store retains immutable forecast receipts, operational
receipts, and their explicitly captured input/model/configuration blobs. Receipt
paths preserve system/date/identity. Blobs deduplicate by SHA-256. Receipts serve
as manifests and are published **after** every captured reference is verified in
remote storage. A partial upload can be retried; missing old files do not prevent
new receipts from being retained, but the overall run reports incomplete history.

Uploads use conditional create (`IfNoneMatch='*'`), verify existing objects, and
read back new objects byte for byte. A 412 race is verified; 409 conflicts retry
up to three times. Other errors propagate. See the official
[S3 conditional write contract](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/bucket/put_object.html).
There is no overwrite, delete, lifecycle-expiry, or bucket-creation operation.

This verifies **captured bytes**, not complete historical replay. A receipt's
originally missing inputs remain explicitly missing; `uncaptured_references`,
`receipts_without_snapshots`, `capture_status`, and `verification_scope` make that
limit visible even when `status` is `verified`. Missing historical calibrators,
execution schedules and uncaptured state remain #24. Hash verification proves
integrity against receipts; it does not establish authenticity of an untrusted
archive. Recovery never deserializes model pickle files.

## Configuration and daily behavior

Use an existing private bucket with no expiration rule for the archive prefix.
The application does not control external bucket lifecycle policies. Versioning
can provide additional protection against out-of-band changes.

Install `pip install -e ".[archive]" -c constraints.txt`. Set repository variables:

- `FORECAST_ARCHIVE_BUCKET`: destination bucket (empty disables workflow steps).
- `FORECAST_ARCHIVE_PREFIX`: default `macro-forecast-archive`; use a dedicated prefix.
- `FORECAST_ARCHIVE_ENDPOINT_URL`: empty for AWS S3; HTTPS service endpoint for a compatible store.
- `AWS_DEFAULT_REGION`: default `us-east-1`; use the provider's required region.

Set repository secrets `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`; these are
exposed only to archive steps. Credentials need GetObject/PutObject for that
prefix and ListBucket restricted to it for discovery and full recovery. No delete
permission is used. Local commands use the standard boto3 credential provider
chain and exported environment variables; the CLI does not load `.env` itself.
S3-compatible providers must support conditional writes; unsupported operations
fail visibly rather than falling back to overwrites. Provider compatibility has
not been live-tested against an account.

The daily workflow restores missing blobs referenced by local git receipts before
forecasting. Restoration never replaces current model/data files. A failed restore
is visible but does not suppress the forecast/email. After delivery, sync uploads
and verifies captured history; failure marks the workflow failed. The existing
90-day artifact and git commit steps still run. With no bucket, a workflow warning
explicitly identifies the retention gap.

Status JSON files in `data/processed/forecast_archive_{restore,sync}_status.json`
include action, UTC check time, verified counts and per-receipt failure types.
They accompany the fallback artifact. They describe that invocation only; the workflow clears cached status files
before attempting transfers so an old success cannot stand in for the current run. The operational
receipt therefore does not claim success for the later upload.

## Activation and recovery checks

After configuration and deployment, run sync on the checkout holding the original
snapshots (or exact files recovered from retained Actions artifacts):

```sh
python -m runner.archive_snapshots sync \
  --status-file results/reports/archive_sync.json
```

Check `status`, captured counts and missing-input counts. `empty` means no receipts
were found and is **not** a successful backfill. `incomplete` exits nonzero and
preserves successfully archived receipts. To verify independent recovery, use
empty isolated destinations, with the same bucket/prefix configuration:

```sh
python -m runner.archive_snapshots restore \
  --archive-root /tmp/macro-archive-recovery/receipts \
  --blob-root /tmp/macro-archive-recovery/blobs \
  --status-file /tmp/macro-archive-recovery/status.json
```

Full restore discovers remote receipts, checks receipt identity, checksum and
snapshot references, then restores matching blobs and receipts without replacing
differing local files. Daily `restore-missing` uses only local receipts, avoiding
remote history discovery. Corrupt local files produce failures; preserve them for
inspection and retry into an empty location. Never substitute a fresh revised
source download for a missing original snapshot.

Sync currently re-verifies every referenced object each run. Storage deduplicates,
but verification GET traffic grows with history. Incremental verification or a
scheduled full audit may be useful at scale; neither should rely on cache alone
as proof that objects still exist. No long-term cloud retention or cost measurement
has been performed yet.

## Local validation

Offline tests cover both receipt formats, exact round-trip recovery, duplicate
uploads, cache eviction, interrupted writes/retry, an unavailable old snapshot
alongside a new forecast, tampered receipts, corrupt local/remote blobs, path
escape, conditional races, pagination and permission failures. Real botocore
Stubber tests exercise the pinned SDK's conditional-put API without network
requests. Workflow tests verify ordering, configuration gates, credential scope,
and preservation of fallback artifacts when sync fails.

Validation on 2026-09-12: full suite **720 passed**, with 14 existing dependency
deprecation warnings. After adding final schema and cached-status checks, the
archive-focused suite passed **41 tests**, including both real SDK Stubber cases.
`pip check` found no broken requirements.
