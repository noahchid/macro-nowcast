"""Publish immutable receipts only after their exact snapshots are durable.

No model deserialization, source refresh, overwrite, deletion, or expiry occurs.
A receipt is its own manifest: remote receipts are published last, so interrupted
uploads leave harmless unreferenced blobs and can be retried.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

from shared.forecast_archive import ARCHIVE_ROOT, BLOB_ROOT, _json_bytes, _put_immutable

_HEX = r"[0-9a-f]{64}"
_RECORD = re.compile(rf"records/([a-zA-Z0-9_-]+)/(\d{{4}}-\d{{2}}-\d{{2}})/({_HEX})\.json")
_OPERATION = re.compile(rf"operations/(\d{{4}}-\d{{2}}-\d{{2}})/({_HEX})\.json")


def checked_path(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Archive path escapes destination")
    return path


def validate_receipt(key: str, data: bytes) -> dict:
    """Validate both receipt formats, their identities and all blob references."""
    record_match, operation_match = _RECORD.fullmatch(key), _OPERATION.fullmatch(key)
    if not record_match and not operation_match:
        raise ValueError("Invalid receipt path")
    record = json.loads(data)
    if not isinstance(record, dict) or not isinstance(record.get("snapshots"), dict):
        raise ValueError("Invalid receipt payload")
    if record_match:
        system, run_date, digest = record_match.groups()
        payload = dict(record)
        identity = payload.pop("record_id", None)
        valid = (identity == digest == hashlib.sha256(_json_bytes(payload)).hexdigest()
                 and record.get("system") == system
                 and record.get("schema_version") == "1.0"
                 and isinstance(record.get("signal"), dict)
                 and record["signal"].get("system") == system
                 and record["signal"].get("date") == run_date
                 and record.get("target_period") == record["signal"].get("target_period"))
    else:
        run_date, digest = operation_match.groups()
        valid = (hashlib.sha256(data).hexdigest() == digest
                 and record.get("schema") == "operational-monitor/1")
    date.fromisoformat(run_date)
    if not valid or record.get("run_date") != run_date:
        raise ValueError("Invalid receipt checksum or identity")
    for snapshot in record["snapshots"].values():
        if not isinstance(snapshot, dict):
            raise ValueError("Invalid snapshot reference")
        if snapshot.get("status") == "missing":
            continue
        if (snapshot.get("status") != "captured"
                or not re.fullmatch(_HEX, snapshot.get("sha256", ""))
                or type(snapshot.get("bytes")) is not int or snapshot["bytes"] < 0):
            raise ValueError("Invalid snapshot reference")
    return record


def receipt_paths(root: Path):
    return sorted([*(root / "records").glob("*/*/*.json"),
                   *(root / "operations").glob("*/*.json")])


def references(record: dict):
    for snapshot in record.get("snapshots", {}).values():
        if snapshot["status"] == "captured":
            yield snapshot


def verify_blob(data: bytes | None, snapshot: dict) -> bytes:
    if (data is None or len(data) != snapshot["bytes"]
            or hashlib.sha256(data).hexdigest() != snapshot["sha256"]):
        raise ValueError("Missing or corrupt snapshot " + snapshot["sha256"])
    return data


def transfer(store, action: str, *, archive_root: Path = ARCHIVE_ROOT,
             blob_root: Path = BLOB_ROOT) -> dict:
    """Sync all available history; restore missing blobs or a complete archive.

    Failures are isolated per receipt so unavailable old blobs cannot prevent
    newly captured forecasts from being retained. Incomplete history is explicit.
    Restore never replaces a differing local file, even if it is corrupt.
    """
    if action not in {"sync", "restore-missing", "restore"}:
        raise ValueError("Unknown archive action")
    archive_root, blob_root = Path(archive_root), Path(blob_root)
    status = {"schema": "forecast-retention/1", "action": action,
              "checked_at": datetime.now(timezone.utc).isoformat(),
              "receipts_verified": 0, "blobs_verified": 0,
              "uncaptured_references": 0, "receipts_without_snapshots": 0,
              "verification_scope": "captured snapshots only; complete model replay is not established",
              "failures": []}
    verified = set()
    if action == "restore":
        keys = sorted(set(store.keys("records/") + store.keys("operations/")))
    else:
        keys = [p.relative_to(archive_root).as_posix() for p in receipt_paths(archive_root)]
    for key in keys:
        try:
            # Validate the key before reading either source or destination.
            if not (_RECORD.fullmatch(key) or _OPERATION.fullmatch(key)):
                raise ValueError("Invalid receipt path")
            receipt_path = checked_path(archive_root, key)
            data = store.get(key) if action == "restore" else receipt_path.read_bytes()
            if data is None:
                raise ValueError("Missing remote receipt")
            record = validate_receipt(key, data)
            status["receipts_without_snapshots"] += not bool(record["snapshots"])
            status["uncaptured_references"] += sum(
                s["status"] == "missing" for s in record.get("snapshots", {}).values())
            for snapshot in references(record):
                digest = snapshot["sha256"]
                identity = (digest, snapshot["bytes"])
                if identity in verified:
                    continue
                relative = f"{digest[:2]}/{digest}"
                path = checked_path(blob_root, relative)
                remote_key = f"blobs/{relative}"
                if action == "sync":
                    # A cache eviction can be recovered from an earlier durable copy.
                    blob = verify_blob(path.read_bytes() if path.exists()
                                       else store.get(remote_key), snapshot)
                    store.put(remote_key, blob)
                else:
                    if path.exists():
                        verify_blob(path.read_bytes(), snapshot)
                    else:
                        blob = verify_blob(store.get(remote_key), snapshot)
                        _put_immutable(path, blob)
                verified.add(identity)
            if action == "sync":
                store.put(key, data)
            elif action == "restore":
                _put_immutable(receipt_path, data)
            status["receipts_verified"] += 1
        except Exception as exc:
            # Do not persist provider error strings (may contain signed URLs).
            status["failures"].append({"receipt": key, "error_type": type(exc).__name__})
    status["capture_status"] = ("missing_recorded_inputs" if status["uncaptured_references"]
                                or status["receipts_without_snapshots"] else "no_recorded_missing_inputs")
    status["blobs_verified"] = len(verified)
    status["status"] = "incomplete" if status["failures"] else ("verified" if keys else "empty")
    return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["sync", "restore-missing", "restore"])
    parser.add_argument("--archive-root", type=Path, default=ARCHIVE_ROOT)
    parser.add_argument("--blob-root", type=Path, default=BLOB_ROOT)
    parser.add_argument("--status-file", type=Path, required=True)
    args = parser.parse_args(argv)
    bucket = os.environ.get("FORECAST_ARCHIVE_BUCKET", "").strip()
    status = {"schema": "forecast-retention/1", "action": args.action,
              "checked_at": datetime.now(timezone.utc).isoformat()}
    try:
        if not bucket:
            raise ValueError("FORECAST_ARCHIVE_BUCKET is required")
        from shared.archive_storage import S3Store
        store = S3Store(bucket, prefix=os.environ.get("FORECAST_ARCHIVE_PREFIX") or "macro-forecast-archive",
                        endpoint_url=os.environ.get("FORECAST_ARCHIVE_ENDPOINT_URL") or None)
        status = transfer(store, args.action, archive_root=args.archive_root, blob_root=args.blob_root)
    except Exception as exc:
        status.update(status="error" if bucket else "unconfigured", error_type=type(exc).__name__)
    args.status_file.parent.mkdir(parents=True, exist_ok=True)
    args.status_file.write_text(json.dumps(status, sort_keys=True, indent=2) + "\n")
    print(json.dumps(status, sort_keys=True))
    return 0 if status["status"] in {"verified", "empty"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
