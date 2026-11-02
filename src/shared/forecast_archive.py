"""Immutable forecast receipts; only newly emitted forecasts are observed runs.

Metadata lives in git, while explicitly selected input/model snapshots live in
content-addressed cache and Release asset storage. This is an audit trail, not a claim
that a model used unrevised historical inputs. Never deserialize model blobs
from an untrusted archive.
"""
from __future__ import annotations

from datetime import datetime, timezone, date
import hashlib
import json
import os
import tempfile
import re
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

from shared.paths import ROOT, DATA_PROC

ARCHIVE_ROOT = ROOT / "forecast_archive"
BLOB_ROOT = DATA_PROC / "forecast_archive_blobs"


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _put_immutable(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete file atomically without ever replacing an old receipt.
    fd, temporary = tempfile.mkstemp(prefix=".archive-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Archive content collision: {path}")
    finally:
        os.unlink(temporary)


def snapshot_files(paths: dict[str, Path], *, blob_root: Path = BLOB_ROOT) -> dict:
    """Snapshot only caller-selected files; never traverse directories or env files."""
    result = {}
    for label, raw_path in sorted(paths.items()):
        path = Path(raw_path)
        if path.name.startswith(".env") or path.suffix not in {".csv", ".parquet", ".pkl", ".json", ".yaml", ".yml"}:
            raise ValueError(f"Unsupported snapshot file: {path.name}")
        if not path.is_file():
            result[label] = {"status": "missing", "filename": path.name}
            continue
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        _put_immutable(Path(blob_root) / digest[:2] / digest, data)
        result[label] = {"status": "captured", "filename": path.name,
                         "sha256": digest, "bytes": len(data)}
    return result


def code_identity(root: Path = ROOT) -> dict:
    """Include a source digest because local dirty experiments share a git SHA."""
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "src", "pyproject.toml", "constraints.txt"], cwd=root, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    digest = hashlib.sha256()
    selected = list((root / "src").rglob("*.py")) + list((root / "src").rglob("*.yaml"))
    selected += [root / "pyproject.toml", root / "constraints.txt"]
    for path in sorted(p for p in selected if p.is_file()):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return {"revision": revision, "dirty": dirty, "source_sha256": digest.hexdigest()}


def archive_signal(signal, *, snapshots: dict | None = None,
                   archive_root: Path = ARCHIVE_ROOT, emitted_at: datetime | None = None,
                   imported: bool = False, code: dict | None = None,
                   runtime: dict | None = None) -> dict:
    """Append a receipt. Backdated computation and imported signals are not prospective.

    ``emitted_at`` is injectable for deterministic tests; production callers must
    leave it unset. The actual emission timestamp remains distinct from run_date.
    A timestamp establishes availability, not whether a release had occurred:
    scorecard consumers must also enforce target publication timestamps.
    """
    payload = json.loads(signal.to_json()) if hasattr(signal, "to_json") else dict(signal)
    system = payload["system"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", system):
        raise ValueError("Invalid signal system")
    run_date = date.fromisoformat(payload["date"])
    now = emitted_at or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("emitted_at must be timezone-aware")
    now = now.astimezone(timezone.utc)
    provenance = "imported" if imported else (
        "observed_run" if now.astimezone(ZoneInfo("America/New_York")).date() == run_date else "restated")
    record = {"schema_version": "1.0", "system": system,
              "run_date": run_date.isoformat(), "target_period": payload["target_period"],
              "emitted_at": now.isoformat().replace("+00:00", "Z"),
              "provenance": provenance, "signal": payload,
              "code": code if code is not None else code_identity(),
              "snapshots": snapshots or {}, "runtime": runtime or {}}
    from shared.calibration_history import forecast_contract
    record['calibration_contract'] = forecast_contract(system, record['snapshots'], record['code'])
    record_id = hashlib.sha256(_json_bytes(record)).hexdigest()
    record["record_id"] = record_id
    _put_immutable(Path(archive_root) / "records" / system / run_date.isoformat() / f"{record_id}.json", _json_bytes(record))
    return record


def iter_records(archive_root: Path = ARCHIVE_ROOT, *, system: str | None = None):
    """Yield validated records in path order; same-day revisions stay distinct."""
    for path in sorted((Path(archive_root) / "records").glob("*/*/*.json")):
        record = json.loads(path.read_text())
        expected = record.pop("record_id")
        actual = hashlib.sha256(_json_bytes(record)).hexdigest()
        if expected != actual or path.stem != expected:
            raise ValueError(f"Invalid forecast receipt: {path}")
        record["record_id"] = expected
        if system is None or record["system"] == system:
            yield record
