"""Keep forecast snapshot blobs permanently in GitHub Release assets.

A committed manifest lists every blob already uploaded, so each run publishes
whatever the local store holds beyond it: blobs from any workflow are picked up,
and a failed upload is retried by the next run. Assets are never replaced or
deleted here. Restore checks each blob's hash and never deserializes model files.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

from runner.archive_snapshots import receipt_paths, validate_receipt
from shared.forecast_archive import ARCHIVE_ROOT, BLOB_ROOT, _put_immutable

MANIFEST = ARCHIVE_ROOT / "release_blobs.txt"
TAG_PREFIX = "forecast-archive-"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_MEMBER = re.compile(r"blobs/([0-9a-f]{2})/([0-9a-f]{64})")


def run_gh(*args):
    return subprocess.run(["gh", *args], check=True, text=True, stdout=subprocess.PIPE).stdout


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(manifest: Path) -> set[str]:
    return set(manifest.read_text().split()) if manifest.exists() else set()


def _write_manifest(manifest: Path, digests: set[str]):
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_name(manifest.name + ".tmp")
    temporary.write_text("".join(f"{digest}\n" for digest in sorted(digests)))
    os.replace(temporary, manifest)


def _anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def publish(blob_root, manifest=MANIFEST, *, label: str, tag: str, gh=run_gh) -> dict:
    """Upload blobs not yet in the manifest, recording them only after success."""
    blob_root, manifest = Path(blob_root), Path(manifest)
    status = {"schema": "forecast-release/1", "action": "publish", "tag": tag,
              "checked_at": datetime.now(timezone.utc).isoformat(), "blobs": 0, "corrupt": []}
    try:
        known = _read_manifest(manifest)
        pending = {}
        for path in sorted(blob_root.glob("*/*")):
            if _DIGEST.fullmatch(path.name) and path.name not in known and path.is_file():
                if _sha256(path) == path.name:
                    pending[path.name] = path
                else:
                    status["corrupt"].append(path.name)
        if pending:
            with tempfile.TemporaryDirectory() as folder:
                bundle = Path(folder) / f"blobs-{label}.tar.gz"
                with tarfile.open(bundle, "w:gz") as tar:
                    for digest, path in pending.items():
                        tar.add(path, arcname=f"blobs/{digest[:2]}/{digest}", filter=_anonymous)
                try:
                    gh("release", "view", tag)
                except subprocess.CalledProcessError:
                    gh("release", "create", tag, "--title", "Forecast snapshot archive " + tag[len(TAG_PREFIX):],
                       "--notes", "Immutable forecast snapshot blobs. See docs/OPERATIONS.md.", "--latest=false")
                gh("release", "upload", tag, str(bundle))
            _write_manifest(manifest, known | set(pending))
            status["blobs"] = len(pending)
            status["bytes"] = sum(path.stat().st_size for path in pending.values())
        status["status"] = ("incomplete" if status["corrupt"]
                            else "published" if pending else "up_to_date")
    except (subprocess.CalledProcessError, OSError, tarfile.TarError) as exc:
        status.update(status="error", error_type=type(exc).__name__)
    return status


def _extract(asset: Path, destination: Path, status: dict, available: set[str]):
    try:
        with tarfile.open(asset) as tar:
            for info in tar:
                match = _MEMBER.fullmatch(info.name)
                if not (info.isfile() and match and match[2].startswith(match[1])):
                    status["rejected"].append({"asset": asset.name, "member": info.name, "reason": "invalid_member"})
                    continue
                data = tar.extractfile(info).read()
                if hashlib.sha256(data).hexdigest() != match[2]:
                    status["rejected"].append({"asset": asset.name, "member": info.name, "reason": "hash_mismatch"})
                    continue
                try:
                    _put_immutable(destination / match[1] / match[2], data)
                except ValueError:
                    status["rejected"].append({"asset": asset.name, "member": info.name, "reason": "local_file_differs"})
                    continue
                available.add(match[2])
    except tarfile.TarError:
        status["rejected"].append({"asset": asset.name, "member": None, "reason": "unreadable_asset"})


def _missing_references(archive_root: Path, destination: Path, status: dict) -> list[dict]:
    references = {}
    for path in receipt_paths(archive_root):
        key = path.relative_to(archive_root).as_posix()
        try:
            record = validate_receipt(key, path.read_bytes())
        except ValueError:
            status["invalid_receipts"].append(key)
            continue
        for label, snapshot in record["snapshots"].items():
            if snapshot["status"] != "captured":
                continue
            entry = references.setdefault(snapshot["sha256"], {
                "sha256": snapshot["sha256"], "bytes": snapshot["bytes"], "run_dates": set(), "labels": set()})
            entry["run_dates"].add(record["run_date"])
            entry["labels"].add(label)
    status["referenced"] = len(references)
    missing = []
    for digest, entry in sorted(references.items()):
        path = destination / digest[:2] / digest
        if not path.is_file() or _sha256(path) != digest:
            missing.append({**entry, "run_dates": sorted(entry["run_dates"]), "labels": sorted(entry["labels"])})
    return missing


def restore(destination=BLOB_ROOT, *, archive_root=ARCHIVE_ROOT, gh=run_gh, work_dir=None) -> dict:
    """Download every archive release, restore verified blobs, audit against receipts."""
    destination, archive_root = Path(destination), Path(archive_root)
    status = {"schema": "forecast-release/1", "action": "restore",
              "checked_at": datetime.now(timezone.utc).isoformat(), "assets": 0,
              "rejected": [], "invalid_receipts": []}
    try:
        tags = [release["tagName"] for release in
                json.loads(gh("release", "list", "--limit", "1000", "--json", "tagName"))]
        available: set[str] = set()
        if work_dir:
            Path(work_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work_dir) as folder:
            for tag in sorted(t for t in tags if t.startswith(TAG_PREFIX)):
                gh("release", "download", tag, "--dir", folder, "--pattern", "*.tar.gz")
            for asset in sorted(Path(folder).glob("*.tar.gz")):
                status["assets"] += 1
                _extract(asset, destination, status, available)
        status["blobs_available"] = len(available)
        status["missing"] = _missing_references(archive_root, destination, status)
        status["status"] = ("incomplete" if status["rejected"] or status["missing"]
                            or status["invalid_receipts"] else "verified")
    except (subprocess.CalledProcessError, OSError, ValueError) as exc:
        status.update(status="error", error_type=type(exc).__name__)
    return status


def main(argv=None, gh=run_gh) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    publisher = commands.add_parser("publish")
    publisher.add_argument("--blob-root", type=Path, default=BLOB_ROOT)
    publisher.add_argument("--manifest", type=Path, default=MANIFEST)
    publisher.add_argument("--label", required=True)
    publisher.add_argument("--tag")
    publisher.add_argument("--status-file", type=Path)
    restorer = commands.add_parser("restore")
    restorer.add_argument("--dest", type=Path, default=BLOB_ROOT)
    restorer.add_argument("--archive-root", type=Path, default=ARCHIVE_ROOT)
    restorer.add_argument("--status-file", type=Path)
    args = parser.parse_args(argv)
    if args.action == "publish":
        tag = args.tag or f"{TAG_PREFIX}{datetime.now(timezone.utc).year}"
        status = publish(args.blob_root, args.manifest, label=args.label, tag=tag, gh=gh)
    else:
        status = restore(args.dest, archive_root=args.archive_root, gh=gh)
    if args.status_file:
        args.status_file.parent.mkdir(parents=True, exist_ok=True)
        args.status_file.write_text(json.dumps(status, sort_keys=True, indent=2) + "\n")
    print(json.dumps(status, sort_keys=True))
    return 0 if status["status"] in {"published", "up_to_date", "verified"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
