from datetime import datetime, timezone
import hashlib
import json

import pytest

from runner.archive_snapshots import main, transfer, validate_receipt
from shared.forecast_archive import archive_signal, snapshot_files


class Store:
    def __init__(self):
        self.objects = {}
        self.fail_key = None

    def get(self, key):
        return self.objects.get(key)

    def put(self, key, data):
        if key == self.fail_key:
            raise OSError("interrupted upload")
        if key in self.objects and self.objects[key] != data:
            raise ValueError("collision")
        self.objects[key] = data

    def keys(self, prefix):
        return [k for k in self.objects if k.startswith(prefix)]


def archive(tmp_path, value=1):
    receipts, blobs = tmp_path / "receipts", tmp_path / "blobs"
    source = tmp_path / "input.csv"
    source.write_text(f"date,value\n2026-08-01,{value}\n")
    snapshots = snapshot_files({"input": source, "missing": tmp_path / "absent.csv"}, blob_root=blobs)
    archive_signal({"system": "gdp", "date": "2026-09-11", "target_period": "2026Q3",
                    "point_estimate": value}, archive_root=receipts, snapshots=snapshots,
                   code={}, emitted_at=datetime(2026, 9, 11, 15, tzinfo=timezone.utc))
    operations = {"schema": "operational-monitor/1", "run_date": "2026-09-11", "snapshots": snapshots}
    data = json.dumps(operations, sort_keys=True, indent=2).encode()
    path = receipts / "operations" / "2026-09-11" / (hashlib.sha256(data).hexdigest() + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return receipts, blobs


def test_roundtrip_including_operations_and_idempotent_sync(tmp_path):
    receipts, blobs = archive(tmp_path)
    store = Store()
    result = transfer(store, "sync", archive_root=receipts, blob_root=blobs)
    assert result["status"] == "verified"
    assert result["receipts_verified"] == 2
    assert result["blobs_verified"] == 1
    assert result["uncaptured_references"] == 2
    assert result["capture_status"] == "missing_recorded_inputs"
    assert "complete model replay is not established" in result["verification_scope"]
    assert len(store.objects) == 3
    assert transfer(store, "sync", archive_root=receipts, blob_root=blobs)["status"] == "verified"
    restored, restored_blobs = tmp_path / "restored", tmp_path / "restored_blobs"
    assert transfer(store, "restore", archive_root=restored, blob_root=restored_blobs)["status"] == "verified"
    for path in receipts.rglob("*.json"):
        assert path.read_bytes() == (restored / path.relative_to(receipts)).read_bytes()
    for path in blobs.glob("*/*"):
        assert path.read_bytes() == (restored_blobs / path.relative_to(blobs)).read_bytes()


def test_partial_upload_no_receipt_published_and_retry(tmp_path):
    receipts, blobs = archive(tmp_path)
    store = Store()
    blob = next(blobs.glob("*/*"))
    store.fail_key = "blobs/" + blob.relative_to(blobs).as_posix()
    assert transfer(store, "sync", archive_root=receipts, blob_root=blobs)["status"] == "incomplete"
    assert store.objects == {}
    store.fail_key = None
    assert transfer(store, "sync", archive_root=receipts, blob_root=blobs)["status"] == "verified"


def test_cache_eviction_restore_and_sync_using_existing_remote_blob(tmp_path):
    receipts, blobs = archive(tmp_path)
    store = Store()
    transfer(store, "sync", archive_root=receipts, blob_root=blobs)
    blob = next(blobs.glob("*/*"))
    original = blob.read_bytes()
    blob.unlink()
    assert transfer(store, "sync", archive_root=receipts, blob_root=blobs)["status"] == "verified"
    assert not blob.exists()
    assert transfer(store, "restore-missing", archive_root=receipts, blob_root=blobs)["status"] == "verified"
    assert blob.read_bytes() == original


def test_missing_old_blob_does_not_block_new_forecast(tmp_path):
    receipts, blobs = archive(tmp_path)
    next(blobs.glob("*/*")).unlink()
    archive(tmp_path, value=2)
    store = Store()
    result = transfer(store, "sync", archive_root=receipts, blob_root=blobs)
    assert result["status"] == "incomplete"
    assert result["receipts_verified"] == 2
    assert len(result["failures"]) == 2
    assert len(store.objects) == 3


@pytest.mark.parametrize("action", ["sync", "restore", "restore-missing"])
def test_corrupt_blob_never_overwritten(tmp_path, action):
    receipts, blobs = archive(tmp_path)
    store = Store()
    transfer(store, "sync", archive_root=receipts, blob_root=blobs)
    blob = next(blobs.glob("*/*"))
    blob.write_bytes(b"corrupt")
    assert transfer(store, action, archive_root=receipts, blob_root=blobs)["status"] == "incomplete"
    assert blob.read_bytes() == b"corrupt"


def test_bad_remote_blob_not_restored_or_receipt_published(tmp_path):
    receipts, blobs = archive(tmp_path)
    store = Store()
    transfer(store, "sync", archive_root=receipts, blob_root=blobs)
    key = next(k for k in store.objects if k.startswith("blobs/"))
    store.objects[key] = b"tampered"
    destination = tmp_path / "recovery"
    result = transfer(store, "restore", archive_root=destination, blob_root=tmp_path / "recovery_blobs")
    assert result["status"] == "incomplete"
    assert not list(destination.rglob("*.json"))


def test_tampered_receipt_not_uploaded(tmp_path):
    receipts, blobs = archive(tmp_path)
    path = next(receipts.glob("records/*/*/*.json"))
    data = json.loads(path.read_bytes())
    data["signal"]["point_estimate"] = 99
    path.write_text(json.dumps(data))
    store = Store()
    result = transfer(store, "sync", archive_root=receipts, blob_root=blobs)
    assert result["status"] == "incomplete"
    assert not any(k.startswith("records/") for k in store.objects)


def test_path_and_symlink_escape_rejected(tmp_path):
    receipts, blobs = archive(tmp_path)
    path = next(receipts.glob("records/*/*/*.json"))
    with pytest.raises(ValueError, match="path"):
        validate_receipt("records/../../secret.json", path.read_bytes())
    store = Store()
    transfer(store, "sync", archive_root=receipts, blob_root=blobs)
    outside = tmp_path / "outside"
    outside.mkdir()
    recovery = tmp_path / "recovery"
    recovery.mkdir()
    (recovery / "records").symlink_to(outside, target_is_directory=True)
    result = transfer(store, "restore", archive_root=recovery, blob_root=tmp_path / "new_blobs")
    assert result["status"] == "incomplete"
    assert not list(outside.iterdir())


def test_cli_unconfigured_is_explicit_and_nonzero(tmp_path, monkeypatch):
    monkeypatch.delenv("FORECAST_ARCHIVE_BUCKET", raising=False)
    path = tmp_path / "status.json"
    assert main(["sync", "--status-file", str(path)]) == 1
    assert json.loads(path.read_text())["status"] == "unconfigured"


@pytest.mark.parametrize("snapshots", [None, [], {"bad": "not metadata"}])
def test_self_consistent_checksum_does_not_accept_malformed_schema(snapshots):
    data = json.dumps({"schema": "operational-monitor/1", "run_date": "2026-09-11",
                       "snapshots": snapshots}).encode()
    key = "operations/2026-09-11/" + hashlib.sha256(data).hexdigest() + ".json"
    with pytest.raises(ValueError):
        validate_receipt(key, data)
