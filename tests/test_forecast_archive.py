from datetime import datetime, timezone
import json

import pytest

from shared.forecast_archive import archive_signal, iter_records, snapshot_files


def signal(value=2.0):
    return {"system": "gdp", "date": "2026-09-11", "target_period": "2026Q3",
            "point_estimate": value, "ci_lower": 0.0, "ci_upper": 4.0}


def test_versions_are_immutable_and_identical_receipts_deduplicate(tmp_path):
    args = dict(archive_root=tmp_path, emitted_at=datetime(2026, 9, 11, 15, tzinfo=timezone.utc), code={})
    first = archive_signal(signal(), **args)
    assert archive_signal(signal(), **args) == first
    revised = archive_signal(signal(3.0), **args)
    assert revised["record_id"] != first["record_id"]
    assert len(list(iter_records(tmp_path))) == 2
    assert len(list(iter_records(tmp_path, system="nfp"))) == 0
    assert first["provenance"] == "observed_run"


def test_provenance_uses_eastern_emission_date_and_imports_never_prospective(tmp_path):
    args = dict(archive_root=tmp_path, code={})
    # Sept 12 UTC is still Sept 11 Eastern.
    now = datetime(2026, 9, 12, 1, tzinfo=timezone.utc)
    assert archive_signal(signal(), emitted_at=now, **args)["provenance"] == "observed_run"
    assert archive_signal(signal(), emitted_at=now, imported=True, **args)["provenance"] == "imported"
    assert archive_signal(signal(), emitted_at=datetime(2026, 9, 12, 15, tzinfo=timezone.utc), **args)["provenance"] == "restated"
    with pytest.raises(ValueError, match="timezone"):
        archive_signal(signal(), emitted_at=datetime(2026, 9, 11), **args)


def test_snapshots_deduplicate_and_preserve_old_content(tmp_path):
    source = tmp_path / "source.csv"
    blobs = tmp_path / "blobs"
    source.write_text("date,value\n2026-08-01,1\n")
    first = snapshot_files({"monthly": source}, blob_root=blobs)["monthly"]
    assert snapshot_files({"monthly": source}, blob_root=blobs)["monthly"] == first
    source.write_text("date,value\n2026-08-01,2\n")
    second = snapshot_files({"monthly": source}, blob_root=blobs)["monthly"]
    assert first["sha256"] != second["sha256"]
    assert (blobs / first["sha256"][:2] / first["sha256"]).read_text().endswith(",1\n")
    missing = snapshot_files({"missing": tmp_path / "absent.csv"}, blob_root=blobs)
    assert missing["missing"]["status"] == "missing"


def test_no_env_or_directory_snapshots(tmp_path):
    for name in (".env", ".env.json", "secrets.txt", "directory"):
        with pytest.raises(ValueError, match="Unsupported"):
            snapshot_files({"private": tmp_path / name}, blob_root=tmp_path / "blobs")


def test_tampered_receipt_rejected(tmp_path):
    archive_signal(signal(), archive_root=tmp_path, code={})
    path = next(tmp_path.glob("records/*/*/*.json"))
    data = json.loads(path.read_text())
    data["signal"]["point_estimate"] = 99
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid forecast receipt"):
        list(iter_records(tmp_path))


def test_system_cannot_escape_archive_path(tmp_path):
    payload = signal()
    payload["system"] = "../../private"
    with pytest.raises(ValueError, match="Invalid signal system"):
        archive_signal(payload, archive_root=tmp_path)
