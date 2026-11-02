"""Snapshot blobs reach Release assets once, retry after failure, and restore safely."""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from runner.archive_release import main, publish, restore
from shared.forecast_archive import archive_signal, snapshot_files


class FakeGH:
    """Filesystem stand-in for the `gh release` commands; upload never clobbers."""

    def __init__(self, root, fail_upload=False):
        self.root = Path(root)
        self.fail_upload = fail_upload
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        assert args[0] == "release"
        action = args[1]
        if action == "view":
            if not (self.root / args[2]).is_dir():
                raise subprocess.CalledProcessError(1, "gh")
            return ""
        if action == "create":
            (self.root / args[2]).mkdir(parents=True)
            return ""
        if action == "upload":
            if self.fail_upload:
                raise subprocess.CalledProcessError(1, "gh")
            target = self.root / args[2] / Path(args[3]).name
            assert not target.exists(), "upload would clobber an existing asset"
            shutil.copy(args[3], target)
            return ""
        if action == "list":
            tags = sorted(p.name for p in self.root.iterdir()) if self.root.exists() else []
            return json.dumps([{"tagName": tag, "name": tag, "isDraft": False} for tag in tags])
        if action == "download":
            destination = Path(args[args.index("--dir") + 1])
            destination.mkdir(parents=True, exist_ok=True)
            for asset in (self.root / args[2]).glob("*.tar.gz"):
                shutil.copy(asset, destination / asset.name)
            return ""
        raise AssertionError(f"Unexpected gh call: {args}")

    def assets(self, tag):
        return sorted(p.name for p in (self.root / tag).iterdir())

    def members(self, tag, asset):
        with tarfile.open(self.root / tag / asset) as tar:
            return sorted(tar.getnames())


def put(root, data):
    digest = hashlib.sha256(data).hexdigest()
    path = Path(root) / digest[:2] / digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return digest


def member(digest):
    return f"blobs/{digest[:2]}/{digest}"


def publish_one(tmp_path, gh, label="run-1", tag="forecast-archive-2026"):
    return publish(tmp_path / "blobs", tmp_path / "manifest.txt", label=label, tag=tag, gh=gh)


def receipts_for(tmp_path, content="date,value\n2026-08-01,1\n"):
    """A real receipt and its blob, leaving the blob in tmp_path/blobs."""
    source = tmp_path / "input.csv"
    source.write_text(content)
    snapshots = snapshot_files({"input": source}, blob_root=tmp_path / "blobs")
    archive_signal({"system": "gdp", "date": "2026-09-11", "target_period": "2026Q3",
                    "point_estimate": 1}, archive_root=tmp_path / "receipts", snapshots=snapshots,
                   code={}, emitted_at=datetime(2026, 9, 11, 15, tzinfo=timezone.utc))
    return snapshots["input"]["sha256"]


def test_publish_uploads_only_blobs_absent_from_manifest(tmp_path):
    known = put(tmp_path / "blobs", b"already archived")
    new = put(tmp_path / "blobs", b"written by any workflow")
    (tmp_path / "manifest.txt").write_text(known + "\n")
    gh = FakeGH(tmp_path / "releases")

    status = publish_one(tmp_path, gh)

    assert status["status"] == "published" and status["blobs"] == 1
    assert gh.members("forecast-archive-2026", "blobs-run-1.tar.gz") == [member(new)]
    assert (tmp_path / "manifest.txt").read_text().split() == sorted([known, new])


def test_failed_upload_keeps_blobs_pending_for_the_next_run(tmp_path):
    digest = put(tmp_path / "blobs", b"model bytes")

    failed = publish_one(tmp_path, FakeGH(tmp_path / "releases", fail_upload=True))

    assert failed["status"] == "error"
    assert not (tmp_path / "manifest.txt").exists()
    gh = FakeGH(tmp_path / "releases")
    assert publish_one(tmp_path, gh, label="run-2")["status"] == "published"
    assert gh.members("forecast-archive-2026", "blobs-run-2.tar.gz") == [member(digest)]


def test_corrupt_blob_is_withheld_and_reported_while_good_blobs_publish(tmp_path):
    good = put(tmp_path / "blobs", b"good")
    bad = put(tmp_path / "blobs", b"original")
    (tmp_path / "blobs" / bad[:2] / bad).write_bytes(b"bit rot")
    gh = FakeGH(tmp_path / "releases")

    status = publish_one(tmp_path, gh)

    assert status["status"] == "incomplete" and status["corrupt"] == [bad]
    assert gh.members("forecast-archive-2026", "blobs-run-1.tar.gz") == [member(good)]
    assert (tmp_path / "manifest.txt").read_text().split() == [good]


def test_nothing_pending_makes_no_release_calls(tmp_path):
    digest = put(tmp_path / "blobs", b"archived")
    (tmp_path / "manifest.txt").write_text(digest + "\n")
    # An interrupted snapshot write leaves a temp file that is not a blob.
    (tmp_path / "blobs" / digest[:2] / ".archive-abc123").write_bytes(b"partial")
    gh = FakeGH(tmp_path / "releases")

    status = publish_one(tmp_path, gh)

    assert status["status"] == "up_to_date" and gh.calls == []


def test_existing_release_is_reused(tmp_path):
    gh = FakeGH(tmp_path / "releases")
    put(tmp_path / "blobs", b"first")
    publish_one(tmp_path, gh, label="run-1")
    put(tmp_path / "blobs", b"second")
    publish_one(tmp_path, gh, label="run-2")

    assert gh.assets("forecast-archive-2026") == ["blobs-run-1.tar.gz", "blobs-run-2.tar.gz"]
    assert sum(call[1] == "create" for call in gh.calls) == 1


def test_restore_recovers_exact_bytes_across_years_and_ignores_other_releases(tmp_path):
    digest = receipts_for(tmp_path)
    other = put(tmp_path / "blobs", b"from a later year")
    gh = FakeGH(tmp_path / "releases")
    (tmp_path / "blobs" / other[:2] / other).unlink()
    publish_one(tmp_path, gh, tag="forecast-archive-2026")
    shutil.rmtree(tmp_path / "blobs")
    put(tmp_path / "blobs", b"from a later year")
    publish_one(tmp_path, gh, label="run-2", tag="forecast-archive-2027")
    (tmp_path / "releases" / "v1.0").mkdir()
    (tmp_path / "releases" / "v1.0" / "unrelated.tar.gz").write_bytes(b"not a tar")
    destination = tmp_path / "restored"

    status = restore(destination, archive_root=tmp_path / "receipts", gh=gh,
                     work_dir=tmp_path / "work")

    assert status["status"] == "verified" and status["rejected"] == []
    assert status["blobs_available"] == 2 and status["referenced"] == 1
    assert (destination / digest[:2] / digest).read_text() == "date,value\n2026-08-01,1\n"
    assert (destination / other[:2] / other).read_bytes() == b"from a later year"


def test_restore_names_referenced_blobs_that_were_never_archived(tmp_path):
    digest = receipts_for(tmp_path)
    shutil.rmtree(tmp_path / "blobs")
    gh = FakeGH(tmp_path / "releases")
    (tmp_path / "releases").mkdir()

    status = restore(tmp_path / "restored", archive_root=tmp_path / "receipts", gh=gh,
                     work_dir=tmp_path / "work")

    assert status["status"] == "incomplete"
    assert status["missing"] == [{"sha256": digest, "bytes": 24, "run_dates": ["2026-09-11"],
                                  "labels": ["input"]}]


def write_asset(tmp_path, members):
    folder = tmp_path / "releases" / "forecast-archive-2026"
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(folder / "blobs-x.tar.gz", "w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_restore_rejects_traversal_and_mismatched_members_but_keeps_good_ones(tmp_path):
    good = hashlib.sha256(b"good").hexdigest()
    liar = hashlib.sha256(b"claimed").hexdigest()
    write_asset(tmp_path, [("../../escaped", b"evil"), (member(liar), b"actual"), (member(good), b"good")])
    (tmp_path / "receipts").mkdir()
    destination = tmp_path / "restored"

    status = restore(destination, archive_root=tmp_path / "receipts",
                     gh=FakeGH(tmp_path / "releases"), work_dir=tmp_path / "work")

    assert status["status"] == "incomplete" and len(status["rejected"]) == 2
    assert (destination / good[:2] / good).read_bytes() == b"good"
    assert not (destination / liar[:2] / liar).exists()
    assert not list(tmp_path.rglob("escaped"))


def test_restore_never_replaces_a_differing_local_file(tmp_path):
    digest = hashlib.sha256(b"archived").hexdigest()
    write_asset(tmp_path, [(member(digest), b"archived")])
    (tmp_path / "receipts").mkdir()
    existing = tmp_path / "restored" / digest[:2] / digest
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"local corruption")

    status = restore(tmp_path / "restored", archive_root=tmp_path / "receipts",
                     gh=FakeGH(tmp_path / "releases"), work_dir=tmp_path / "work")

    assert status["status"] == "incomplete"
    assert existing.read_bytes() == b"local corruption"


def test_publish_cli_exit_code_and_status_reflect_upload_failure(tmp_path):
    put(tmp_path / "blobs", b"bytes")
    argv = ["publish", "--blob-root", str(tmp_path / "blobs"), "--manifest", str(tmp_path / "manifest.txt"),
            "--label", "run-1", "--status-file", str(tmp_path / "status.json")]

    assert main(argv, gh=FakeGH(tmp_path / "releases", fail_upload=True)) == 1
    assert json.loads((tmp_path / "status.json").read_text())["status"] == "error"

    assert main(argv, gh=FakeGH(tmp_path / "releases")) == 0
    year = datetime.now(timezone.utc).year
    assert (tmp_path / "releases" / f"forecast-archive-{year}" / "blobs-run-1.tar.gz").is_file()
