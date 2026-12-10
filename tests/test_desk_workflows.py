"""Release desk CI: private records, no artifact upload, gated deploy."""
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
JOBS = {"daily.yml": "nowcast", "desk.yml": "desk", "hf-refresh.yml": "refresh"}
EVENING = "github.event.schedule == '30 22 * * 1-5'"


def _load(name):
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text())


def _steps(name):
    return _load(name)["jobs"][JOBS[name]]["steps"]


def test_no_workflow_uploads_the_desk_site():
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        text = path.read_text()
        assert not ("upload-artifact" in text and "desk" in text), path.name


def test_desk_workflow_is_manual_only_with_cache_restore():
    wf = _load("desk.yml")
    assert "schedule" not in wf[True]
    assert "backfill" in wf[True]["workflow_dispatch"]["inputs"]
    assert wf["concurrency"]["group"] == "macro-production-write"
    assert wf["concurrency"]["cancel-in-progress"] is False
    assert wf["permissions"] == {"contents": "read"}
    steps = _steps("desk.yml")
    names = [s.get("name") for s in steps]
    restore = next(s for s in steps if s.get("name") == "Restore data cache")
    assert restore["uses"].startswith("actions/cache/restore@")
    assert restore["with"]["path"] == "data/processed"
    assert restore["with"]["restore-keys"] == "macro-data-"
    assert not any("cache/save" in s.get("uses", "") for s in steps)
    assert names.index("Restore data cache") < names.index("Build release desk")


def test_hf_refresh_evening_gating():
    steps = _steps("hf-refresh.yml")
    by = {s.get("name"): s for s in steps}
    for name in ["Build release desk (evening)", "Save release desk records", "Deploy release desk"]:
        assert EVENING in by[name]["if"]
        assert by[name]["continue-on-error"] is True
    assert EVENING in by["Load private data (desk evening run)"]["if"]
    assert any(s.get("uses", "").startswith("actions/cache@") for s in steps)  # saves at job end
    for name in ["Build release desk (evening)", "Save release desk records", "Deploy release desk"]:
        assert "steps.private.outcome == 'success'" in by[name]["if"]
    assert by["Load private data (desk evening run)"]["id"] == "private"
    assert _load("hf-refresh.yml")["jobs"]["refresh"]["timeout-minutes"] >= 20
    assert "desk.build --evening" in by["Build release desk (evening)"]["run"]
    assert "'30 22 * * 1-5'" in str(_load("hf-refresh.yml")[True]["schedule"])


def test_save_and_deploy_steps_and_token_scope():
    for name in JOBS:
        wf = _load(name)
        steps = _steps(name)
        by = {s.get("name"): s for s in steps}
        save = by["Save release desk records"]
        assert save["continue-on-error"] is True
        assert "sync_private_data.sh push" in save["run"]
        deploy = by["Deploy release desk"]
        assert deploy["continue-on-error"] is True
        assert "env.HAS_CF_TOKEN == 'true'" in deploy["if"]
        assert deploy["run"] == "scripts/deploy_desk.sh"
        assert "CLOUDFLARE_API_TOKEN" in deploy["env"]
        # The token appears only in the deploy step's env, never at workflow/job level.
        assert "CLOUDFLARE_API_TOKEN" not in wf["env"]
        assert "env" not in wf["jobs"][JOBS[name]]
        others = [s for s in steps if s is not deploy]
        assert not any("CLOUDFLARE_API_TOKEN" in str(s.get("env", {})) for s in others)
        names = [s.get("name") for s in steps]
        assert by["Load private third-party data" if name != "hf-refresh.yml" else "Load private data (desk evening run)"]["id"] == "private"
        for step in (save, deploy):
            assert "steps.private.outcome == 'success'" in step["if"]
            assert step["timeout-minutes"] == 5
        assert names.index(save["name"]) < names.index(deploy["name"])


def test_deploy_script_pinned_and_executable():
    path = ROOT / "scripts/deploy_desk.sh"
    assert os.access(path, os.X_OK)
    text = path.read_text()
    assert "wrangler@3.114.17" in text and "--project-name release-desk" in text
