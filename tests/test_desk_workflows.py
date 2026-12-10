"""Release desk CI: private records, no artifact upload, gated deploy."""
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "daily.yml": "nowcast",
    "desk.yml": "desk",
}


def _load(name):
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text())


def test_no_workflow_uploads_the_desk_site():
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        text = path.read_text()
        assert not ("upload-artifact" in text and "desk" in text), path.name


def test_desk_workflow_shape():
    wf = _load("desk.yml")
    assert wf["concurrency"]["group"] == "macro-production-write"
    assert wf["concurrency"]["cancel-in-progress"] is False
    assert wf["permissions"] == {"contents": "read"}
    assert "backfill" in wf[True]["workflow_dispatch"]["inputs"]


def test_save_and_deploy_steps_in_both_workflows():
    for name, job in FILES.items():
        steps = _load(name)["jobs"][job]["steps"]
        by = {s.get("name"): s for s in steps}
        save = by["Save release desk records"]
        assert save["continue-on-error"] is True
        assert "sync_private_data.sh push" in save["run"]
        deploy = by["Deploy release desk"]
        assert deploy["continue-on-error"] is True
        assert "env.CLOUDFLARE_API_TOKEN != ''" in deploy["if"]
        assert deploy["run"] == "scripts/deploy_desk.sh"
        names = [s.get("name") for s in steps]
        assert names.index(save["name"]) < names.index(deploy["name"])


def test_deploy_script_pinned_and_executable():
    path = ROOT / "scripts/deploy_desk.sh"
    assert os.access(path, os.X_OK)
    text = path.read_text()
    assert "wrangler@3.114.17" in text and "--project-name release-desk" in text
