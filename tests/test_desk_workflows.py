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


def _sync_push(tmp_path, include_desk):
    """Run sync_private_data.sh push in a throwaway checkout against a local bare data repo."""
    import shutil
    import subprocess
    work = tmp_path / ("with" if include_desk else "without")
    (work / "scripts").mkdir(parents=True)
    for name in ("sync_private_data.sh", "private_data_paths.txt"):
        shutil.copy2(ROOT / "scripts" / name, work / "scripts" / name)
    for rel in ("data/desk/cpi/cpi-2026-11.json", "data/external/zori_synthetic.csv"):
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text("{}")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRIVATE_DATA_"))}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "PRIVATE_DATA_MESSAGE": "test"}
    if include_desk:
        env["PRIVATE_DATA_INCLUDE_DESK"] = "1"
    bare = work / "origin.git"
    subprocess.run(["git", "init", "--quiet", "--bare", str(bare)], check=True, env=env)
    subprocess.run(["git", "clone", "--quiet", str(bare), str(work / ".private-data")], check=True, env=env,
                   capture_output=True)
    subprocess.run(["bash", str(work / "scripts/sync_private_data.sh"), "push"], check=True, env=env,
                   capture_output=True, timeout=60)
    out = subprocess.run(["git", "-C", str(bare), "ls-tree", "-r", "--name-only", "HEAD"], check=True,
                         env=env, capture_output=True, text=True).stdout.split()
    return set(out)


def test_push_excludes_desk_records_unless_ci_opts_in(tmp_path):
    # A local push must never revert CI's desk records (a frozen preview cannot be rebuilt).
    assert _sync_push(tmp_path, include_desk=False) == {"data/external/zori_synthetic.csv"}
    assert _sync_push(tmp_path, include_desk=True) == {"data/external/zori_synthetic.csv",
                                                       "data/desk/cpi/cpi-2026-11.json"}


def test_desk_save_steps_opt_in_to_pushing_records():
    for name in JOBS:
        save = {s.get("name"): s for s in _steps(name)}["Save release desk records"]
        assert str(save["env"]["PRIVATE_DATA_INCLUDE_DESK"]) == "1", name
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        for job in _load(path.name)["jobs"].values():
            for step in job.get("steps", []):
                if "PRIVATE_DATA_INCLUDE_DESK" in str(step.get("env", {})):
                    assert step.get("name") == "Save release desk records", (path.name, step.get("name"))


def _fake_bin(tmp_path, *names):
    """A PATH dir whose ``names`` only log their arguments to ``calls.log``."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    for name in names:
        path = bindir / name
        path.write_text(f'#!/usr/bin/env bash\necho "{name} $*" >> "{log}"\n')
        path.chmod(0o755)
    return bindir, log


def _run_step(script, env, cwd):
    import subprocess
    return subprocess.run(["bash", "-e", "-c", script], env=env, cwd=cwd, capture_output=True, text=True,
                          timeout=60)


def test_desk_backfill_step_fails_without_a_bls_key(tmp_path):
    step = {s.get("name"): s for s in _steps("desk.yml")}["Build release desk"]
    bindir, log = _fake_bin(tmp_path, "python")
    base = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path)}
    res = _run_step(step["run"], base | {"BACKFILL": "6", "BLS_API_KEY": ""}, tmp_path)
    assert res.returncode != 0 and not log.exists()
    assert "BLS_API_KEY" in res.stdout + res.stderr
    res = _run_step(step["run"], base | {"BACKFILL": "6", "BLS_API_KEY": "k"}, tmp_path)
    assert res.returncode == 0 and log.read_text() == "python -m desk.build --backfill 6\n"
    log.unlink()
    res = _run_step(step["run"], base | {"BACKFILL": "0", "BLS_API_KEY": ""}, tmp_path)
    assert res.returncode == 0 and log.read_text() == "python -m desk.build --evening\n"


def test_deploy_script_skips_cleanly_without_a_site(tmp_path):
    import shutil
    (tmp_path / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts/deploy_desk.sh", tmp_path / "scripts/deploy_desk.sh")
    bindir, log = _fake_bin(tmp_path, "npx")
    res = _run_step(str(tmp_path / "scripts/deploy_desk.sh"),
                    {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path)}, tmp_path)
    assert res.returncode == 0 and "no desk site" in res.stdout and not log.exists()


def test_hf_refresh_scopes_tz_to_the_desk_steps():
    wf = _load("hf-refresh.yml")
    assert "TZ" not in wf["env"] and "env" not in wf["jobs"]["refresh"]
    for step in _steps("hf-refresh.yml"):
        name = step.get("name") or ""
        tz = (step.get("env") or {}).get("TZ")
        if "release desk" in name and "Load private data" not in name:
            assert tz == "America/New_York", name
        else:
            assert tz is None, name


def test_daily_saves_the_data_cache_before_the_desk_steps():
    names = [s.get("name") for s in _steps("daily.yml")]
    assert names.index("Save data cache") < names.index("Save release desk records") < names.index(
        "Deploy release desk")
