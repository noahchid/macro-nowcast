"""Third-party data must never be tracked in this (public) repo.

scripts/private_data_paths.txt lists it; the files live in the private data repo
and scripts/sync_private_data.sh copies them into place.
"""
import fnmatch
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATHS_FILE = ROOT / 'scripts' / 'private_data_paths.txt'


def _patterns():
    lines = (line.strip() for line in PATHS_FILE.read_text().splitlines())
    return [line for line in lines if line and not line.startswith('#')]


def _git(*args):
    try:
        return subprocess.run(['git', *args], cwd=ROOT, check=True, text=True,
                              capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('not a git checkout')


def test_no_private_data_is_tracked():
    tracked = _git('ls-files', '--', *[f':(glob){p}' for p in _patterns()]).split()
    assert tracked == [], f'third-party data is tracked: {tracked}'


def test_private_data_paths_are_ignored():
    probes = ['data/external/manheim_2099_01.xlsx', 'data/external/zori_2099_01.csv',
              'results/backtest/gdp_vintages/input_cache/NASDAQCOM.csv', '.private-data/x',
              'tests/shared/fixtures/calendar/nasdaq_2099-01-01.json', 'data/desk/cpi/cpi-2099-01.json']
    ignored = _git('check-ignore', '--no-index', *probes).split()
    assert ignored == probes


def test_tracked_files_survive_the_history_rewrite():
    # The one-time rewrite (git filter-repo --path-glob) uses fnmatch, where `*`
    # also matches `/`. No tracked file may match, or the rewrite would drop it.
    tracked = _git('ls-files').split()
    doomed = [f for f in tracked if any(fnmatch.fnmatchcase(f, p) for p in _patterns())]
    assert doomed == []
    assert any(f.startswith('tests/shared/fixtures/calendar/synthetic_nasdaq/') for f in tracked)


@pytest.mark.parametrize('name,job', [('daily', 'nowcast'), ('refit', 'refit'), ('manheim', 'refresh')])
def test_production_loads_private_data_strictly(name, job):
    # A missing token must fail the run, not silently drop Manheim from the refit.
    import yaml
    steps = yaml.safe_load((ROOT/'.github'/'workflows'/f'{name}.yml').read_text())['jobs'][job]['steps']
    uses = [s.get('uses', '') for s in steps]
    load = steps[uses.index('./.github/actions/private-data')]
    assert 'if' not in load and not load.get('continue-on-error', False)
    assert load['with']['token'] == '${{ secrets.PRIVATE_DATA_TOKEN }}'
    assert uses.index('./.github/actions/private-data') == 1   # right after checkout
