"""Durable retention failures must not suppress reports or fallback persistence."""
from pathlib import Path
import tomllib
import yaml

ROOT=Path(__file__).resolve().parents[1]


def workflow():
    return yaml.safe_load((ROOT/'.github/workflows/daily.yml').read_text())


def steps():
    return workflow()['jobs']['nowcast']['steps']


def named(name):
    return next(s for s in steps() if s.get('name')==name)


def test_optional_restore_occurs_after_install_before_seed_without_full_restore():
    seq=steps();names=[s.get('name') for s in seq]
    install=named('Install optional archive dependencies')
    restore=named('Restore missing forecast archive blobs')
    assert names.index('Install dependencies')<names.index(install['name'])<names.index(restore['name'])<names.index('Seed monthly data on cold cache')
    assert '[archive]' in install['run'] and '-c constraints.txt' in install['run']
    for step in [install,restore]:
        assert "vars.FORECAST_ARCHIVE_BUCKET != ''" in step['if']
        assert step['continue-on-error'] is True
    assert restore['run']=='python -m runner.archive_snapshots restore-missing --status-file data/processed/forecast_archive_restore_status.json'
    assert not any('archive_snapshots restore ' in s.get('run','') for s in seq)


def test_sync_failure_marks_job_after_email_but_fallbacks_still_run():
    names=[s.get('name') for s in steps()]
    sync=named('Sync durable forecast archive')
    assert names.index('Send combined email')<names.index(sync['name'])<names.index('Upload forecast archive snapshots')<names.index('Commit signals and nowcast history')
    assert 'always()' in sync['if'] and "vars.FORECAST_ARCHIVE_BUCKET != ''" in sync['if']
    assert not sync.get('continue-on-error',False)
    assert sync['run']=='python -m runner.archive_snapshots sync --status-file data/processed/forecast_archive_sync_status.json'
    for name in ['Upload forecast archive snapshots','Upload manual-run report for validation','Commit signals and nowcast history']:
        assert 'always()' in named(name)['if']
    # Artifacts carry only this run's new blobs and transfer statuses; git holds the rest.
    artifact=named('Upload forecast archive snapshots')['with']
    assert artifact['path']=='${{ runner.temp }}/archive-delta/' and artifact['retention-days']==30
    stage=named('Stage new archive blobs')
    assert 'always()' in stage['if'] and 'comm -13' in stage['run'] and 'blobs_before.txt' in stage['run']
    for status in ['restore','sync']:
        assert 'forecast_archive_${status}_status.json' in stage['run']
    names=[s.get('name') for s in steps()]
    assert names.index('Record existing archive blobs')<names.index('Run unified daily nowcast')<names.index(stage['name'])<names.index('Upload forecast archive snapshots')


def test_aws_credentials_are_scoped_only_to_archive_operations():
    config=workflow();allowed={'Restore missing forecast archive blobs','Sync durable forecast archive'}
    assert not any(k.startswith('AWS_') for k in config.get('env',{}))
    assert not any(k.startswith('AWS_') for k in config['jobs']['nowcast'].get('env',{}))
    for step in steps():
        env=step.get('env',{})
        if step.get('name') in allowed:
            for key in ['AWS_ACCESS_KEY_ID','AWS_SECRET_ACCESS_KEY']:
                assert env[key]=='${{ secrets.'+key+' }}'
            assert env['FORECAST_ARCHIVE_BUCKET']=='${{ vars.FORECAST_ARCHIVE_BUCKET }}'
            assert "'macro-forecast-archive'" in env['FORECAST_ARCHIVE_PREFIX']
            assert "'us-east-1'" in env['AWS_DEFAULT_REGION']
        else:
            assert not any(k.startswith('AWS_') for k in env)
            assert 'secrets.AWS_' not in yaml.safe_dump(step)


def test_disabled_archive_is_logged_quietly_and_sdk_remains_optional():
    # #14 is deferred: the status is logged on every run but not raised as a warning annotation.
    warning=named('Warn when durable forecast archive is unconfigured')
    assert "vars.FORECAST_ARCHIVE_BUCKET == ''" in warning['if']
    assert '::warning::' not in warning['run'] and 'not configured' in warning['run']
    project=tomllib.loads((ROOT/'pyproject.toml').read_text())['project']
    assert project['optional-dependencies']['archive']==['boto3>=1.37.32,<2']
    assert not any('boto3' in dependency for dependency in project['dependencies'])
    assert 'boto3==1.37.32' in (ROOT/'constraints.txt').read_text().splitlines()


def test_cached_transfer_status_is_cleared_before_new_archive_work():
    names=[s.get('name') for s in steps()]
    clear=named('Clear cached archive transfer status')
    assert names.index('Install dependencies')<names.index(clear['name'])<names.index('Warn when durable forecast archive is unconfigured')
    assert 'if' not in clear
    for action in ['restore','sync']:
        assert f'data/processed/forecast_archive_{action}_status.json' in clear['run']


def test_every_cache_writer_prunes_superseded_caches():
    import yaml
    for name in ('daily','hf-refresh','weekly-labor','refit'):
        config=yaml.safe_load((ROOT/f'.github/workflows/{name}.yml').read_text())
        assert config['permissions']['actions']=='write'
        job=list(config['jobs'].values())[0]['steps']
        prune=next(s for s in job if s.get('name')=='Prune superseded data caches')
        assert "--key macro-data-" in prune['run'] and "'.[3:][].id'" in prune['run']
        cache=next(i for i,s in enumerate(job) if 'actions/cache' in str(s.get('uses','')))
        assert job.index(prune)==cache+1      # prune only after this run restored its cache


def test_artifact_uploads_can_never_fail_the_run():
    # A failed job skips actions/cache's post-step save (October 2026 quota incident).
    for name in ('Upload forecast archive snapshots','Upload manual-run report for validation'):
        assert named(name).get('continue-on-error') is True
