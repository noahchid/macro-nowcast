# Making macro-nowcast public

**Done 2026-12-07.** Kept as a record. `cache-transfer.yml` was removed
after the cleanup below; recover it from git history if it is ever needed again.

A one-time runbook. The current private repo is renamed to
`macro-nowcast-history` and stays private. A new public `macro-nowcast` gets a
rewritten history:

- the third-party data listed in `scripts/private_data_paths.txt` is removed from every commit;
- the author email is replaced with the GitHub noreply address.

A new repo is needed because GitHub keeps a read-only `refs/pull/*` ref for each
of the 31 pull requests. Those refs would keep the old commits reachable in this
repo after a force-push, and only GitHub Support can delete them.

Third-party data and releases with raw inputs move to the private repo
`noahchid/macro-nowcast-data` (see "Private data repo" in `docs/OPERATIONS.md`).

Throughout: `OLD=noahchid/macro-nowcast` until step 4 renames it,
`DATA=noahchid/macro-nowcast-data`.

## 1. Code changes (PR `chore/public-release-prep`)

These went into the PR:
- the private data list, sync script and composite action;
- workflows pointed at the data repo;
- synthetic Nasdaq fixtures;
- README;
- removal of the legacy trading-signal script and local paths.

Merge it only after step 2, because `daily.yml` then needs `PRIVATE_DATA_TOKEN`.

## 2. Create the data repo and run production on it (still private)

```bash
gh repo create "$DATA" --private --description "Private third-party data for macro-nowcast"

# Seed it from the current checkout. The restricted files are still on disk,
# untracked; the Nasdaq captures come back from main.
for d in 2026-11-11 2026-11-13 2026-11-18; do
  git show "origin/main:tests/shared/fixtures/calendar/nasdaq_$d.json" > "tests/shared/fixtures/calendar/nasdaq_$d.json"
done
scripts/sync_private_data.sh push          # clones $DATA into .private-data/, copies, commits, pushes
rm tests/shared/fixtures/calendar/nasdaq_2026-1*.json

# Copy the releases. Asset names must stay the same.
mkdir -p /tmp/rel/archive /tmp/rel/brief
gh release download forecast-archive-2026 -R "$OLD" -D /tmp/rel/archive
gh release create forecast-archive-2026 -R "$DATA" --title "Forecast snapshot archive 2026" \
  --notes "Content-addressed forecast snapshot blobs (see forecast_archive/README.md)." /tmp/rel/archive/*
gh release download global-brief -R "$OLD" -D /tmp/rel/brief
gh release create global-brief -R "$DATA" --prerelease --latest=false --title "Global brief (rolling)" \
  --notes "Rolling global-dashboard brief for the daily email. Overwritten by global-brief.yml; do not edit." /tmp/rel/brief/*
```

Create the token at <https://github.com/settings/personal-access-tokens/new>:
- resource owner `noahchid`;
- repository access **Only select repositories → macro-nowcast-data**;
- permissions **Contents: Read and write**;
- the longest expiration offered. Note the expiry date in your calendar.

Then `gh secret set PRIVATE_DATA_TOKEN -R "$OLD"` and paste it.

Merge the PR. Then check:

- `gh workflow run daily.yml -R "$OLD" -f send_email=false` passes;
- the report lands in a `manual-report-<run>` release of `$DATA`;
- `gh workflow run manheim.yml -R "$OLD"` passes;
- the next scheduled daily email looks normal.

## 3. Rewrite the history (on a weekend: no weekday schedules run)

```bash
for w in daily hf-refresh weekly-labor refit manheim global-brief; do gh workflow disable "$w.yml" -R "$OLD"; done
gh workflow run cache-transfer.yml -R "$OLD" -f mode=export     # wait for it to pass

pip install git-filter-repo
git clone "https://github.com/$OLD.git" /tmp/rewrite && cd /tmp/rewrite
grep -v '^[[:space:]]*#' scripts/private_data_paths.txt | grep . | sed 's/^/glob:/' > /tmp/private-paths.txt
# The address being replaced comes from your git config, so it never appears in a file.
# --mailmap fixes author/committer fields; --replace-text scrubs it from file contents.
OLD_EMAIL="$(git config user.email)"
NOREPLY=149009012+noahchid@users.noreply.github.com
printf '%s\n' "Noah Chidester <$NOREPLY> <$OLD_EMAIL>" > /tmp/mailmap.txt
printf '%s\n' "$OLD_EMAIL==>$NOREPLY" > /tmp/replace.txt
git filter-repo --invert-paths --paths-from-file /tmp/private-paths.txt --mailmap /tmp/mailmap.txt --replace-text /tmp/replace.txt

# Forecast receipts and refit versions record old commit SHAs; keep the map.
cp .git/filter-repo/commit-map forecast_archive/history_rewrite_commit_map.txt
git add forecast_archive/history_rewrite_commit_map.txt
git commit -m "Record the commit map of the public-release history rewrite"
```

Verify before going further. Each check must print nothing, unless noted:

```bash
git log --all --format='%ae%n%ce' | sort -u | grep -v -e noreply -e '^actions@github.com$'
git log --all --name-only --format= | sort -u | grep -E 'manheim_.*xlsx|manheim_monthly|zori_|/(NASDAQCOM|BAMLC0A0CM|BAMLC0A4CBBB|CSUSHPISA|UMCSENT|VIXCLS)|calendar/nasdaq_'
git log --all -p | grep -i -F "$OLD_EMAIL"
git ls-files tests/shared/fixtures/calendar/synthetic_nasdaq | wc -l       # prints 3
PYTHONPATH=src python -m pytest tests -q                                   # passes, a few skips
```

## 4. Create the new repo (private until checked)

```bash
gh repo rename macro-nowcast-history -R "$OLD"      # OLD is now noahchid/macro-nowcast-history
gh repo create noahchid/macro-nowcast --private --description "Daily US macro nowcasts: labor, CPI inflation and GDP"
cd /tmp/rewrite && git remote add origin https://github.com/noahchid/macro-nowcast.git && git push -u origin main
```

Point your working checkout at the rewritten history and restore the private files:

```bash
cd ~/projects/macro-nowcast && git fetch origin && git checkout -B main origin/main
scripts/sync_private_data.sh pull   # git may delete files the old history tracked; this restores them
```

Secrets. `NEW=noahchid/macro-nowcast`.

```bash
gh secret set -f .env -R "$NEW"                       # FRED_API_KEY, EIA_API_KEY, BEA_API_KEY
for s in SMTP_USERNAME SMTP_PASSWORD EMAIL_TO BLS_CONTACT_EMAIL PRIVATE_DATA_TOKEN; do gh secret set "$s" -R "$NEW"; done
# New deploy key for macro-research. The old key's private half cannot be read back.
ssh-keygen -t ed25519 -N '' -C macro-nowcast-global-brief -f /tmp/mr_key
gh repo deploy-key add /tmp/mr_key.pub -R noahchid/macro-research --title "macro-nowcast global brief (public repo)"
gh secret set MACRO_RESEARCH_DEPLOY_KEY -R "$NEW" < /tmp/mr_key && rm /tmp/mr_key /tmp/mr_key.pub
```

Then check:

1. `gh workflow run cache-transfer.yml -R "$NEW" -f mode=import` passes.
2. `gh workflow run daily.yml -R "$NEW" -f send_email=false` passes.
3. Compare its `signals/` commit with the last one from the old repo.

## 5. Go public

In **Settings** of the new repo:
- **Actions → General**: set "Fork pull request workflows from outside collaborators"
  to **Require approval for all outside collaborators**. Without it, a fork's
  pull-request workflow could read the Actions cache.
- **Rules → Rulesets**: add a ruleset for `main` that blocks force pushes and
  deletion. Do not require pull requests: the daily run pushes to `main`.

Then:

```bash
gh repo edit "$NEW" --visibility public --accept-visibility-change-consequences
```

After the next scheduled daily run passes:
- `gh repo archive noahchid/macro-nowcast-history`;
- delete the old deploy key from `macro-research`;
- delete `.github/workflows/cache-transfer.yml` and the `cache-transfer` release in `$DATA`.
