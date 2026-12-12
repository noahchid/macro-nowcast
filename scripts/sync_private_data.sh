#!/usr/bin/env bash
# Copy third-party data between the private data repo and this checkout.
#
#   scripts/sync_private_data.sh pull   # data repo -> working tree (default)
#   scripts/sync_private_data.sh push   # working tree -> data repo, commit, push
#
# The data repo (PRIVATE_DATA_REPO, default noahchid/macro-nowcast-data) mirrors
# this repo's paths for every glob in scripts/private_data_paths.txt. It is cloned
# into .private-data/ (gitignored) unless that folder already exists, e.g. from an
# actions/checkout step. Without access to the data repo the models still run,
# with less information: inflation's used-vehicle item loses its Manheim input
# and falls back to AR(1), and the backtests that need the copyrighted FRED
# caches refetch them from ALFRED (needs FRED_API_KEY) or skip. Production
# workflows check the data repo out strictly, so they fail instead of degrading.
#
# push leaves the release desk records (data/desk/) out unless
# PRIVATE_DATA_INCLUDE_DESK=1, which only CI's desk save steps set: CI is their
# only writer, and a local copy pushed later would revert CI's records (a frozen
# preview cannot be rebuilt). Delete or fix a record in the data repo itself.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${PRIVATE_DATA_REPO:-noahchid/macro-nowcast-data}"
DEST="$ROOT/.private-data"
PATHS_FILE="$ROOT/scripts/private_data_paths.txt"
ACTION="${1:-pull}"

patterns() { grep -v '^[[:space:]]*#' "$PATHS_FILE" | grep -v '^[[:space:]]*$'; }

push_patterns() {
  if [ "${PRIVATE_DATA_INCLUDE_DESK:-}" = "1" ]; then
    patterns
  else
    patterns | grep -v '^data/desk/' || true
  fi
}

ensure_clone() {
  if [ -d "$DEST/.git" ]; then
    # A clone of a still-empty data repo has no upstream yet: nothing to pull.
    if git -C "$DEST" rev-parse --verify --quiet '@{u}' >/dev/null; then
      git -C "$DEST" pull --quiet --ff-only
    fi
  elif command -v gh >/dev/null 2>&1; then
    gh repo clone "$REPO" "$DEST" -- --quiet
  else
    git clone --quiet "https://github.com/$REPO.git" "$DEST"
  fi
}

# Copy every file matching the path globs (from function $3) from $1 to $2, keeping relative paths.
copy_matches() {
  local from="$1" to="$2" list="$3" count=0 pattern file
  shopt -s nullglob
  while IFS= read -r pattern; do
    for file in "$from"/$pattern; do
      [ -f "$file" ] || continue
      local rel="${file#"$from"/}"
      mkdir -p "$to/$(dirname "$rel")"
      cp -p "$file" "$to/$rel"
      count=$((count + 1))
    done
  done < <("$list")
  shopt -u nullglob
  echo "$count"
}

case "$ACTION" in
  pull)
    ensure_clone
    n=$(copy_matches "$DEST" "$ROOT" patterns)
    echo "Copied $n private data files from $REPO into the working tree."
    ;;
  push)
    ensure_clone
    n=$(copy_matches "$ROOT" "$DEST" push_patterns)
    git -C "$DEST" add -A
    if git -C "$DEST" diff --cached --quiet; then
      echo "Private data unchanged ($n files checked)."
      exit 0
    fi
    # Your own git identity locally; the Actions bot on runners, which have none.
    ident=()
    if ! git -C "$DEST" config user.email >/dev/null; then
      ident=(-c "user.name=github-actions[bot]" -c "user.email=github-actions[bot]@users.noreply.github.com")
    fi
    git -C "$DEST" ${ident[@]+"${ident[@]}"} commit --quiet -m "${PRIVATE_DATA_MESSAGE:-data: sync from macro-nowcast $(date -u +%Y-%m-%d)}"
    branch="$(git -C "$DEST" branch --show-current)"
    for attempt in 1 2 3; do
      if git -C "$DEST" push --quiet -u origin "$branch"; then
        echo "Pushed private data changes to $REPO."
        exit 0
      fi
      git -C "$DEST" pull --quiet --rebase origin "$branch" || true
      sleep 5
    done
    echo "Could not push private data changes to $REPO after retries." >&2
    exit 1
    ;;
  *)
    echo "usage: $0 [pull|push]" >&2
    exit 2
    ;;
esac
