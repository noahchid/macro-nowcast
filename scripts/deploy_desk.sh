#!/usr/bin/env bash
# Deploy results/desk_site to Cloudflare Pages, retrying Cloudflare's transient
# "Unknown internal error". Needs CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ ! -d results/desk_site ]; then
  echo "no desk site"
  exit 0
fi
for attempt in 1 2 3; do
  npx --yes wrangler@3.114.17 pages deploy results/desk_site --project-name release-desk --branch main && exit 0
  echo "deploy attempt $attempt failed" >&2
  [ "$attempt" -lt 3 ] && sleep $((attempt * 20))
done
exit 1
