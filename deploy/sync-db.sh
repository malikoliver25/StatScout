#!/bin/bash
# Pull the latest StatScout ledger from GitHub Actions artifacts into the local checkout.
# The `run` job uploads every run's VACUUM INTO backup as `statscout-db-backup-<run_id>`
# (plus a fixed-name `statscout-db-latest-artifact` once that workflow change is deployed).
# Usage: deploy/sync-db.sh   (run after scheduled slots, or anytime)
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="malikoliver25/StatScout"
ART_PREFIX="statscout-db"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# find the newest live DB artifact (fixed-name first if present, else per-run backup names)
ID=$(gh api "repos/$REPO/actions/artifacts?per_page=30" --jq \
  '[.artifacts[] | select((.name == "statscout-db-latest-artifact" or (.name | startswith("statscout-db-backup-"))) and .expired == false)] | sort_by(.created_at) | reverse | .[0].id')
if [ -z "$ID" ] || [ "$ID" = "null" ]; then
  echo "no live DB artifact found — run a workflow once first" >&2; exit 1
fi
echo "downloading artifact $ID"
curl -sL -H "Authorization: Bearer $(gh auth token)" -H "Accept: application/vnd.github+json" \
  "https://api.github.com/repos/$REPO/actions/artifacts/$ID/zip" -o "$TMP/a.zip"
unzip -o -q "$TMP/a.zip" -d "$TMP"
DB=$(ls "$TMP"/statscout-backup-*.db | head -1)
# sanity: compare newest pick timestamp, not raw count — pruning can shrink the remote table
NEW_TS=$(sqlite3 "$DB" "SELECT COALESCE(MAX(ts),0) FROM picks" 2>/dev/null || echo 0)
LOCAL_TS=$(sqlite3 statscout.db "SELECT COALESCE(MAX(ts),0) FROM picks" 2>/dev/null || echo 0)
echo "remote last pick ts=$NEW_TS local last pick ts=$LOCAL_TS"
if awk "BEGIN{exit !($NEW_TS <= $LOCAL_TS)}"; then
  echo "remote artifact is not newer than local — keeping local copy" >&2; exit 0
fi
cp "$DB" statscout.db
rm -f statscout.db-wal statscout.db-shm
echo "synced -> statscout.db (last pick $(sqlite3 statscout.db "SELECT datetime(MAX(ts),'unixepoch') FROM picks"))"
