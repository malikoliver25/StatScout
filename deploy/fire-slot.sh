#!/bin/bash
# Fire one StatScout workflow_dispatch run. Used by the launchd calendar slots.
# Self-contained for a bare env: HOME + PATH set here, token from gh config.
# Verifies a run was actually created (guards against silent 204-no-run).
LOG="$(cd "$(dirname "$0")/.." && pwd)/logs/slot-fire.log"
TS=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
export HOME="${HOME:-/Users/malikoliver}"
export PATH="/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin:$HOME/.local/bin"
if [ -z "$GH_TOKEN" ]; then
  GH_TOKEN=$(gh auth token 2>/dev/null) || GH_TOKEN=""
fi
if [ -z "$GH_TOKEN" ]; then
  echo "$TS NO TOKEN" >>"$LOG"; exit 4
fi
BEFORE=$(gh api "repos/malikoliver25/StatScout/actions/runs?per_page=1" --jq '.workflow_runs[0].id' 2>/dev/null)
gh workflow run 418967163 --repo malikoliver25/StatScout >>"$LOG" 2>&1 || { echo "$TS DISPATCH FAILED (exit $?)" >>"$LOG"; exit 1; }
sleep 5
AFTER=$(gh api "repos/malikoliver25/StatScout/actions/runs?per_page=1" --jq '.workflow_runs[0].id' 2>/dev/null)
if [ -n "$AFTER" ] && [ "$AFTER" != "$BEFORE" ]; then
  echo "$TS dispatched OK run=$AFTER" >>"$LOG"
else
  echo "$TS DISPATCHED BUT NO NEW RUN (before=$BEFORE after=$AFTER)" >>"$LOG"; exit 2
fi
