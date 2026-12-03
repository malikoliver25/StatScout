#!/bin/bash
# Fire one StatScout workflow_dispatch run. Used by the launchd calendar slots.
# Self-contained for a bare env: HOME + PATH set here, token from gh config.
# Verifies a run was actually created (guards against silent 204-no-run).
# Usage: fire-slot.sh [uncap]   — "uncap" passes the one-shot pace override
# for a manual full-slate run (input is per-run, never persisted).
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
# 2026-12-03: single-fire guard. flock makes a duplicate invocation within the same slot exit
# immediately. The active-run check only counts runs created in the last 60 min (a wedged run
# older than that must not suppress today's slots forever) and every skip is pushed to Telegram
# so a missed slot is visible, not silent.
LOCK="$(cd "$(dirname "$0")/.." && pwd)/logs/.slot-fire.lock"
# 2026-12-03: launchd only sets HOME/PATH, so pull Telegram creds from the repo .env (secrets stay out of the plist)
if [ -z "${TELEGRAM_BOT_TOKEN:-}" ] || [ -z "${TELEGRAM_CHAT_ID:-}" ]; then
  _ENVF="$(cd "$(dirname "$0")/.." && pwd)/.env"
  [ -f "$_ENVF" ] && eval "$(grep -E '^(TELEGRAM_BOT_TOKEN|TELEGRAM_CHAT_ID)=' "$_ENVF" | sed -E 's/[[:space:]]+#.*$//; s/^/export /')"
fi
# exec replaces the process, so its || branch never runs — check writability first
touch "$LOCK" 2>/dev/null || { echo "$TS cannot open lockfile $LOCK" >>"$LOG"; exit 3; }
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "$TS SKIP: another slot invocation holds the lock" >>"$LOG"
  [ -n "${TELEGRAM_BOT_TOKEN:-}" ] && [ -n "${TELEGRAM_CHAT_ID:-}" ] && curl -sS -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" -d chat_id="$TELEGRAM_CHAT_ID" -d text="StatScout slot skipped: duplicate invocation at $TS" >/dev/null 2>&1
  exit 0
fi
ACTIVE=$(CUTOFF=$(date -u -v-60M +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -d '-60 minutes' +%Y-%m-%dT%H:%M:%SZ); for _s in pending in_progress; do gh api "repos/malikoliver25/StatScout/actions/runs?per_page=10&status=$_s" 2>/dev/null; done | jq -s --arg cutoff "$CUTOFF" 'add | [.workflow_runs[] | select(.name=="daily" and .created_at >= $cutoff) | .id] | length' 2>/dev/null)
if [ "${ACTIVE:-0}" -gt 0 ] && [ "$1" != "uncap" ]; then
  echo "$TS SKIP: a daily run is already active/queued ($ACTIVE)" >>"$LOG"
  [ -n "${TELEGRAM_BOT_TOKEN:-}" ] && [ -n "${TELEGRAM_CHAT_ID:-}" ] && curl -sS -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" -d chat_id="$TELEGRAM_CHAT_ID" -d text="StatScout slot skipped at $TS: a daily run is already active/queued ($ACTIVE)" >/dev/null 2>&1
  exit 0
fi
BODY='{"ref":"main"}'
if [ "$1" = "uncap" ]; then
  BODY='{"ref":"main","inputs":{"pace_override":"1"}}'
fi
BEFORE=$(gh api "repos/malikoliver25/StatScout/actions/runs?per_page=1" --jq '.workflow_runs[0].id' 2>/dev/null)
HTTP=$(curl -sS -o /dev/null -w "%{http_code}" -X POST \
     -H "Authorization: Bearer $GH_TOKEN" \
     -H "Accept: application/vnd.github+json" \
     -H "X-GitHub-Api-Version: 2026-03-10" \
     -d "$BODY" \
     "https://api.github.com/repos/malikoliver25/StatScout/actions/workflows/418967163/dispatches")
echo "$TS dispatch http=$HTTP body=$BODY" >>"$LOG"
if [ "$HTTP" != "204" ] && [ "$HTTP" != "200" ]; then
  echo "$TS DISPATCH FAILED http=$HTTP" >>"$LOG"; exit 1
fi
sleep 5
AFTER=$(gh api "repos/malikoliver25/StatScout/actions/runs?per_page=1" --jq '.workflow_runs[0].id' 2>/dev/null)
if [ -n "$AFTER" ] && [ "$AFTER" != "$BEFORE" ]; then
  echo "$TS dispatched OK run=$AFTER${1:+ mode=$1}" >>"$LOG"
else
  echo "$TS DISPATCHED BUT NO NEW RUN (before=$BEFORE after=$AFTER)" >>"$LOG"; exit 2
fi
