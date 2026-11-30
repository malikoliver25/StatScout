#!/bin/bash
# Fire one StatScout workflow_dispatch run. Used by the local cron slots.
# Logs to logs/slot-fire.log; failures are visible there (cron itself logs nothing).
LOG="$(cd "$(dirname "$0")/.." && pwd)/logs/slot-fire.log"
TS=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
if gh workflow run 418967163 --repo malikoliver25/StatScout >>"$LOG" 2>&1; then
  echo "$TS dispatched OK" >>"$LOG"
else
  echo "$TS DISPATCH FAILED (exit $?)" >>"$LOG"
fi
