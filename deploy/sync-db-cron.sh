#!/bin/bash
# Post-slot DB sync: run after the 19:30 ET slot (00:30Z) fires, so the local ledger
# has the latest graded picks for morning review / backtests.
# Called by launchd (com.statscout.sync-db.plist) at 19:40 ET daily.
LOG="$(cd "$(dirname "$0")/.." && pwd)/logs/sync-db.log"
TS=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
export HOME="${HOME:-/Users/malikoliver}"
export PATH="/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin:$HOME/.local/bin"
"$(cd "$(dirname "$0")/.." && pwd)/deploy/sync-db.sh" >>"$LOG" 2>&1 && echo "$TS sync OK" >>"$LOG" || echo "$TS sync FAILED (see above)" >>"$LOG"
