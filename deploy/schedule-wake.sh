#!/bin/bash
# Re-arm macOS wake events 5 min before each StatScout slot (10:30/14:00/19:30 ET).
# pmset schedule needs root; if sudo needs a password this logs and exits 0 so the
# launchd job doesn't churn. Run once interactively with sudo to cache credentials,
# or run: sudo pmset repeat wakeorpoweron MTWRFSU 10:25:00 etc. manually.
LOG="$(cd "$(dirname "$0")/.." && pwd)/logs/wake.log"
TS=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
TODAY=$(date +'%m/%d/%Y')
for t in 10:25 13:55 19:25; do
  if sudo -n pmset schedule wakeorpoweron "$TODAY $t:00" >>"$LOG" 2>&1; then
    echo "$TS scheduled wakeorpoweron $TODAY $t" >>"$LOG"
  else
    echo "$TS sudo unavailable — wake not scheduled for $t (run once: sudo pmset repeat wakeorpoweron MTWRFSU 19:25:00 etc.)" >>"$LOG"
    exit 0
  fi
done
