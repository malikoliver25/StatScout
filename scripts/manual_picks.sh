#!/bin/bash
# manual_picks.sh — one-shot manual run: fresh odds -> model picks/props/parlays/SGPs -> Telegram.
#
# Use this when you want model picks ON DEMAND (not waiting for a scheduled slot).
# It probes the Odds API quota FIRST and fails fast with a clear message if the keys
# are exhausted (free tier = 500 credits/key/month, resets on the 1st), so you never
# burn a 20-minute run against dead keys.
#
# Usage:
#   ./manual_picks.sh            # full manual run, entire remaining pool funds this run
#   ./manual_picks.sh --dry-run  # zero Odds-API spend (free sources + cache only)
#
# Env overrides (optional):
#   STATSCOUT_SKIP_GRADING=1  skip the 12k-row pick-grading backlog (default: 1 for manual runs)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
PY="$HERE/.venv/bin/python"
LOG="$HERE/logs/manual-picks-$(date -u +'%Y%m%d-%H%M%S').log"

# Load .env (ODDS_API_KEYS, TELEGRAM_*) without clobbering already-set vars
if [ -f "$HERE/.env" ]; then
  # Export every KEY=VALUE line, stripping inline comments. Use eval per-line so
  # values with special chars (commas, slashes, +) survive intact.
  while IFS= read -r line; do
    case "$line" in
      ''|\#*) continue ;;
      *=*)
        key="${line%%=*}"
        val="${line#*=}"
        # strip trailing inline comment (space + #)
        val="${val%%[[:space:]]#*}"
        export "$key=$val"
        ;;
    esac
  done < "$HERE/.env"
fi

DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

echo "=== StatScout manual picks run ===" | tee "$LOG"
echo "started: $(date -u +'%Y-%m-%dT%H:%M:%SZ')" | tee -a "$LOG"

# ---- Quota pre-flight: probe every key, fail fast if all dead ----
echo "" | tee -a "$LOG"
echo "--- Odds API quota probe ---" | tee -a "$LOG"
"$PY" - <<'PYEOF' 2>&1 | tee -a "$LOG"
import os, sys, urllib.request, urllib.parse
raw = os.environ.get("ODDS_API_KEYS", "") or os.environ.get("ODDS_API_KEY", "")
keys = [k.strip() for k in raw.split(",") if k.strip()]
if not keys:
    print("FATAL: no ODDS_API_KEYS configured in .env")
    sys.exit(2)
live = 0
for i, key in enumerate(keys):
    url = "https://api.the-odds-api.com/v4/sports?" + urllib.parse.urlencode({"apiKey": key})
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            rem = r.headers.get("x-requests-remaining")
            used = r.headers.get("x-requests-used")
            n = int(rem) if rem is not None else -1
            if n > 0:
                live += 1
                print(f"  key[{i}] ...{key[-6:]}: remaining={rem} used={used} -> LIVE")
            else:
                print(f"  key[{i}] ...{key[-6:]}: remaining={rem} used={used} -> EXHAUSTED")
    except urllib.error.HTTPError as e:
        print(f"  key[{i}] ...{key[-6:]}: HTTP {e.code} (invalid/revoked)")
    except Exception as e:
        print(f"  key[{i}] ...{key[-6:]}: {type(e).__name__} {e}")
print(f"LIVE keys: {live}/{len(keys)}")
if live == 0:
    print("")
    print("ALL KEYS EXHAUSTED. Free tier = 500 credits/key/month, resets on the 1st.")
    print("No manual run can produce fresh picks until a key has remaining credits.")
    print("Options: wait for reset, add a paid key, or run with --dry-run (cache/free only).")
    sys.exit(3)
PYEOF
PROBE_RC=$?
if [ "$PROBE_RC" -eq 3 ]; then
  echo "" | tee -a "$LOG"
  echo "QUOTA DEAD — aborting manual run (no wasted fetch)." | tee -a "$LOG"
  # Notify Telegram so the failure is visible, not silent
  if [ -n "${TELEGRAM_BOT_TOKEN:-}" ] && [ -n "${TELEGRAM_CHAT_ID:-}" ]; then
    curl -sS -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" \
      -d chat_id="$TELEGRAM_CHAT_ID" \
      -d text="StatScout manual run aborted: all Odds API keys exhausted (resets 1st). No picks sent." >/dev/null 2>&1 || true
  fi
  exit 3
fi

# ---- Run the full production pipeline ----
echo "" | tee -a "$LOG"
echo "--- Starting full pipeline ---" | tee -a "$LOG"

# STATSCOUT_PACE_OVERRIDE=1: the entire server-reported remaining pool funds THIS run
# (one-shot; never persisted). STATSCOUT_SKIP_GRADING=1: skip the 12k-row settle backlog
# so the run reaches the Telegram digests fast (grading is calibration, not pick delivery).
export STATSCOUT_PACE_OVERRIDE=1
export STATSCOUT_SKIP_GRADING="${STATSCOUT_SKIP_GRADING:-1}"
if [ "$DRY" -eq 1 ]; then
  export STATSCOUT_DRY_RUN=1
  echo "(dry-run: zero Odds-API spend)" | tee -a "$LOG"
fi

"$PY" -m statscout.main 2>&1 | tee -a "$LOG"
RC=$?

echo "" | tee -a "$LOG"
echo "=== run finished rc=$RC at $(date -u +'%Y-%m-%dT%H:%M:%SZ') ===" | tee -a "$LOG"
echo "log: $LOG"
exit "$RC"