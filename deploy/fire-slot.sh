#!/bin/bash
# Fire one StatScout workflow_dispatch run. Used by the local launchd slots.
# Self-contained: bare env (no rc files) gets HOME + PATH set explicitly;
# gh reads its token from $HOME/.config/gh/hosts.yml (keyring fallback).
LOG="$(cd "$(dirname "$0")/.." && pwd)/logs/slot-fire.log"
TS=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
export HOME="${HOME:-/Users/malikoliver}"
export PATH="/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin:$HOME/.local/bin"
if [ -z "$GH_TOKEN" ]; then
  GH_TOKEN=$(gh auth token 2>/dev/null) || GH_TOKEN=""
fi
if [ -z "$GH_TOKEN" ]; then
  echo "$TS NO TOKEN (gh auth token failed in bare env)" >>"$LOG"
  exit 4
fi
if gh workflow run 418967163 --repo malikoliver25/StatScout >>"$LOG" 2>&1; then
  echo "$TS dispatched OK" >>"$LOG"
else
  echo "$TS DISPATCH FAILED (exit $?)" >>"$LOG"
fi
