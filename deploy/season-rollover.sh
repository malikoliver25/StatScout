#!/bin/bash
# season-rollover.sh — runs monthly (1st of month, after the Odds API quota reset)
# Refreshes season-parameterized data sources so nothing goes stale across the
# year boundary. All sources are free (GitHub releases / CSVs); zero Odds API credits.
# Idempotent: safe to run any time; each step is cached 12h in statscout.db anyway.
set -u
cd "$(dirname "$0")/.."
VENV=.venv/bin/python
[ -x "$VENV" ] || VENV=python3
YEAR=$(date -u +%Y)
NBA_SEASON=$((YEAR + 1))   # NBA/WNBA season naming: 2026-27 season = "2027" in sportsdataverse
NFL_SEASON=$YEAR          # nflverse pbp tag: play_by_play_{calendar year}.csv.gz
NHL_SEASON=$YEAR          # moneypuck seasonSummary/{year}/regular
TORVIK_YEAR=$YEAR         # barttorvik {year}_team_results.csv

echo "=== season rollover $(date -u '+%F %T UTC') year=$YEAR nba_season=$NBA_SEASON ==="
$VENV - "$YEAR" "$NBA_SEASON" "$NFL_SEASON" "$NHL_SEASON" "$TORVIK_YEAR" <<'EOF'
import sys
sys.path.insert(0, ".")
year, nba_season, nfl_season, nhl_season, torvik_year = sys.argv[1:6]
from statscout.fetch import league_apis as la
jobs = [
    ("torvik_team_defense", lambda: la.torvik_defense(int(torvik_year))),
    ("torvik_player_advanced", lambda: la.torvik_player_advanced(int(torvik_year))),
    ("moneypuck_team_xg", lambda: la.moneypuck_team_xg(int(nhl_season))),
    ("moneypuck_goalie_gsax", lambda: la.moneypuck_goalie_gsax(int(nhl_season))),
    ("nba_def_rating", lambda: la.nba_defensive_rating("basketball_nba")),
    ("wnba_def_rating", lambda: la.nba_defensive_rating("basketball_wnba")),
    ("nba_lineup_net", lambda: la.nba_lineup_net_rating(int(nba_season))),
    ("nfl_team_epa", lambda: la.nfl_team_epa(int(nfl_season))),
    ("statcast_pitcher_xwoba", lambda: la.statcast_xwoba(int(year), "pitcher")),
    ("statcast_batter_xwoba", lambda: la.statcast_xwoba(int(year), "batter")),
    ("torvik_four_factors", lambda: la.torvik_four_factors(int(torvik_year))),
    ("moneypuck_lines", lambda: la.moneypuck_lines(int(nhl_season))),
    ("savant_batter_quality", lambda: la.savant_batter_quality(int(year))),
]
for name, fn in jobs:
    try:
        out = fn() or {}
        # clear the in-process cache so the NEXT run revalidates freshness, and the
        # db cache write inside each fetcher already persisted with the new season key
        print(f"  {name}: {len(out)} rows OK")
    except Exception as e:
        print(f"  {name}: FAILED {e}")
EOF

# post-reset key health: after the 1st-of-month quota reset every key should read
# x-requests-remaining=500 again. Report any that didn't reset (stale/revoked key).
$VENV - <<'EOF'
import sys, urllib.request, urllib.parse
sys.path.insert(0, ".")
from statscout.secrets import odds_api_keys
from statscout.notify import telegram
low = []
for k in odds_api_keys():
    try:
        u = "https://api.the-odds-api.com/v4/sports/?" + urllib.parse.urlencode({"apiKey": k})
        r = urllib.request.Request(u, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(r, timeout=15) as resp:
            rem = resp.headers.get("x-requests-remaining")
            used = resp.headers.get("x-requests-used")
            print(f"  key {k[:6]}… remaining={rem} used={used}")
            if rem is not None and int(rem) < 400:  # didn't reset cleanly or already drained
                low.append(f"{k[:6]}… rem={rem}")
    except Exception as e:
        low.append(f"{k[:6]}… ERROR {e}")
if low:
    telegram.push("StatScout monthly key check", "Keys not reset/healthy after the 1st: " + ", ".join(low), priority=5, tags="warning")
else:
    print("  all keys reset healthy (remaining >= 400)")
EOF
echo "=== rollover done ==="
