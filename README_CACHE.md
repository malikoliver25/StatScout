# StatScout Local Cache Setup

Since the Codex environment has no internet access, you need to run the cache warmer on your local machine.

## Quick Start

```bash
# 1. Clone the repo (if not already)
git clone https://github.com/malikoliver25/StatScout.git
cd StatScout

# 2. Install dependencies
pip install -e .  # or pip install -r requirements.txt

# 3. Run cache warmer + research agent test
python warm_cache_and_test.py
```

## What It Does

1. **Downloads nflverse CSVs** (depth_charts, injuries, schedules, pbp, snap_counts) for the 2024 season
2. **Caches them locally** in `/tmp/statscout_csv_cache/` (or `STATSCOUT_CSV_CACHE` env var)
3. **Finds an interesting real game** (divisional, primetime, rivalry)
4. **Runs the research agent** against that game with 2 iterations

## Manual Cache Warming (if script fails)

```bash
# Download individual CSVs
python -c "
import os
os.environ['STATSCOUT_DRY_RUN'] = '1'
os.environ['STATSCOUT_WARM_CSV_CACHE'] = '1'
from statscout.fetch.csv_cache import download_csv
for name in ['depth_charts', 'injuries', 'schedules', 'pbp', 'snap_counts']:
    print(f'Downloading {name}...')
    ok = download_csv(name, 2024, force=True)
    print(f'  {name}: {\"OK\" if ok else \"FAILED\"}')"
```

## Verify Cache

```bash
python -c "
from statscout.fetch.csv_cache import get_depth_chart, get_injuries, get_schedule
depth = get_depth_chart(2024)
print(f'Depth chart: {len(depth)} teams')
inj = get_injuries(2024)
print(f'Injuries: {len(inj)} rows')
sched = get_schedule(2024)
print(f'Schedule: {len(sched)} games')
"
```

## Run Research Agent on Specific Game

```bash
# After cache is warm
python -c "
import os
os.environ['STATSCOUT_DRY_RUN'] = '1'
from statscout.research.agent import ResearchAgent, ResearchSession
from statscout.config_models import load_config

config = load_config()
session = ResearchSession(
    target_market='americanfootball_nfl:spreads',
    home_team='Kansas City Chiefs',
    away_team='Buffalo Bills',
    game_date='2024-12-15',
)
agent = ResearchAgent(config.model_dump())
result = agent.run_full_research(session)
print(f'Findings: {result[\"findings_count\"]}')
print(f'Adjustments: {result[\"adjustments_count\"]}')
"
```

## Cache Location

- **Default**: `/tmp/statscout_csv_cache/`
- **Custom**: Set `STATSCOUT_CSV_CACHE=/your/path`

Files cached (per season):
- `depth_charts_2024.csv` - QB depth charts with starter + backup
- `injuries_2024.csv` - Full injury reports with `full_name`, `report_status`, `injury`, `team`
- `schedules_2024.csv` - Full schedule with game_id, weather, game_type (SNF/MNF/TNF)
- `pbp_2024.csv` - Play-by-play (large, ~500MB)
- `snap_counts_2024.csv` - Player snap counts

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Download fails | Check internet, try `curl -L -o file.csv "URL"` manually |
| Slow downloads | Large files (pbp ~500MB). Run individually with longer timeout |
| Cache not used | Verify `STATSCOUT_CSV_CACHE` points to directory with `.csv` files |
| 2024 data missing | nflverse may not have 2024 yet - use 2023: `download_csv(name, 2023)` |

## Expected Output

With real nflverse data, the research agent should find:
- **QB Changes**: Starter/backup from depth charts
- **Injuries**: Real `OUT`/`QUESTIONABLE` players with impact scores
- **Pace**: From nflverse PBP or CFBD drives
- **Weather**: From schedules CSV
- **Situational**: Bye week, rest, travel, revenge games
- **Adjustments**: Real gate changes based on findings

Sample output:
```
Deep research complete: 6 findings
  Finding: qb_change - KC: Patrick Mahomes -> (no change)
  Finding: injury_impact - KC - OUT: Isiah Pacheco; QUESTIONABLE: Chris Jones
  Finding: pace_mismatch - Fast pace favors away, expected 68.5 plays
  Finding: weather_impact - Wind 15mph favors unders
  Finding: situational - KC off bye week (+1.29pts edge early season)
Adjustments applied:
  gate_adjustment: min_edge +0.015 on totals (wind)
  gate_adjustment: min_model_prob -0.02 on KC spread (bye week)
  gate_adjustment: min_edge +0.02 on unders (wind >=15mph)
```