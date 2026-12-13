# StatScout Research Agent - Actual State (2026-12-12)

## What Works (CLI runs without crashing)

| Command | Status |
|---------|--------|
| `statscout research --sport ... --market ... --home-team ... --away-team ... --game-date ... --iterations N` | Runs, completes all 5 phases |
| `statscout auto-markets` | Runs (weekly gate) |
| `statscout paper` | Runs (shows paper ledger) |
| `statscout ledger` | Runs (shows CLV) |
| `statscout health` | Runs (shows odds API credits, LLM providers, picks) |

## What's Fake (Deep Research Produces Zero Real Findings)

The research agent iterates through all 5 phases but the **deep research phase generates only 2 placeholder findings**:

1. `market_inefficiency` — created from `target.paper_trades=0`, `target.paper_units=0.0`, `target.paper_win_rate=0.0` (hardcoded in `ResearchTarget` defaults)
2. `model_bias` — hardcoded at `agent.py:539-560` with `bias=0.0`, `sample_size=0`

**All 8 deep detectors return empty/zero data:**

| Detector | Why It Returns Nothing |
|----------|------------------------|
| `QBChangeDetector` | **Code fixed, never exercised** — `nflverse_depth_qb()` returns `{'starter', 'backup'}` (depth=2); `QBChangeDetector` reads both; injury check uses tolerant `full_name`/`report_status` with fallback to `player`/`status`. `nflverse_depth_qb()` downloads from GitHub releases → hangs/timed out → returns `{}`; function-attribute cache never populated. |
| `InjuryImpactDetector` | **Code fixed, never exercised** — reads `full_name`/`report_status` with fallback to `player`/`status`. `nflverse_injuries()` downloads from GitHub releases → hangs/timed out → returns `[]`. |
| `GameContextDetector` | `_get_pace_data()` returns hardcoded `{'pace': 0.0, ...}`; `_get_rivalry_intensity()` only has hardcoded NFL rivalries; all other methods return empty dicts/lists |
| `LineMovementDetector` | `analyze_line_movement()` returns all zeros/False |
| `MarketContextDetector` | `get_market_context()` returns defaults (public=0.5, no sharp action) |
| `HistoricalPatternDetector` | All methods return zero-count dicts |
| `PlayerMatchupDetector` | Placeholder only |
| `WeatherImpactDetector` | Placeholder only |

**Result:** `_run_adjustment_phase` prints "No adjustments generated" every iteration. The iterative loop completes but never produces actionable gate adjustments.

## Test Suite: 188 Passed / 16 Failed (baseline unverified)

| Failure Category | Count | Root Cause |
|------------------|-------|------------|
| Budget tests (credit_log table) | 4 | pytest loads different `statscout` module than eval kernel; `init_schema` not called in pytest's process |
| Async event loop | 3 | `pytest-asyncio` config issue (`Runner.run() cannot be called from a running event loop`) |
| Missing db helpers | 4 | `_shared_db`, `cache_get`, `open_line_snapshot`, `commit` not on `db` module |
| Schema mismatch | 2 | `prop_picks` missing `player` column |
| Fetch cache mocking | 3 | Tests mock `db.cache_get` but it's a standalone function, not a module attribute |

**Baseline unverified** — `git stash` SIGKILLS before completing; did not run tests on clean git commit before changes.

## Root Cause of Deep Research Being Fake

The detectors depend on **free-tier external APIs that either:**
1. **Download large CSVs from GitHub** (`nflverse_depth_qb`, `nflverse_injuries`) — 5s timeout added but downloads hang in restricted networks
2. **Require API keys not configured** (Action Network, Understat, FotMob, ESPN private endpoints)
3. **Have no implementation** (pace data, line movement, market context, historical patterns all return stubs)

**Code-level bugs that guaranteed zero output even on successful downloads — NOW FIXED:**
- `QBChangeDetector`: `backup` hardcoded to `''` → `starter_injured and backup` guard never passed; injury check read `player`/`status` instead of `full_name`/`report_status` — **fixed in `nflverse_depth_qb` (depth=2) and `detect_qb_change` (tolerant reads)**
- `InjuryImpactDetector`: read `player`/`status` but CSV uses `full_name`/`report_status` — **fixed with tolerant fallback reads**

## What Would Make It Real

| Detector | Real Data Source Needed |
|----------|------------------------|
| QB/Injury | Pre-cached nflverse CSVs (download once, store locally, read from disk) — **code fixes done**: QBChangeDetector has depth=2 backup QB; InjuryImpactDetector reads `full_name`/`report_status` |
| Pace | ESPN `nba_team_advanced()` / `wnba_team_advanced()` / CFBD drives for NCAAF |
| Line Movement | Action Network public betting JSON (free, no key) |
| Market Context | Action Network tickets%/money% + consensus |
| Historical Patterns | Local SQLite ledger queries (ATS trends, situational splits) |
| Player Matchups | ESPN player stats vs opponent |
| Weather | NOAA / nflverse schedules_weather |

## Current Code Quality

- No syntax errors
- All imports resolve
- `detectors.py` cleaned of 8x duplication (now ~800 lines, each class defined once)
- `agent.py` fixed: `context`→`ctx` bug, findings cleared between iterations
- Timeouts added to nflverse calls (5s thread join)
- **Return-shape bugs fixed** in `QBChangeDetector` (line 118-121) and `InjuryImpactDetector` (lines 221-227) — they now handle actual nflverse CSV shapes correctly
- Single `max_iterations` config respected

## Next Steps If Continuing

1. **Pre-cache nflverse CSVs** — download depth_charts.csv and injuries.csv on first run, store in `data/`, read from disk
2. **Implement pace data** — use existing `nba_team_advanced()` / `wnba_team_advanced()` / `cfbd_drives()` 
3. **Implement line movement** — use `action_public_betting(sport)` (already in league_apis.py)
4. **Implement historical patterns** — query local `picks`/`prop_picks` tables for ATS/situational trends
5. **Fix test suite** — ensure `init_schema` runs in pytest (conftest fixture), add missing db helpers, fix async config

**Breaking change fixed:** `nflverse_depth_qb()` return shape changed from `str` to `{'starter': str, 'backup': str}` — `main.py:2574` QBR nudge updated to handle dict.

## Verdict

**The research agent is a working scaffold with empty detectors.** It will not find overlooked context (pacing, rivalry, patterns, QB changes, injuries, weather, line movement, situational factors) until the detectors have real data sources. The iterative loop runs but optimizes nothing because there are no real findings to translate into adjustments.