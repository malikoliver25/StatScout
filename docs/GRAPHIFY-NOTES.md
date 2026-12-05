# Graphify memory notes (2026-12-03)

Repo indexed: `graphify-out/graph.json` (1036 nodes / 1919 edges / 103 communities as of 2026-12-05, HEAD 58a9939; code-only AST — check `graphify-out/GRAPH_REPORT.md` for the current build commit before trusting counts).

## Known dead/unreachable sources — do not trust graph presence as usability
- `nba_team_rosters` / `nba_player_per100` (statscout/fetch/league_apis.py:1449/1485): stats.nba.com
  read-times out from the local host (verified 2026-12-03: commonteams + leaguedashplayerstats
  timeout, cdn.nba.com 403). Both swallow exceptions and return {} — present in the graph but
  functionally inert locally. They populate only on a network that reaches stats.nba.com
  (e.g. GitHub Actions). No caller consumes them yet.
- Odds-API `/historical/` (odds.py): 402 on the free tier — prop open-vs-close CLV unavailable;
  ESPN propBets open->current (`_espn_prob`) is the free steam proxy, wired onto PAID prop sides
  only (main.py:1908-1927 -> score.py:1003-1008) because O/U fallback sides are dropped at main.py:2287.

## Refresh
`graphify update .` after refactors (add `--force` if node count shrinks). CLI: ~/.local/bin/graphify.

# 2026-12-05 session (HEAD 58a9939) — graph refreshed: 1036 nodes / 1919 edges / 103 communities
## What changed since the 2026-12-03 notes
- `statscout/fetch/odds.py`: single choke point `_get()` raises `BudgetExceeded` pre-HTTP when
  `STATSCOUT_DRY_RUN=1`; all 6 entry points (events, event_odds, live_odds, pinnacle_close,
  alternate_lines, odds_history) + the quota probe route through it.
- `statscout/main.py`: `_free_event_today()` and `match_espn_event()` used raw `urlopen` to
  Odds-API `/events`, bypassing the choke point — both now honor `STATSCOUT_DRY_RUN` (return
  empty instead of HTTP). `_player_h2h` walk capped at 10 days, boxscore pool bounded with
  `as_completed(timeout=150)` (cold-cache CI runs could exceed the 45-min job timeout).
- Watchlist news loop uses `w.get("sport")` — one bad config entry can no longer crash a slot
  (root cause of the 2026-12-05 00:30Z `KeyError: sport` failure).
- `statscout/cli.py`: `verify` command — zero-token proof that every Odds-API entry point is
  blocked pre-HTTP under dry run + launchd/slot plumbing check. Run:
  `STATSCOUT_DRY_RUN=1 .venv/bin/python -m statscout.cli verify`
- `.github/workflows/daily.yml`: fixed-name DB artifact upload `if-no-files-found: error`→`warn`
  (upload-artifact@v4 dedupes paths, was failing successful runs at the last step); liveness
  check exits 0 when `dry_run=1` (dry runs write no ledger rows by design).
- Zero-credit verification (2026-12-05): `/sports` probe (0 credits) shows x-requests-used across
  the 7-key pool at 2217/3500, unchanged before and after every 2026-12-05 run — and the 00:30Z
  slot's own log shows `daily_credits=0` at crash time. No 2026-12-05 run spent a credit; re-probe
  `/sports` (costs 0) rather than trusting this note after any future run.
## For a future agent making changes
- Any new Odds-API HTTP call MUST go through `odds._get()` (or honor STATSCOUT_DRY_RUN
  explicitly) — grep for `urlopen` outside `fetch/odds.py` after adding network code.
- Keep the 20-min `max_run_seconds` deadline (`main.py:973`) in mind: bound any new
  multi-fetch loop with an aggregate timeout, not just per-call timeouts.
- Refresh graph after refactors: `graphify update .` (see above).
