# Graphify memory notes (2026-12-03)

Repo indexed: `graphify-out/graph.json` (743 nodes / 1369 edges / 76 communities, code-only AST).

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
