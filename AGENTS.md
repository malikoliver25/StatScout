# StatScout Multi-Agent Architecture Documentation

## Overview

StatScout is a sophisticated sports betting research and execution platform built as a multi-agent system. Each agent is a specialized, independently running service that communicates via an EventBus for loose coupling and high cohesion.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        STATSCOUT AGENT ORCHESTRATOR                      │
├─────────────────────────────────────────────────────────────────────────┤
│  EventBus (Pub/Sub) ──► All agents communicate via typed events         │
├─────────────────────────────────────────────────────────────────────────┤
│  │                    │                    │                    │        │
│  ▼                    ▼                    ▼                    ▼        │
│ ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│ │Portfolio Mgr │  │ Market Maker │  │ Line Watcher │  │  Backtester  │ │
│ │ Kelly sizing │  │ 2-sided lines│  │ 24/7 monitoring│ │ Walk-forward │ │
│ │ Correlation  │  │  Vig capture │  │  Steam/RLM   │  │ validation   │ │
│ │ Drawdown ctl │  │  Inventory   │  │  Injury alerts│ │ Gate optim.  │ │
│ └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘ │
│        │                    │                    │                    │  │
│        ▼                    ▼                    ▼                    ▼  │
│ ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│ │ SGP Builder  │  │Live Betting │  │Prop Corr.    │  │Regime Detect.│ │
│ │Corr. parlays │  │In-play edges│  │QB-WR corr.   │  │Playoffs/Vol. │ │
│ │True prob.    │  │Momentum     │  │Total+Props   │  │Injury crisis │ │
│ └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘ │
│        │                    │                    │                    │  │
│        ▼                    ▼                    ▼                    ▼  │
│ ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│ │Sharp Money   │  │Feature Store │  │ML Pipeline   │  │Explainability│ │
│ │Syndicate trk │  │Caching/TTL  │  │Optuna/MLflow │  │"Why this pick"│ │
│ │RLM/Steam det │  │Reuse/Agency │  │Auto-retrain  │  │Risk/Confidence│ │
│ └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

## Agent Specifications

### 1. Portfolio Manager Agent
**Purpose**: Risk management and position sizing
- **Kelly criterion** sizing with correlation & drawdown adjustments
- **Circuit breakers**: Daily/weekly loss limits, max drawdown
- **Correlation tracking** across positions
- **Event subscriptions**: `pick.generated`, `pick.result`, `portfolio.update_requested`
- **Event publications**: `bet.sized`, `bet.rejected`

### 2. Market Maker Agent
**Purpose**: Post two-sided lines, earn vig
- Monitors sharp books (Pinnacle, Circa, Bookmaker)
- Posts two-sided lines with built-in vig
- Manages inventory/risk per side
- Rebalances when sharp lines move
- **Event subscriptions**: `odds.updated`, `market.close`, `bet.filled`
- **Event publications**: `market.posted`, `market.closed`

### 3. Line Watcher Agent
**Purpose**: 24/7 odds monitoring, steam/RLM detection
- Monitors all bookmakers for line movements
- Detects steam moves (sharp book moves)
- Detects reverse line movement (RLM)
- Tracks opening vs current lines
- **Event subscriptions**: `odds.updated`, `game.live`, `game.final`
- **Event publications**: `steam_detected`, `rlm_detected`, `line_move`, `injury_alert`

### 4. Backtester Agent
**Purpose**: Walk-forward validation of gates
- Multiple modes: Walk-forward, Expanding, Fixed window, Monte Carlo
- Grid search + Optuna hyperparameter optimization
- MLflow experiment tracking
- Automated retraining on performance degradation
- **Event subscriptions**: `backtest.requested`, `gates.optimization_requested`
- **Event publications**: `backtest.completed`, `gates.optimization_completed`

### 5. SGP Builder Agent
**Purpose**: Correlated Same Game Parlays
- True joint probabilities via Gaussian copula
- Pairwise correlations from PBP data + heuristics
- QB-WR, QB-TE, QB-RB, Total+Props correlations
- Naive vs true probability comparison
- **Event subscriptions**: `picks.generated`, `sgp.build_requested`
- **Event publications**: `sgp.built`, `sgp.build_completed`

### 5. Live Betting Agent
**Purpose**: In-play edges
- Momentum shifts, scoring runs, timeout momentum
- Key player injuries, foul trouble, goalie pulled
- Momentum reversals
- **Event subscriptions**: `game.live`, `odds.live`, `portfolio.state`, `injury.alert`
- **Event publications**: `live.bet_opportunity`, `live.trigger`

### 6. Prop Correlation Engine
**Purpose**: Correlated player props
- QB pass + WR rec, QB pass + TE rec, QB pass + RB rush
- Player props + game total correlations
- Weather/pace correlations
- **Event subscriptions**: `picks.generated`, `sgp.build_requested`
- **Event publications**: `correlation.group_found`, `correlation.for_sgp`

### 7. Regime Detection Agent
**Purpose**: Market regime changes
- Regular season vs playoffs
- High/low volatility, high/low scoring
- Injury crisis, weather-impacted
- Tournament modes (March Madness)
- **Parameter adjustments per regime** (auto-applied to gates)
- **Event subscriptions**: `picks.generated` (applies regime adjustments)

### 8. Sharp Money Tracker
**Purpose**: Syndicate tracking
- Known Tier 1/2/3 sharp accounts
- Syndicate pattern detection
- RLM detection (public 70%+, line moves opposite)
- Steam detection (sharp book moves)
- **Event subscriptions**: `odds.updated`
- **Event publications**: `sharp.signal`

### 9. Feature Store
**Purpose**: Centralized feature computation/caching
- Entity types: team, player, game, market
- Multiple backends: Local file, Redis, Memory
- TTL management, versioning
- Async computation with caching
- **Event subscriptions**: `feature.get`, `feature.set`, `feature.compute`, `feature.invalidate`

### 10. ML Pipeline
**Purpose**: Auto-tune gate params
- Optuna hyperparameter optimization (XGBoost, LightGBM, CatBoost, RF)
- MLflow experiment tracking
- Walk-forward validation
- Auto-retrain on performance degradation
- Feature importance analysis
- **Event subscriptions**: `ml.train_requested`, `ml.predict_requested`, `ml.optimize_requested`, `model.performance_degraded`

### 11. Explainability Dashboard
**Purpose**: "Why this pick?" for trust/debugging
- Factor attribution: Matchup, Context, Roster, Market, Trend
- Risk assessment (Low/Medium/High)
- Multiple formats: Text, HTML, JSON, Markdown
- Template-based formatting
- **Event subscriptions**: `explain.pick`, `explain.batch`, `explain.template`

## Event Bus Communication

### Core Event Types

| Event Type | Publisher | Subscribers | Payload |
|------------|-----------|-------------|---------|
| `pick.generated` | Scout/Research | Portfolio Manager, SGP Builder, Prop Correlation | Pick data |
| `pick.result` | Grading | Portfolio Manager | Result, P&L |
| `steam_detected` | Line Watcher | Scout/Research | Sport, market, team, lines |
| `rlm_detected` | Line Watcher | Scout/Research | Sport, market, public % |
| `line_move` | Line Watcher | All | Market, move size |
| `injury_alert` | Line Watcher | Research, Live Betting | Player, status, impact |
| `sharp.signal` | Sharp Tracker | Scout, Line Watcher | Sharp name, tier, bet |
| `regime.changed` | Regime Detection | All agents | Sport, regime, adjustments |
| `bet.sized` | Portfolio Manager | Execution | Sized bet |
| `live.bet_opportunity` | Live Betting | Portfolio Manager | Edge, trigger |
| `sgp.build_requested` | Any | SGP Builder | Picks |
| `sgp.built` | SGP Builder | Portfolio Manager | SGP |
| `backtest.completed` | Backtester | All | Results, params |
| `gates.optimization_completed` | Backtester | Scout | New gates |
| `market.posted` | Market Maker | Portfolio Manager | Market |
| `bet.filled` | Execution | Market Maker, Portfolio Manager | Fill |
| `explain.pick` | Any | Explainability | Pick |
| `feature.get/set` | Any | Feature Store | Entity, features |

## CLI Commands

### Core Commands
```bash
# Research a game
statscout research --sport americanfootball_nfl --market spreads \
  --home-team "Kansas City Chiefs" --away-team "Buffalo Bills" \
  --game-date 2024-12-15 --iterations 2

# Weekly market promotion/demotion
statscout auto-markets

# Paper trading results
statscout paper

# CLV ledger
statscout ledger

# Health check
statscout health

# Verify dry-run
statscout verify

# Grade unsettled picks
statscout grade
```

### Agent Commands
```bash
# Portfolio Manager
statscout agent portfolio-manager start
statscout agent portfolio-manager status
statscout agent portfolio-manager stop

# Market Maker
statscout agent market-maker start
statscout agent market-maker status
statscout agent market-maker markets
statscout agent market-maker stop

# Line Watcher
statscout agent line-watcher start
statscout agent line-watcher status
statscout agent line-watcher markets
statscout agent line-watcher stop

# Backtester
statscout agent backtester start
statscout agent backtester run --sport americanfootball_nfl --market spreads
statscout agent backtester optimize --sport americanfootball_nfl --market spreads --n-trials 100
statscout agent backtester status
statscout agent backtester stop

# SGP Builder
statscout agent sgp-builder start
statscout agent sgp-builder build --event-id 401234567
statscout agent sgp-builder status
statscout agent sgp-builder stop

# Live Betting
statscout agent live-betting start
statscout agent live-betting status
statscout agent live-betting games
statscout agent live-betting stop

# Prop Correlation
statscout agent prop-correlation start
statscout agent prop-correlation analyze --event-id 401234567
statscout agent prop-correlation status
statscout agent prop-correlation stop

# Regime Detection
statscout agent regime-detection start
statscout agent regime-detection detect --sport americanfootball_nfl
statscout agent regime-detection status
statscout agent regime-detection stop

# Sharp Money Tracker
statscout agent sharp-money start
statscout agent sharp-money scan
statscout agent sharp-money signals
statscout agent sharp-money sharps
statscout agent sharp-money status
statscout agent sharp-money stop

# Feature Store
statscout agent feature-store start
statscout agent feature-store get --entity-id KC --entity-type team --features pace offense_rating
statscout agent feature-store set --entity-id KC --entity-type team --value '{"pace": 98.5}'
statscout agent feature-store status
statscout agent feature-store stop

# ML Pipeline
statscout agent ml-pipeline start
statscout agent ml-pipeline train --sport americanfootball_nfl --market spreads --model-type xgboost
statscout agent ml-pipeline optimize --sport americanfootball_nfl --market spreads --n-trials 100
statscout agent ml-pipeline predict --sport americanfootball_nfl --market spreads --features '{"pace": 98.5}'
statscout agent ml-pipeline status
statscout agent ml-pipeline stop

# Explainability
statscout agent explainability start
statscout agent explainability explain --pick-id abc123 --format html
statscout agent explainability status
statscout agent explainability stop

# Orchestrator (runs all agents)
statscout agent orchestrator start
statscout agent orchestrator stop
```

## Configuration

### Main Config (config.yaml)
```yaml
bankroll:
  bankroll_units: 100
  cap_pct_of_bankroll: 0.03
  drawdown_pct_week: 0.15
  kelly_fraction: 0.25
  kelly_fraction_max: 0.25

auto_markets:
  enabled: true
  min_samples: 20
  promote_threshold: 0.0
  cut_threshold: 0.0
  check_interval_days: 7
  game_markets: ["h2h", "spreads", "totals"]
  prop_markets: 
    americanfootball_nfl: ["player_receptions", "player_anytime_td", ...]
  
adaptive_gates:
  enabled: true
  tune_interval_days: 3
  param_space:
    min_edge: [0.03, 0.05, 0.08, 0.10, 0.12, 0.15]
    min_model_prob: [0.50, 0.52, 0.55, 0.58, 0.60]
    max_edge: [0.15, 0.18, 0.20, 0.25]
    max_cv: [0.35, 0.45, 0.55]

props:
  min_edge: 0.03
  max_edge: 0.15
  min_model_prob: 0.55
  max_cv: 0.45
  max_props_per_player: 1
```

### Agent-Specific Configs
Each agent accepts a `config` dict in AgentConfig:
```yaml
agent_configs:
  portfolio_manager:
    risk_limits:
      max_drawdown_pct: 0.25
      max_daily_loss_pct: 0.10
      kelly_fraction: 0.25
  
  line_watcher:
    line_watcher:
      poll_interval_seconds: 60
      steam_threshold_points: 1.0
      rlm_public_threshold: 0.70
  
  backtester:
    backtester:
      default_n_trials: 50
      cv_folds: 5
      optimization_metric: "sharpe_ratio"
```

## Dry Run Mode

Set `STATSCOUT_DRY_RUN=1` to disable all external API calls:
- No Odds API calls
- No Telegram messages sent
- No live odds fetching
- All network calls blocked before HTTP

```bash
export STATSCOUT_DRY_RUN=1
statscout research --sport americanfootball_nfl ...
```

## Telegram Alerts

Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` for alerts:
- Agent started/stopped/error
- Steam/RLM alerts
- Injury alerts
- Line move alerts
- Portfolio alerts (drawdown, daily loss)
- Backtest results
- SGP built notifications

## Database Schema

Key tables:
- `picks` - Main bets with CLV tracking
- `prop_picks` - Player prop bets
- `odds_snapshots` - Line history for CLV
- `credit_log` - API credit tracking
- `portfolio_state` - Bankroll, P&L, drawdown
- `open_positions` - Current positions
- `research_adjustments` - Gate adjustments from research
- `market_lines` - Market maker lines
- `line_tracking` - Line watcher history
- `fetch_cache` - API response caching
- `meta` - Key-value metadata

## Running in Production

### Systemd Service
```ini
[Unit]
Description=StatScout Agent Orchestrator
After=network.target

[Service]
Type=simple
User=statscout
WorkingDirectory=/opt/statscout
Environment=STATSCOUT_DRY_RUN=0
Environment=TELEGRAM_BOT_TOKEN=your_token
Environment=TELEGRAM_CHAT_ID=your_chat_id
ExecStart=/opt/statscout/venv/bin/python -m statscout.cli agent orchestrator start
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### Cron Jobs
```bash
# Weekly auto-markets (Sunday 15:30 UTC)
30 15 * * 0 /opt/statscout/venv/bin/python -m statscout.cli auto-markets

# Daily cache warmup (6:00 UTC)
0 6 * * * /opt/statscout/venv/bin/python warm_cache_and_test.py
```

## Monitoring

### Health Endpoint
```bash
statscout health
```

### Logs
- Structured logging with correlation IDs
- Agent-specific log files in `logs/`
- Structlog JSON output option: `STATSCOUT_LOG_JSON=1`

### Metrics (Prometheus)
- Agent uptime/status
- Bet volume/win rate
- Portfolio P&L/drawdown
- API credit usage
- Cache hit rates

## Troubleshooting

### Common Issues

| Issue | Cause | Solution |
|-------|-------|----------|
| `no such table: market_lines` | DB not migrated | Run `dbmod.migrate(db)` |
| `auto-markets already run this week` | Already ran this week | Wait or reset `auto_markets_last_run` meta |
| `Error fetching odds: dry-run` | DRY_RUN mode | Set `STATSCOUT_DRY_RUN=0` |
| `telegram: no token/chat configured` | Missing env vars | Set `TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID` |
| `ModuleNotFoundError: optuna` | Missing deps | `pip install optuna mlflow` |
| `cache_get` errors | DB schema | Run migration |

### Debug Commands
```bash
# Verify dry-run blocks
statscout verify

# Check database
sqlite3 statscout.db ".schema"

# View recent picks
sqlite3 statscout.db "SELECT * FROM picks ORDER BY ts DESC LIMIT 10"

# View portfolio state
sqlite3 statscout.db "SELECT * FROM portfolio_state"

# View recent alerts
sqlite3 statscout.db "SELECT * FROM alerts ORDER BY ts DESC LIMIT 10"
```

## Extending the System

### Adding a New Agent
1. Create `statscout/agents/new_agent.py` extending `BaseAgent`
2. Implement `_on_start`, `_on_stop`, `_run_once`
2. Add event subscriptions in `_wire_events` (orchestrator)
3. Add to `OrchestratorConfig.enabled_agents`
4. Add CLI commands in `cli.py`
4. Add tests in `tests/`

### Adding a New Event
1. Define event type in `EventBus.publish()`
2. Add subscription in agent `_on_start()`
3. Handle in event handler method
2. Document in event table above

### Adding a New Market Type
1. Add to `config.yaml` under `prop_markets` or `game_markets`
2. Update `MarketType` enum in `domain/models.py`
3. Add prop correlation heuristics in `prop_correlation.py`
4. Update `MarketType` validation in `engine/score.py`

## License

MIT License - See LICENSE file for details.