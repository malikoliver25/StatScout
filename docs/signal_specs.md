# Signal Specifications

This document describes all signals in the StatScout signal registry, their purpose, applicable sports/markets, required data, and scoring category.

---

## Signal Categories

| Category | Description | Weight |
|----------|-------------|--------|
| **matchup** | Team vs team dynamics (rest, travel, schedule, motivation) | 0.35 |
| **context** | Environmental factors (weather, referee, surface, venue) | 0.20 |
| **roster_news** | Player availability, injuries, lineup confirmation | 0.25 |
| **market_clv** | Market signals (steam, RLM, sharp action, CLV) | 0.20 |

---

## Signal Registry

### 1. NFL Weather Signal (`nfl_weather`)
- **Category**: context
- **Sports**: NFL, NCAAF
- **Markets**: totals, team_totals
- **Required Data**: weather (wind_mph, venue_indoor)
- **Weight**: 0.15
- **Logic**: Wind >= 20mph → -0.06 (under lean); 15-19mph → -0.03; 10-14mph → -0.015; Indoor → +0.01

### 2. Travel Asymmetry Signal (`travel_asymmetry`)
- **Category**: matchup
- **Sports**: NFL, NCAAF, NBA, NCAAB, NHL, MLB, Soccer
- **Markets**: all
- **Required Data**: travel_distance, timezone_shift
- **Weight**: 0.10
- **Logic**: Long distance + timezone disadvantage → negative value for traveling team

### 3. Timezone Shift Signal (`timezone_shift`)
- **Category**: matchup
- **Sports**: NFL, NCAAF, NBA, NCAAB, NHL, MLB, Soccer
- **Markets**: all
- **Required Data**: timezone_diff
- **Weight**: 0.08
- **Logic**: Circadian rhythm disadvantage for teams traveling >2 timezones

### 4. Rest Advantage Signal (`rest_advantage`)
- **Category**: matchup
- **Sports**: NFL, NCAAF, NBA, NCAAB, NHL, MLB, Soccer
- **Markets**: all
- **Required Data**: rest_days_diff
- **Weight**: 0.12
- **Logic**: Extra rest day → +0.04 per day (capped at 3 days)

### 5. Schedule Density Signal (`schedule_density`)
- **Category**: matchup
- **Sports**: NBA, NCAAB, NHL, MLB, Soccer
- **Markets**: all
- **Required Data**: games_last_7d, games_last_14d
- **Weight**: 0.08
- **Logic**: High density (>3 in 7d) → fatigue penalty

### 6. Letdown Signal (`letdown`)
- **Category**: matchup
- **Sports**: NFL, NCAAF, NBA, NCAAB, NHL, MLB
- **Markets**: all
- **Required Data**: previous_game_result, next_opponent_quality
- **Weight**: 0.06
- **Logic**: Big win vs weak opponent → letdown risk

### 7. Sandwich Signal (`sandwich`)
- **Category**: matchup
- **Sports**: NFL, NCAAF, NBA, NCAAB, NHL, MLB
- **Markets**: all
- **Required Data**: prev_opponent, next_opponent
- **Weight**: 0.06
- **Logic**: Tough game → weak opponent → tough game = sandwich spot

### 8. Lookahead Signal (`lookahead`)
- **Category**: matchup
- **Sports**: NFL, NCAAF, NBA, NCAAB, NHL, MLB
- **Markets**: all
- **Required Data**: next_opponent_quality
- **Weight**: 0.05
- **Logic**: Elite opponent next week → lookahead risk

### 9. Blowout Hangover Signal (`blowout_hangover`)
- **Category**: matchup
- **Sports**: NFL, NCAAF, NBA, NCAAB, NHL, MLB
- **Markets**: all
- **Required Data**: margin_of_victory_prev
- **Weight**: 0.05
- **Logic**: Blowout win (>21pts NFL, >20pts NBA) → emotional hangover

### 10. Altitude Signal (`altitude`)
- **Category**: context
- **Sports**: NFL, NCAAF, NBA, NCAAB, Soccer
- **Markets**: all
- **Required Data**: venue_altitude
- **Weight**: 0.08
- **Logic**: High altitude (>5000ft) → visitor penalty

### 11. Surface Signal (`surface`)
- **Category**: context
- **Sports**: NFL, NCAAF, Soccer
- **Markets**: all
- **Required Data**: surface_type
- **Weight**: 0.06
- **Logic**: Grass vs turf vs dome adjustments

### 12. Neutral Site Signal (`neutral_site`)
- **Category**: context
- **Sports**: NCAAF, NCAAB, Soccer (tournaments)
- **Markets**: all
- **Required Data**: neutral_site
- **Weight**: 0.04
- **Logic**: Removes home field advantage

### 13. Primetime Signal (`primetime`)
- **Category**: matchup
- **Sports**: NFL, NCAAF, NBA, NHL, MLB
- **Markets**: all
- **Required Data**: game_time, is_primetime
- **Weight**: 0.04
- **Logic**: National TV → increased effort/focus

### 14. Short Week Signal (`short_week`)
- **Category**: matchup
- **Sports**: NFL, NCAAF
- **Markets**: all
- **Required Data**: days_rest
- **Weight**: 0.10
- **Logic**: <6 days rest → fatigue penalty

### 15. Early Window Signal (`early_window`)
- **Category**: matchup
- **Sports**: NFL, NCAAF, Soccer
- **Markets**: all
- **Required Data**: kickoff_time_local
- **Weight**: 0.03
- **Logic**: 10am/1pm local → circadian disadvantage

### 16. Holiday Signal (`holiday`)
- **Category**: matchup
- **Sports**: NFL, NCAAF, NBA, NHL, MLB
- **Markets**: all
- **Required Data**: is_holiday
- **Weight**: 0.03
- **Logic**: Holiday games → different motivation

### 17. NBA Cup Signal (`nba_cup`)
- **Category**: matchup
- **Sports**: NBA
- **Markets**: all
- **Required Data**: in_season_tournament
- **Weight**: 0.05
- **Logic**: Extra motivation in tournament games

### 18. Soccer Referee Signal (`soccer_referee`)
- **Category**: context
- **Sports**: Soccer
- **Markets**: totals, team_totals
- **Required Data**: referee_id
- **Weight**: 0.07
- **Logic**: Referee card/foul/FTR tendencies

### 19. MLB Weather Signal (`mlb_weather`)
- **Category**: context
- **Sports**: MLB
- **Markets**: totals, team_totals
- **Required Data**: weather (temp, wind, humidity)
- **Weight**: 0.10
- **Logic**: Wind out + temp >80 → over lean; Cold/wind in → under lean

### 20. MLB Bullpen Fatigue Signal (`mlb_bullpen_fatigue`)
- **Category**: roster_news
- **Sports**: MLB
- **Markets**: totals, team_totals
- **Required Data**: bullpen_innings_last_3d
- **Weight**: 0.08
- **Logic**: Overworked bullpen → late-inning runs

### 21. MLB Umpire Bias Signal (`mlb_umpire_bias`)
- **Category**: context
- **Sports**: MLB
- **Markets**: totals
- **Required Data**: umpire_id
- **Weight**: 0.06
- **Logic**: Umpire strike zone tendencies

### 22. Inactives Signal (`inactives`)
- **Category**: roster_news
- **Sports**: NFL, NBA, NHL, MLB, Soccer
- **Markets**: all
- **Required Data**: inactive_players
- **Weight**: 0.20
- **Logic**: Key player out → adjust team strength

### 23. CFBD Conference Signal (`cfbd_conference`)
- **Category**: matchup
- **Sports**: NCAAF
- **Markets**: all
- **Required Data**: conference
- **Weight**: 0.08
- **Logic**: Conference strength adjustments

### 24. Motivation Signal (`motivation`)
- **Category**: matchup
- **Sports**: NFL, NCAAF, NBA, NCAAB, NHL, MLB, Soccer
- **Markets**: all
- **Required Data**: playoff_implications, rivalry
- **Weight**: 0.06
- **Logic**: Playoff push / rivalry / revenge games

### 25. Combat Sports Signal (`combat_sports`)
- **Category**: matchup
- **Sports**: MMA, Boxing
- **Markets**: h2h
- **Required Data**: fighter_stats, styles
- **Weight**: 0.15
- **Logic**: Style matchups, reach, age, recent activity

### 26. Soccer Model Signal (`soccer_model`)
- **Category**: matchup
- **Sports**: Soccer
- **Markets**: h2h, totals, spreads
- **Required Data**: xG, Elo, form
- **Weight**: 0.12
- **Logic**: xG-based team strength model

### 27. Watchlist Signal (`watchlist`)
- **Category**: market_clv
- **Sports**: all
- **Markets**: all
- **Required Data**: watchlist_events
- **Weight**: 0.15
- **Logic**: Boost priority for user-defined watchlist events

---

## Integration Signals (12)

These signals combine multiple base signals for cross-cutting insights:

1. **Steam Move** (`steam_move`) - Sharp money detection
2. **RLM Detector** (`rlm_detector`) - Reverse line movement
3. **Sharp Divergence** (`sharp_divergence`) - Sharp vs public split
4. **Consensus Fade** (`consensus_fade`) - Public fading
5. **Line Freeze** (`line_freeze`) - Line not moving despite action
6. **Stale Line** (`stale_line`) - Line not updated
7. **Odds Outlier** (`odds_outlier`) - Book deviating from consensus
8. **Derivative Consistency** (`derivative_consistency`) - 1H/1Q vs full game
9. **Synthetic Hold** (`synthetic_hold`) - Book hold calculation
10. **CLV Decay** (`clv_decay`) - CLV over time
11. **Momentum** (`momentum`) - In-game momentum
12. **Volume Spike** (`volume_spike`) - Unusual betting volume

---

## Signal Registration

Signals are registered in `SIGNAL_REGISTRY` at import time. To add a new signal:

```python
from statscout.signals.registry import Signal, SignalRegistry, SIGNAL_REGISTRY

class MyCustomSignal(Signal):
    name = "my_signal"
    sports = ["basketball_nba"]
    markets = ["spreads", "totals"]
    required_data = ["my_data"]
    category = "matchup"
    weight = 0.08
    
    def compute(self, game, ctx, db):
        # Return SignalResult or None
        pass

# Register
SIGNAL_REGISTRY.register(MyCustomSignal())
```

---

## Dead Signal Cleanup

Signals with hit_rate near 50% (|hit_rate - 0.5| < threshold) are considered "dead" and can be removed:

```bash
python -m statscout.agents.cli --clean-dead-signals --dead-signal-threshold 0.02
```

This queries `v_signal_hitrate` view and unregisters signals from `SIGNAL_REGISTRY`.

---

## Ablation Studies

Run ablation to measure signal contribution:

```bash
python -m statscout.agents.cli --run-ablation --ablation-output ablation_results.json
```

Outputs JSON with PnL delta, Sharpe delta, win% delta per signal.

---

## Signal Correlation Analysis

Views for signal correlation analysis:
- `v_signal_hitrate` - Per-signal hit rate per sport/market
- `v_signal_correlation` - Co-occurrence and correlation excess

Query examples:
```sql
-- Find signals with high correlation excess
SELECT * FROM v_signal_correlation WHERE ABS(correlation_excess) > 0.15;

-- Find weak signals
SELECT * FROM v_signal_hitrate WHERE ABS(hit_rate - 0.5) < 0.02 AND bets_with_signal >= 10;
```
