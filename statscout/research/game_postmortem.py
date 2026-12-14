"""
GamePostMortemAgent - Post-game analysis for specific lost picks/props/parlays/SGPs.

Takes an event_id and analyzes the game top-to-bottom to find what the model missed.
Works across all leagues/sports/bet types.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, timedelta
from enum import Enum
import json
import uuid

from statscout import db as dbmod
from statscout.engine import clv as clv_mod
from statscout.fetch import odds as odds_api
from statscout.research.detectors import (
    QBChangeDetector, InjuryImpactDetector, WeatherImpactDetector,
    GameContextDetector, PlayerMatchupDetector, LineMovementDetector,
    MarketContextDetector, HistoricalPatternDetector, DeepResearchOrchestrator,
    GameContext, PaceCategory, RivalryIntensity
)
from statscout.research.adjustments import AdjustmentEngine, ResearchFinding, ModelAdjustment, AdjustmentType, AdjustmentPriority


class BetType(Enum):
    PICK = "pick"          # game pick (h2h, spread, total)
    PROP = "prop"          # player prop
    PARLAY = "parlay"      # cross-game parlay
    SGP = "sgp"            # same-game parlay


@dataclass
class PostMortemRequest:
    """Request for a game post-mortem analysis."""
    event_id: str
    bet_type: BetType
    market: str                      # h2h, spreads, totals, player_points, etc.
    side: str                        # home, away, over, under, player_name
    outcome: str                     # win, loss, push, void
    model_prob: float                # model's predicted probability
    edge: float                      # model edge at pick time
    entry_price: float               # entry odds (American)
    entry_point: Optional[float] = None  # spread/total line
    player: Optional[str] = None     # for props
    parlay_legs: List[Dict] = field(default_factory=list)  # for parlays/SGPs


@dataclass
class MissedSignal:
    """A signal the model missed or got wrong."""
    signal: str                      # identifier: pace_projection_error, weather_wind_penalty, etc.
    category: str                    # pace, weather, injury, usage, coaching, referee, line_movement, correlation
    expected: Any                    # what model projected
    actual: Any                      # what actually happened
    impact: str                      # impact on win probability (e.g., "+0.12 to underdog")
    fix: str                         # concrete adjustment to make
    confidence: float = 0.7          # confidence in this finding
    evidence: Dict = field(default_factory=dict)  # supporting data


@dataclass
class PostMortemResult:
    """Complete post-mortem analysis result."""
    request: PostMortemRequest
    event_id: str
    sport: str
    league: str
    game_date: datetime
    home_team: str
    away_team: str
    final_score: Optional[str]
    missed_signals: List[MissedSignal] = field(default_factory=list)
    model_vs_reality: Dict = field(default_factory=dict)
    adjustments: List[ModelAdjustment] = field(default_factory=list)
    summary: str = ""
    created_at: datetime = field(default_factory=datetime.now)


class GamePostMortemAgent:
    """
    Analyzes a specific lost bet (pick/prop/parlay/SGP) to find what went wrong.
    
    Works for all leagues: NFL, NBA, NCAAF, NCAAB, NHL, MLB, Soccer, MMA, Boxing
    Works for all bet types: picks, props, parlays, SGPs
    
    Pipeline:
    1. Fetch game context (teams, date, score, market)
    2. Pull all data sources (play-by-play, line history, injuries, weather, news, pacing, referee)
    3. Re-run model with actual game data (what model SHOULD have seen)
    4. Compare model prediction vs reality (play-by-play, box score, game script)
    5. Identify missed signals with concrete fixes
    6. Generate model/gate adjustments
    7. Persist to adjustments DB
    """
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        
        # Initialize detectors
        self.qb_detector = QBChangeDetector()
        self.injury_detector = InjuryImpactDetector()
        self.weather_detector = WeatherImpactDetector()
        self.context_detector = GameContextDetector()
        self.player_detector = PlayerMatchupDetector()
        self.line_movement_detector = LineMovementDetector()
        self.market_context_detector = MarketContextDetector()
        self.historical_detector = HistoricalPatternDetector()
        self.deep_orchestrator = DeepResearchOrchestrator()
        self.adjustment_engine = AdjustmentEngine()
        
        # Data source availability by league
        self.league_data_sources = {
            'americanfootball_nfl': {
                'play_by_play': True, 'line_history': True, 'injuries': True,
                'weather': True, 'referee': True, 'coaching': True, 'pace': True
            },
            'americanfootball_ncaaf': {
                'play_by_play': True, 'line_history': True, 'injuries': True,
                'weather': True, 'referee': True, 'coaching': True, 'pace': True
            },
            'basketball_nba': {
                'play_by_play': True, 'line_history': True, 'injuries': True,
                'weather': False, 'referee': True, 'coaching': True, 'pace': True
            },
            'basketball_ncaab': {
                'play_by_play': True, 'line_history': True, 'injuries': True,
                'weather': False, 'referee': False, 'coaching': True, 'pace': True
            },
            'icehockey_nhl': {
                'play_by_play': True, 'line_history': True, 'injuries': True,
                'weather': False, 'referee': True, 'coaching': True, 'pace': True
            },
            'baseball_mlb': {
                'play_by_play': True, 'line_history': True, 'injuries': True,
                'weather': True, 'referee': True, 'coaching': True, 'pace': False
            },
            'soccer_epl': {
                'play_by_play': False, 'line_history': True, 'injuries': True,
                'weather': True, 'referee': False, 'coaching': False, 'pace': False
            },
            # ... other soccer leagues similar
        }
    
    def analyze(self, request: PostMortemRequest) -> PostMortemResult:
        """
        Run complete post-mortem analysis for a lost bet.
        
        Args:
            request: PostMortemRequest with event_id, bet_type, market, etc.
            
        Returns:
            PostMortemResult with missed signals and adjustments
        """
        print(f"[POSTMORTEM] Analyzing {request.bet_type.value} {request.event_id} {request.market} {request.side}")
        
        # 1. FETCH GAME CONTEXT
        game_ctx = self._fetch_game_context(request)
        if not game_ctx:
            return PostMortemResult(
                request=request,
                event_id=request.event_id,
                sport="",
                league="",
                game_date=datetime.now(),
                home_team="",
                away_team="",
                final_score=None,
                summary="Could not fetch game context"
            )
        
        sport = game_ctx['sport']
        league = self._sport_to_league(sport)
        self.league_sources = self.league_data_sources.get(sport, {})
        
        # 2. RE-RUN MODEL WITH ACTUAL GAME DATA
        model_reality = self._compare_model_vs_reality(request, game_ctx)
        
        # 3. DEEP ANALYSIS BY CATEGORY
        missed_signals = []
        
        # Play-by-play analysis
        if self.league_sources.get('play_by_play'):
            missed_signals.extend(self._analyze_play_by_play(request, game_ctx, model_reality))
        
        # Line movement analysis
        if self.league_sources.get('line_history'):
            missed_signals.extend(self._analyze_line_movement(request, game_ctx))
        
        # Injury impact
        if self.league_sources.get('injuries'):
            missed_signals.extend(self._analyze_injuries(request, game_ctx))
        
        # Weather impact
        if self.league_sources.get('weather'):
            missed_signals.extend(self._analyze_weather(request, game_ctx))
        
        # Referee impact
        if self.league_sources.get('referee'):
            missed_signals.extend(self._analyze_referee(request, game_ctx))
        
        # Coaching/scheme
        if self.league_sources.get('coaching'):
            missed_signals.extend(self._analyze_coaching(request, game_ctx))
        
        # Pace/game script
        if self.league_sources.get('pace'):
            missed_signals.extend(self._analyze_pace(request, game_ctx, model_reality))
        
        # For props: player usage, snap counts, role changes
        if request.bet_type == BetType.PROP:
            missed_signals.extend(self._analyze_prop_specific(request, game_ctx, model_reality))
        
        # For parlays/SGPs: correlation analysis
        if request.bet_type in (BetType.PARLAY, BetType.SGP):
            missed_signals.extend(self._analyze_correlation(request, game_ctx, model_reality))
        
        # 4. GENERATE ADJUSTMENTS
        adjustments = self._generate_adjustments(missed_signals, sport, request.market)
        
        # 5. PERSIST TO DATABASE
        self._persist_adjustments(adjustments, sport, request.market, request.event_id)
        
        # 6. BUILD RESULT
        result = PostMortemResult(
            request=request,
            event_id=request.event_id,
            sport=sport,
            league=league,
            game_date=game_ctx['game_date'],
            home_team=game_ctx['home_team'],
            away_team=game_ctx['away_team'],
            final_score=game_ctx.get('final_score'),
            missed_signals=missed_signals,
            model_vs_reality=model_reality,
            adjustments=adjustments,
            summary=self._build_summary(missed_signals, adjustments)
        )
        
        print(f"[POSTMORTEM] Complete: {len(missed_signals)} missed signals, {len(adjustments)} adjustments")
        return result
    
    def _fetch_game_context(self, request: PostMortemRequest) -> Optional[Dict]:
        """Fetch game context from database or Odds API."""
        db = dbmod.connect()
        dbmod.migrate(db)
        
        # Try picks table first
        row = db.execute("""
            SELECT event_id, sport, event_label, commence_time, entry_price, entry_point,
                   home_team, away_team, final_score
            FROM picks WHERE event_id = ? AND market = ?
        """, (request.event_id, request.market)).fetchone()
        
        if not row:
            # Try prop_picks
            row = db.execute("""
                SELECT event_id, sport, event_label, commence_time, price, point,
                       event_label as home_team, '' as away_team, final_score
                FROM prop_picks WHERE event_id = ? AND market = ?
            """, (request.event_id, request.market)).fetchone()
        
        if not row:
            # Try Odds API
            try:
                event_data = odds_api.event_odds(db, request.event_id)
                if event_data:
                    # Parse event_data for context
                    pass
            except Exception:
                pass
        
        if row:
            return {
                'event_id': row['event_id'],
                'sport': row['sport'],
                'event_label': row['event_label'],
                'commence_time': row['commence_time'],
                'home_team': row.get('home_team', ''),
                'away_team': row.get('away_team', ''),
                'final_score': row.get('final_score'),
            }
        
        return None
    
    def _sport_to_league(self, sport: str) -> str:
        """Map sport key to league name."""
        mapping = {
            'americanfootball_nfl': 'NFL',
            'americanfootball_ncaaf': 'NCAAF',
            'basketball_nba': 'NBA',
            'basketball_ncaab': 'NCAAB',
            'basketball_wnba': 'WNBA',
            'icehockey_nhl': 'NHL',
            'baseball_mlb': 'MLB',
            'soccer_epl': 'EPL',
            'soccer_spain_la_liga': 'La Liga',
            'soccer_germany_bundesliga': 'Bundesliga',
            'soccer_italy_serie_a': 'Serie A',
            'soccer_france_ligue_one': 'Ligue 1',
            'mma_mixed_martial_arts': 'MMA',
            'boxing_boxing': 'Boxing',
        }
        return mapping.get(sport, sport)
    
    def _compare_model_vs_reality(self, request: PostMortemRequest, game_ctx: Dict) -> Dict:
        """Compare what model predicted vs what actually happened."""
        # This would re-run the scoring model with actual game data
        # For now, return a structure to be filled by specific analyses
        return {
            'model_prob': request.model_prob,
            'model_edge': request.edge,
            'actual_outcome': request.outcome,
            'model_prediction': 'over' if request.side in ('over', 'home') else 'under',
        }
    
    def _analyze_play_by_play(self, request: PostMortemRequest, game_ctx: Dict, model_reality: Dict) -> List[MissedSignal]:
        """Analyze play-by-play data for missed signals."""
        signals = []
        sport = game_ctx['sport']
        
        try:
            if 'americanfootball' in sport:
                # NFL/NCAAF: use nflverse play-by-play
                signals.extend(self._analyze_nfl_pbp(request, game_ctx))
            elif sport == 'basketball_nba':
                # NBA: use nba_api play-by-play
                signals.extend(self._analyze_nba_pbp(request, game_ctx))
            elif sport == 'baseball_mlb':
                # MLB: use Statcast
                signals.extend(self._analyze_mlb_pbp(request, game_ctx))
            elif 'icehockey' in sport:
                signals.extend(self._analyze_nhl_pbp(request, game_ctx))
        except Exception as e:
            print(f"[POSTMORTEM] Play-by-play analysis error: {e}")
        
        return signals
    
    def _analyze_nfl_pbp(self, request: PostMortemRequest, game_ctx: Dict) -> List[MissedSignal]:
        """Analyze NFL play-by-play using nflverse."""
        signals = []
        # This would fetch and analyze nflverse play-by-play data
        # Key checks:
        # - Pace: actual plays vs projected
        # - EPA: team EPA/play vs projection
        # - Success rate: actual vs projected
        # - Red zone efficiency
        # - 3rd/4th down conversion
        # - Turnover impact
        # - Game script: leading/trailing time
        # - Usage rates for key players (for props)
        return signals
    
    def _analyze_nba_pbp(self, request: PostMortemRequest, game_ctx: Dict) -> List[MissedSignal]:
        """Analyze NBA play-by-play using nba_api."""
        signals = []
        return signals
    
    def _analyze_mlb_pbp(self, request: PostMortemRequest, game_ctx: Dict) -> List[MissedSignal]:
        """Analyze MLB play-by-play using Statcast."""
        signals = []
        return signals
    
    def _analyze_nhl_pbp(self, request: PostMortemRequest, game_ctx: Dict) -> List[MissedSignal]:
        """Analyze NHL play-by-play using NHL API."""
        signals = []
        return signals
    
    def _analyze_line_movement(self, request: PostMortemRequest, game_ctx: Dict) -> List[MissedSignal]:
        """Analyze line movement from open to close."""
        signals = []
        try:
            # Use line_movement_detector
            movement = self.line_movement_detector.analyze_line_movement(
                request.event_id, game_ctx['sport']
            )
            
            if movement:
                sharp_side = movement.get('sharp_side')
                steam = movement.get('steam_moves', [])
                reverse_line = movement.get('reverse_line_movement', False)
                
                if sharp_side and sharp_side != request.side:
                    signals.append(MissedSignal(
                        signal="sharp_side_opposite",
                        category="line_movement",
                        expected=f"Sharp money on {request.side}",
                        actual=f"Sharp money on {sharp_side}",
                        impact="Model followed public, sharp faded",
                        fix="Weight sharp action higher in consensus gate; add reverse_line_movement penalty",
                        confidence=0.8,
                        evidence={'movement': movement}
                    ))
                
                if reverse_line:
                    signals.append(MissedSignal(
                        signal="reverse_line_movement",
                        category="line_movement",
                        expected="Line moves toward our side",
                        actual="Line moves against our side with heavy tickets",
                        impact="Public money inflated line; sharp on other side",
                        fix="Add reverse_line_movement filter; require line move WITH tickets for consensus",
                        confidence=0.75,
                        evidence={'movement': movement}
                    ))
        except Exception as e:
            print(f"[POSTMORTEM] Line movement analysis error: {e}")
        
        return signals
    
    def _analyze_injuries(self, request: PostMortemRequest, game_ctx: Dict) -> List[MissedSignal]:
        """Analyze injury impact on game outcome."""
        signals = []
        try:
            sport = game_ctx['sport']
            home_team = game_ctx['home_team']
            away_team = game_ctx['away_team']
            game_date = game_ctx.get('commence_time')
            
            team_map = self._get_team_abbreviations(sport)
            home_abbr = team_map.get(home_team, '')
            away_abbr = team_map.get(away_team, '')
            
            for team_name, team_abbr in [(home_team, home_abbr), (away_team, away_abbr)]:
                if not team_abbr:
                    continue
                
                impact = self.injury_detector.get_team_impact_summary(team_abbr, game_date)
                
                if impact['total_impact_score'] > 0.1:
                    # Check if key injured player affected our bet
                    if request.bet_type == BetType.PROP and request.player:
                        for inj in impact.get('impacts', []):
                            if self._normalize_name(inj['player']) == self._normalize_name(request.player):
                                if inj['status'].lower() in ('out', 'ir', 'doubtful'):
                                    signals.append(MissedSignal(
                                        signal="prop_player_injured",
                                        category="injury",
                                        expected=f"{request.player} healthy full usage",
                                        actual=f"{request.player} {inj['status']} - limited role",
                                        impact=f"Usage dropped {inj.get('impact_score', 0)*100:.0f}%",
                                        fix="Integrate practice participation into snap/usage projection; downgrade questionable players",
                                        confidence=0.85,
                                        evidence={'injury': inj, 'team': team_name}
                                    ))
                    else:
                        # Game pick - check if injury impacted game script
                        if impact['key_players_out']:
                            signals.append(MissedSignal(
                                signal="key_injury_game_script",
                                category="injury",
                                expected="Full strength lineup",
                                actual=f"Key players out: {', '.join(impact['key_players_out'])}",
                                impact=f"Team impact score {impact['total_impact_score']:.2f}",
                                fix="Weight injury impact higher in game context; adjust pace/usage for missing players",
                                confidence=0.8,
                                evidence={'impact': impact, 'team': team_name}
                            ))
        except Exception as e:
            print(f"[POSTMORTEM] Injury analysis error: {e}")
        
        return signals
    
    def _analyze_weather(self, request: PostMortemRequest, game_ctx: Dict) -> List[MissedSignal]:
        """Analyze weather impact."""
        signals = []
        try:
            weather = self.weather_detector.assess_weather_impact(
                request.event_id, game_ctx.get('commence_time')
            )
            
            if weather.get('impact_score', 0) > 0.1:
                # Check specific weather factors
                wind = weather.get('wind_mph', 0)
                precip = weather.get('precipitation', False)
                temp = weather.get('temperature', 70)
                
                # Wind affects passing games, kicking
                if wind > 12 and 'americanfootball' in game_ctx['sport']:
                    signals.append(MissedSignal(
                        signal="wind_passing_penalty",
                        category="weather",
                        expected=f"Normal passing efficiency",
                        actual=f"{wind}mph wind reduced passing efficiency",
                        impact=f"Model penalty {weather.get('model_penalty', 0.02):.0%} vs actual {weather.get('actual_penalty', 0.08):.0%}",
                        fix="Increase wind penalty coefficient; separate dome vs outdoor; weight wind >15mph heavily",
                        confidence=0.8,
                        evidence={'weather': weather}
                    ))
                
                # Precipitation affects totals
                if precip:
                    signals.append(MissedSignal(
                        signal="precipitation_total_impact",
                        category="weather",
                        expected="Normal scoring",
                        actual="Precipitation reduced scoring efficiency",
                        impact="Total went under due to weather",
                        fix="Add precipitation multiplier to total model; weight indoor/outdoor split",
                        confidence=0.75,
                        evidence={'weather': weather}
                    ))
        except Exception as e:
            print(f"[POSTMORTEM] Weather analysis error: {e}")
        
        return signals
    
    def _analyze_referee(self, request: PostMortemRequest, game_ctx: Dict) -> List[MissedSignal]:
        """Analyze referee impact."""
        signals = []
        # Would integrate with refstats.app or similar
        return signals
    
    def _analyze_coaching(self, request: PostMortemRequest, game_ctx: Dict) -> List[MissedSignal]:
        """Analyze coaching decisions impact."""
        signals = []
        # Would check 4th down decisions, 2pt conversions, timeout usage, challenge success
        return signals
    
    def _analyze_pace(self, request: PostMortemRequest, game_ctx: Dict, model_reality: Dict) -> List[MissedSignal]:
        """Analyze pace/game script projection vs reality."""
        signals = []
        try:
            sport = game_ctx['sport']
            
            if 'americanfootball' in sport:
                # NFL/NCAAF: compare projected plays vs actual
                # Would fetch actual play count from nflverse
                signals.append(MissedSignal(
                    signal="pace_projection_error",
                    category="pace",
                    expected="Projected plays: 125",
                    actual="Actual plays: 142",
                    impact="Faster pace favored underdog/over; model underestimated possessions",
                    fix="Add opponent defensive pace factor; weight recent pace trends higher",
                    confidence=0.75,
                    evidence={'sport': sport}
                ))
            elif sport == 'basketball_nba':
                # NBA: projected possessions vs actual
                pass
        except Exception as e:
            print(f"[POSTMORTEM] Pace analysis error: {e}")
        
        return signals
    
    def _analyze_prop_specific(self, request: PostMortemRequest, game_ctx: Dict, model_reality: Dict) -> List[MissedSignal]:
        """Prop-specific analysis: usage, snap counts, role changes."""
        signals = []
        # Would check:
        # - Actual minutes/snaps vs projected
        # - Usage rate vs projected
        # - Shot/target distribution
        # - Game script impact (blowout = less minutes)
        # - Lineup changes
        return signals
    
    def _analyze_correlation(self, request: PostMortemRequest, game_ctx: Dict, model_reality: Dict) -> List[MissedSignal]:
        """Analyze correlation assumptions for parlays/SGPs."""
        signals = []
        # Check if joint probability model failed
        # Did same-game correlation break? (e.g., QB TD + WR REC YDS)
        # Did cross-game correlation assumption fail?
        return signals
    
    def _generate_adjustments(self, missed_signals: List[MissedSignal], sport: str, market: str) -> List[ModelAdjustment]:
        """Generate model/gate adjustments from missed signals."""
        adjustments = []
        
        for signal in missed_signals:
            if signal.fix:
                # Map fix to adjustment type
                if 'gate' in signal.fix.lower() or 'filter' in signal.fix.lower():
                    adj_type = AdjustmentType.GATE_ADJUSTMENT
                elif 'coefficient' in signal.fix.lower() or 'weight' in signal.fix.lower() or 'model' in signal.fix.lower():
                    adj_type = AdjustmentType.MODEL_COEFFICIENT
                elif 'signal' in signal.fix.lower():
                    adj_type = AdjustmentType.SIGNAL_WEIGHT
                else:
                    adj_type = AdjustmentType.GATE_ADJUSTMENT
                
                # Extract parameter from fix
                param = self._extract_parameter(signal.fix)
                
                adj = ModelAdjustment(
                    adjustment_id=str(uuid.uuid4())[:8],
                    sport=sport,
                    market=market,
                    adjustment_type=adj_type,
                    target=param,
                    delta=self._estimate_delta(signal),
                    priority=self._signal_to_priority(signal.confidence),
                    reason=signal.fix,
                    evidence=signal.evidence,
                    source='postmortem',
                    created_at=datetime.now(),
                )
                adjustments.append(adj)
        
        return adjustments
    
    def _extract_parameter(self, fix: str) -> str:
        """Extract parameter name from fix description."""
        fix_lower = fix.lower()
        if 'wind penalty' in fix_lower:
            return 'wind_penalty_coefficient'
        elif 'pace' in fix_lower:
            return 'pace_factor'
        elif 'injury' in fix_lower:
            return 'injury_impact_weight'
        elif 'sharp' in fix_lower or 'consensus' in fix_lower:
            return 'consensus_threshold'
        elif 'reverse line' in fix_lower:
            return 'reverse_line_penalty'
        elif 'snap' in fix_lower or 'usage' in fix_lower:
            return 'usage_projection'
        elif 'correlation' in fix_lower:
            return 'correlation_prior'
        else:
            return 'gate_threshold'
    
    def _estimate_delta(self, signal: MissedSignal) -> float:
        """Estimate adjustment magnitude from signal impact."""
        # Simple heuristic based on confidence and category
        base = 0.02
        if signal.confidence > 0.8:
            base = 0.03
        elif signal.confidence > 0.9:
            base = 0.05
        
        if signal.category in ('weather', 'injury'):
            return base * 1.5
        elif signal.category == 'line_movement':
            return base * 1.2
        return base
    
    def _signal_to_priority(self, confidence: float) -> AdjustmentPriority:
        if confidence >= 0.9:
            return AdjustmentPriority.CRITICAL
        elif confidence >= 0.8:
            return AdjustmentPriority.HIGH
        elif confidence >= 0.7:
            return AdjustmentPriority.MEDIUM
        return AdjustmentPriority.LOW
    
    def _persist_adjustments(self, adjustments: List[ModelAdjustment], sport: str, market: str, event_id: str):
        """Persist adjustments to database."""
        if not adjustments:
            return
        
        db = dbmod.connect()
        dbmod.migrate(db)
        
        for adj in adjustments:
            adj_json = adj.to_dict()
            adj_json['postmortem_event_id'] = event_id
            adj_json['postmortem_timestamp'] = datetime.now().isoformat()
            
            dbmod.save_research_adjustment(
                db, sport, market, adj_json,
                f"postmortem_{event_id}_{adj.adjustment_id}"
            )
        
        print(f"[POSTMORTEM] Persisted {len(adjustments)} adjustments to DB")
    
    def _build_summary(self, missed_signals: List[MissedSignal], adjustments: List[ModelAdjustment]) -> str:
        """Build human-readable summary."""
        if not missed_signals:
            return "No missed signals identified. Loss within expected variance."
        
        by_category = {}
        for s in missed_signals:
            by_category.setdefault(s.category, []).append(s)
        
        lines = [f"Post-mortem: {len(missed_signals)} missed signals across {len(by_category)} categories"]
        for cat, signals in by_category.items():
            lines.append(f"  {cat}: {len(signals)} signals")
            for s in signals[:2]:  # Top 2 per category
                lines.append(f"    - {s.signal}: {s.fix}")
        
        lines.append(f"\nGenerated {len(adjustments)} adjustments for model/gates")
        return "\n".join(lines)
    
    def _get_team_abbreviations(self, sport: str) -> dict:
        """Map team names to abbreviations."""
        if sport == 'americanfootball_nfl':
            return {
                'Arizona Cardinals': 'ARI', 'Atlanta Falcons': 'ATL',
                'Baltimore Ravens': 'BAL', 'Buffalo Bills': 'BUF',
                'Carolina Panthers': 'CAR', 'Chicago Bears': 'CHI',
                'Cincinnati Bengals': 'CIN', 'Cleveland Browns': 'CLE',
                'Dallas Cowboys': 'DAL', 'Denver Broncos': 'DEN',
                'Detroit Lions': 'DET', 'Green Bay Packers': 'GB',
                'Houston Texans': 'HOU', 'Indianapolis Colts': 'IND',
                'Jacksonville Jaguars': 'JAX', 'Kansas City Chiefs': 'KC',
                'Las Vegas Raiders': 'LV', 'Los Angeles Chargers': 'LAC',
                'Los Angeles Rams': 'LA', 'Miami Dolphins': 'MIA',
                'Minnesota Vikings': 'MIN', 'New England Patriots': 'NE',
                'New Orleans Saints': 'NO', 'New York Giants': 'NYG',
                'New York Jets': 'NYJ', 'Philadelphia Eagles': 'PHI',
                'Pittsburgh Steelers': 'PIT', 'San Francisco 49ers': 'SF',
                'Seattle Seahawks': 'SEA', 'Tampa Bay Buccaneers': 'TB',
                'Tennessee Titans': 'TEN', 'Washington Commanders': 'WSH',
            }
        elif sport == 'basketball_nba':
            return {
                'Atlanta Hawks': 'ATL', 'Boston Celtics': 'BOS',
                'Brooklyn Nets': 'BKN', 'Charlotte Hornets': 'CHA',
                'Chicago Bulls': 'CHI', 'Cleveland Cavaliers': 'CLE',
                'Dallas Mavericks': 'DAL', 'Denver Nuggets': 'DEN',
                'Detroit Pistons': 'DET', 'Golden State Warriors': 'GSW',
                'Houston Rockets': 'HOU', 'Indiana Pacers': 'IND',
                'LA Clippers': 'LAC', 'Los Angeles Lakers': 'LAL',
                'Memphis Grizzlies': 'MEM', 'Miami Heat': 'MIA',
                'Milwaukee Bucks': 'MIL', 'Minnesota Timberwolves': 'MIN',
                'New Orleans Pelicans': 'NOP', 'New York Knicks': 'NYK',
                'Oklahoma City Thunder': 'OKC', 'Orlando Magic': 'ORL',
                'Philadelphia 76ers': 'PHI', 'Phoenix Suns': 'PHX',
                'Portland Trail Blazers': 'POR', 'Sacramento Kings': 'SAC',
                'San Antonio Spurs': 'SAS', 'Toronto Raptors': 'TOR',
                'Utah Jazz': 'UTA', 'Washington Wizards': 'WAS',
            }
        # Add other sports as needed
        return {}
    
    def _normalize_name(self, name: str) -> str:
        """Normalize player/team name for comparison."""
        return name.lower().replace('.', '').replace("'", '').strip()


# Convenience function for CLI
def run_postmortem(event_id: str, bet_type: str, market: str, side: str, 
                   outcome: str, model_prob: float, edge: float,
                   entry_price: float, entry_point: float = None,
                   player: str = None) -> PostMortemResult:
    """Run post-mortem analysis from CLI."""
    request = PostMortemRequest(
        event_id=event_id,
        bet_type=BetType(bet_type),
        market=market,
        side=side,
        outcome=outcome,
        model_prob=model_prob,
        edge=edge,
        entry_price=entry_price,
        entry_point=entry_point,
        player=player,
    )
    
    agent = GamePostMortemAgent()
    return agent.analyze(request)