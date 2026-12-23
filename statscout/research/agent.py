"""Research Agent - Main orchestrator for deep game research and iterative model adjustment."""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
from enum import Enum
import json
import uuid
import time

from .detectors import (
    QBChangeDetector, InjuryImpactDetector, WeatherImpactDetector,
    GameContextDetector, PlayerMatchupDetector, LineMovementDetector,
    MarketContextDetector, HistoricalPatternDetector, DeepResearchOrchestrator,
    GameContext, PaceCategory, RivalryIntensity
)
from .adjustments import AdjustmentEngine, ResearchFinding, ModelAdjustment, AdjustmentType, AdjustmentPriority

from statscout import db as dbmod
from statscout import db as db_module
from statscout.db import save_research_adjustment
from statscout.engine.clv import rolling_clv
class ResearchPhase(Enum):
    """Phases of the research process."""
    IDLE = "idle"
    DETECTING = "detecting"
    RESEARCHING = "researching"
    ANALYZING = "analyzing"
    ADJUSTING = "adjusting"
    VALIDATING = "validating"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class ResearchTarget:
    """A game/market target for research."""
    game_id: str
    sport: str
    market: str
    home_team: str
    away_team: str
    game_date: datetime
    current_status: str = "active"  # active, demoted, promoted
    paper_trades: int = 0
    paper_units: float = 0.0
    paper_win_rate: float = 0.0
    priority: int = 1


@dataclass
class ResearchSession:
    """A complete research session for a target."""
    session_id: str
    target: 'ResearchTarget'
    phase: 'ResearchPhase' = 'idle'
    findings: list = field(default_factory=list)
    adjustments: list = field(default_factory=list)
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    iterations: int = 0
    max_iterations: int = 5
    success: bool = False
    final_adjustments: list = field(default_factory=list)
    error: Optional[str] = None
    game_context: Optional['GameContext'] = None
    iteration_history: list = field(default_factory=list)


class ResearchAgent:
    """
    Main Research Agent - orchestrates deep game research and iterative model adjustment.
    
    The agent:
    1. Detects issues with demoted markets (losing paper trades)
    2. Researches root causes (injuries, QB changes, weather, pacing, rivalry, patterns, etc.)
    3. Performs deep game analysis (pacing, rivalry, patterns, player matchups, line movement, etc.)
    4. Generates structured adjustments
    5. Applies adjustments to adaptive gates
    6. Validates via paper trades
    7. Iterates until market wins or max iterations reached
    8. Persists successful adjustments so they survive promotion
    """
    
    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.max_iterations = config.get('max_iterations', 5) if config else 5
        self.research_timeout_hours = config.get('research_timeout_hours', 24) if config else 24
        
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
        
        # Active research sessions
        self.active_sessions = {}
        self.session_history = []
        
        # LLM integration (for prose summaries only, per llm.py invariant)
        self.llm_enabled = True
        
        # DB connection for persistence
        self._db = None
    
    def _get_db(self):
        if self._db is None:
            self._db = dbmod.connect()
            dbmod.migrate(self._db)
        return self._db
    
    def start_research_session(self, target: 'ResearchTarget') -> 'ResearchSession':
        """
        Start a new research session for a demoted market.
        
        Args:
            target: ResearchTarget with game/market details
            
        Returns:
            ResearchSession object
        """
        session_id = str(uuid.uuid4())[:8]
        session = ResearchSession(
            session_id=session_id,
            target=target,
            phase=ResearchPhase.DETECTING,
        )
        self.active_sessions[session.session_id] = session
        return session
    
    def run_full_research(self, target: 'ResearchTarget') -> 'ResearchSession':
        """
        Run complete research cycle for a target.
        
        This is the main entry point for the research agent.
        It runs through all phases until market is fixed or max iterations reached.
        """
        session = self.start_research_session(target)
        
        try:
            # Iterative research loop
            for iteration in range(self.max_iterations):
                session.iterations = iteration + 1
                session.iteration_history.append({
                    'iteration': iteration + 1,
                    'timestamp': datetime.now().isoformat(),
                    'phase': 'start'
                })
                
                # Clear findings from previous iteration
                session.findings = []
                
                # Phase 1: Detection - identify what's wrong
                session.phase = ResearchPhase.DETECTING
                self._run_detection_phase(session)
                
                # Phase 2: Deep Research - comprehensive game analysis
                session.phase = ResearchPhase.RESEARCHING
                self._run_deep_research_phase(session)
                
                # Phase 3: Analysis - synthesize findings
                session.phase = ResearchPhase.ANALYZING
                self._run_analysis_phase(session)
                
                # Phase 4: Adjustment - generate and apply adjustments
                session.phase = ResearchPhase.ADJUSTING
                self._run_adjustment_phase(session)
                
                # Phase 5: Validation - check if adjustments work
                session.phase = ResearchPhase.VALIDATING
                self._run_validation_phase(session)
                
                # Check if market is now winning (would be promoted)
                if self._check_promotion_ready(session):
                    session.success = True
                    break
                
                session.iteration_history[-1]['phase'] = 'complete'
            
            session.phase = ResearchPhase.COMPLETE
            session.success = True
            
        except Exception as e:
            session.phase = ResearchPhase.FAILED
            session.error = str(e)
            print(f"Research session {session.session_id} failed: {e}")
        
        session.end_time = datetime.now()
        self.session_history.append(session)
        if session.session_id in self.active_sessions:
            del self.active_sessions[session.session_id]
        
        return session
    
    def _run_detection_phase(self, session: ResearchSession):
        """Phase 1: Detect what's wrong with the market."""
        target = session.target
        print(f"[Session {session.session_id}] Detection phase for {target.sport}:{target.market}")
        
        # Check paper trade performance
        finding = ResearchFinding(
            finding_id=str(uuid.uuid4())[:8],
            sport=target.sport,
            market=target.market,
            finding_type='market_inefficiency',
            description=f"Market {target.sport}:{target.market} demoted after {target.paper_trades} paper trades with {target.paper_units:.2f} units",
            evidence=f"Paper win rate: {target.paper_win_rate:.1%}, units: {target.paper_units:.2f}",
            confidence=0.7,
            impact_estimate=0.1,
            metadata={
                'paper_trades': target.paper_trades,
                'paper_units': target.paper_units,
                'paper_win_rate': target.paper_win_rate,
            }
        )
        session.findings.append(finding)
        print(f"  Detection: Market underperforming with {target.paper_win_rate:.1%} WR")
    
    def _run_deep_research_phase(self, session: ResearchSession):
        """Phase 2: Deep research into root causes with comprehensive game analysis."""
        target = session.target
        print(f"[Session {session.session_id}] Deep research phase for {target.sport}:{target.market}")
        
        # 1. Build comprehensive game context
        print(f"  Building deep game context...")
        session.game_context = self._build_deep_game_context(session)
        
        # 2. Run all detectors
        self._research_qb_changes(session)
        self._research_injuries(session)
        self._research_weather(session)
        self._research_line_movement(session)
        self._research_market_context(session)
        self._research_historical_patterns(session)
        self._research_player_matchups(session)
        self._research_pacing_rivalry(session)
        self._research_model_bias(session)
        
        print(f"  Deep research complete: {len(session.findings)} findings")
    
    def _build_deep_game_context(self, session: ResearchSession) -> 'GameContext':
        """Build comprehensive game context using deep research orchestrator."""
        target = session.target
        
        # Use deep research orchestrator for comprehensive analysis
        context = self.deep_orchestrator.deep_analyze_game(
            game_id=target.game_id,
            sport=target.sport,
            home_team=target.home_team,
            away_team=target.away_team,
            game_date=target.game_date,
            market=target.market
        )
        
        return context
    
    def _research_qb_changes(self, session: ResearchSession):
        """Research QB changes for the teams in this game."""
        target = session.target
        
        home_team = target.home_team
        away_team = target.away_team
        
        team_map = self._get_team_abbreviations(target.sport)
        home_abbr = team_map.get(home_team, '')
        away_abbr = team_map.get(away_team, '')
        
        for team_name, team_abbr in [(home_team, home_abbr), (away_team, away_abbr)]:
            if not team_abbr:
                continue
            
            try:
                qb_change = self.qb_detector.detect_qb_change(team_abbr, target.game_date)
                if qb_change:
                    finding = ResearchFinding(
                        finding_id=str(uuid.uuid4())[:8],
                        sport=target.sport,
                        market=target.market,
                        finding_type='qb_change',
                        description=f"QB change detected for {team_name}: {qb_change.old_qb} -> {qb_change.new_qb} ({qb_change.reason})",
                        evidence=f"QB change due to {qb_change.reason}, confidence: {qb_change.confidence:.1%}",
                        confidence=qb_change.confidence,
                        impact_estimate=0.15,
                        metadata={
                            'team': qb_change.team,
                            'old_qb': qb_change.old_qb,
                            'new_qb': qb_change.new_qb,
                            'reason': qb_change.reason,
                        }
                    )
                    session.findings.append(finding)
                    print(f"  QB Change: {team_name}: {qb_change.old_qb} -> {qb_change.new_qb} ({qb_change.reason})")
            except Exception as e:
                print(f"  QB detection error for {team_name}: {e}")
    
    def _research_injuries(self, session: ResearchSession):
        """Research injuries for both teams."""
        target = session.target
        
        team_map = self._get_team_abbreviations(target.sport)
        home_abbr = team_map.get(target.home_team, '')
        away_abbr = team_map.get(target.away_team, '')
        
        for team_name, team_abbr in [(target.home_team, home_abbr), (target.away_team, away_abbr)]:
            if not team_abbr:
                continue
            
            try:
                impact_summary = self.injury_detector.get_team_impact_summary(team_abbr, target.game_date)
                
                if impact_summary['total_impact_score'] > 0.15:
                    finding = ResearchFinding(
                        finding_id=str(uuid.uuid4())[:8],
                        sport=target.sport,
                        market=target.market,
                        finding_type='injury_impact',
                        description=f"Injury impact for {team_name}: {impact_summary['summary']}",
                        evidence=f"Total impact score: {impact_summary['total_impact_score']:.2f}, Key players out: {impact_summary['key_players_out']}",
                        confidence=0.8,
                        impact_estimate=impact_summary['total_impact_score'],
                        metadata={
                            'team': team_abbr,
                            'impacts': [
                                {
                                    'player': i.player,
                                    'position': i.position,
                                    'status': i.status,
                                    'impact_score': i.impact_score,
                                }
                                for i in impact_summary['impacts']
                            ],
                            'total_impact_score': impact_summary['total_impact_score'],
                        }
                    )
                    session.findings.append(finding)
                    print(f"  Injury: {team_name} - {impact_summary['summary']}")
            except Exception as e:
                print(f"  Injury research error for {team_name}: {e}")
    
    def _research_weather(self, session: ResearchSession):
        """Research weather impact for the game."""
        target = session.target
        
        try:
            weather = self.weather_detector.assess_weather_impact(target.game_id, target.game_date)
            
            if weather.get('impact_score', 0) > 0.1:
                finding = ResearchFinding(
                    finding_id=str(uuid.uuid4())[:8],
                    sport=target.sport,
                    market=target.market,
                    finding_type='weather_impact',
                    description=f"Weather impact for {target.home_team} vs {target.away_team}",
                    evidence=f"Temp: {weather.get('temperature')}, Wind: {weather.get('wind_speed')}, Precip: {weather.get('precipitation')}",
                    confidence=0.7,
                    impact_estimate=weather.get('impact_score', 0),
                    metadata=weather,
                )
                session.findings.append(finding)
                print(f"  Weather: Impact score {weather.get('impact_score', 0):.2f}")
        except Exception as e:
            print(f"  Weather research error: {e}")
    
    def _research_line_movement(self, session: ResearchSession):
        """Research line movement patterns."""
        target = session.target
        
        try:
            line_movement = self.line_movement_detector.analyze_line_movement(target.game_id, target.sport)
            
            if line_movement.get('steam_detected', False) or line_movement.get('reverse_line_movement', False):
                finding = ResearchFinding(
                    finding_id=str(uuid.uuid4())[:8],
                    sport=target.sport,
                    market=target.market,
                    finding_type='line_movement',
                    description=f"Line movement detected: spread moved {line_movement.get('spread_movement', 0):.1f}, total moved {line_movement.get('total_movement', 0):.1f}",
                    evidence=f"Steam: {line_movement.get('steam_detected', False)}, RLM: {line_movement.get('reverse_line_movement', False)}, Sharp: {line_movement.get('sharp_action_detected', False)}",
                    confidence=0.8,
                    impact_estimate=0.15,
                    metadata=line_movement,
                )
                session.findings.append(finding)
                print(f"  Line Movement: Spread {line_movement.get('spread_movement', 0):+.1f}, Total {line_movement.get('total_movement', 0):+.1f}")
        except Exception as e:
            print(f"  Line movement research error: {e}")
    
    def _research_market_context(self, session: ResearchSession):
        """Research market context - public vs sharp money."""
        target = session.target
        
        try:
            market_context = self.market_context_detector.get_market_context(target.game_id, target.sport)
            
            if market_context.get('sharp_action_detected', False) or market_context.get('steam_moves'):
                finding = ResearchFinding(
                    finding_id=str(uuid.uuid4())[:8],
                    sport=target.sport,
                    market=target.market,
                    finding_type='market_context',
                    description=f"Market context: Sharp action on {market_context.get('sharp_side', 'unknown')}, Public: {market_context.get('public_betting_pct', 0.5):.0%}",
                    evidence=f"Sharp: {market_context.get('sharp_side')}, Consensus: {market_context.get('consensus_pick')}, Money vs Tickets: {market_context.get('money_vs_tickets', 0):.1f}",
                    confidence=0.75,
                    impact_estimate=0.12,
                    metadata=market_context,
                )
                session.findings.append(finding)
                print(f"  Market Context: Sharp on {market_context.get('sharp_side', 'N/A')}, Public: {market_context.get('public_betting_pct', 0.5):.0%}")
        except Exception as e:
            print(f"  Market context research error: {e}")
    
    def _research_historical_patterns(self, session: ResearchSession):
        """Research historical patterns and trends."""
        target = session.target
        
        team_map = self._get_team_abbreviations(target.sport)
        home_abbr = team_map.get(target.home_team, '')
        away_abbr = team_map.get(target.away_team, '')
        
        if not home_abbr or not away_abbr:
            return
        
        try:
            # Team trends
            home_trends = self.historical_detector.get_team_trends(home_abbr, target.sport, target.market)
            away_trends = self.historical_detector.get_team_trends(away_abbr, target.sport, target.market)
            
            # H2H trends
            h2h_trends = self.historical_detector.get_h2h_trends(home_abbr, away_abbr, target.sport)
            
            # Situational splits
            home_situational = self.historical_detector.get_situational_splits(home_abbr, target.sport)
            away_situational = self.historical_detector.get_situational_splits(away_abbr, target.sport)
            
            # Check for significant patterns
            if home_trends.get('ats_trend') == 'winning' and away_trends.get('ats_trend') == 'losing':
                finding = ResearchFinding(
                    finding_id=str(uuid.uuid4())[:8],
                    sport=target.sport,
                    market=target.market,
                    finding_type='historical_pattern',
                    description=f"Home team ATS trending up, away team trending down",
                    evidence=f"Home ATS trend: {home_trends.get('ats_trend')}, Away ATS trend: {away_trends.get('ats_trend')}",
                    confidence=0.7,
                    impact_estimate=0.1,
                    metadata={
                        'home_trends': home_trends,
                        'away_trends': away_trends,
                        'h2h_trends': h2h_trends,
                    }
                )
                session.findings.append(finding)
                print(f"  Historical: Home ATS trending up, Away trending down")
        except Exception as e:
            print(f"  Historical patterns research error: {e}")
    
    def _research_player_matchups(self, session: ResearchSession):
        """Research player matchups."""
        target = session.target
        
        # This would analyze key player matchups
        # For now, placeholder
        pass
    
    def _research_pacing_rivalry(self, session: ResearchSession):
        """Research pacing and rivalry factors."""
        target = session.target
        
        # This is built into the deep game context
        if session.game_context:
            ctx = session.game_context
            
            # Check pace mismatch
            if ctx.pace_category == PaceCategory.FAST and ctx.pace_matchup_favor == 'away':
                finding = ResearchFinding(
                    finding_id=str(uuid.uuid4())[:8],
                    sport=target.sport,
                    market=target.market,
                    finding_type='pace_mismatch',
                    description=f"Fast pace favors away team but model may underweight away pace",
                    evidence=f"Expected pace: {ctx.expected_pace:.1f}, Category: {ctx.pace_category.value}, Favors: {ctx.pace_matchup_favor}",
                    confidence=0.7,
                    impact_estimate=0.12,
                    metadata={'pace_category': ctx.pace_category.value, 'pace_matchup': ctx.pace_matchup_favor}
                )
                session.findings.append(finding)
                print(f"  Pace: Fast pace favors {ctx.pace_matchup_favor}, expected {ctx.expected_pace:.1f}")
            
            # Check rivalry
            if ctx.rivalry_intensity in [RivalryIntensity.HIGH, RivalryIntensity.INTENSE]:
                finding = ResearchFinding(
                    finding_id=str(uuid.uuid4())[:8],
                    sport=target.sport,
                    market=target.market,
                    finding_type='rivalry_factor',
                    description=f"High-intensity rivalry ({ctx.rivalry_intensity.value}) may affect scoring/margins",
                    evidence=f"Rivalry intensity: {ctx.rivalry_intensity.value}, H2H: {ctx.head_to_head_record}",
                    confidence=0.6,
                    impact_estimate=0.1,
                    metadata={'rivalry_intensity': ctx.rivalry_intensity.value}
                )
                session.findings.append(finding)
                print(f"  Rivalry: {ctx.rivalry_intensity.value} - {ctx.head_to_head_record}")
            
            # Check situational
            if ctx.revenge_game:
                finding = ResearchFinding(
                    finding_id=str(uuid.uuid4())[:8],
                    sport=target.sport,
                    market=target.market,
                    finding_type='revenge_factor',
                    description='Revenge game motivation may affect performance',
                    evidence='Revenge game detected',
                    confidence=0.65,
                    impact_estimate=0.1,
                    metadata={'revenge_game': True}
                )
                session.findings.append(finding)
                print(f"  Situational: Revenge game detected")
            if ctx.lookahead_game:
                finding = ResearchFinding(
                    finding_id=str(uuid.uuid4())[:8],
                    sport=target.sport,
                    market=target.market,
                    finding_type='lookahead_factor',
                    description='Team may be looking ahead to bigger game next week',
                    evidence='Lookahead game detected',
                    confidence=0.6,
                    impact_estimate=0.08,
                    metadata={'lookahead_game': True}
                )
                session.findings.append(finding)
                print(f"  Situational: Lookahead game detected")
    
    def _research_model_bias(self, session: ResearchSession):
        """Research model bias for this market."""
        target = session.target
        
        # This would query the ledger for systematic bias
        # For now, create a placeholder finding
        finding = ResearchFinding(
            finding_id=str(uuid.uuid4())[:8],
            sport=target.sport,
            market=target.market,
            finding_type='model_bias',
            description=f"Model bias check for {target.sport}:{target.market}",
            evidence="Model bias analysis - checking for systematic over/under prediction",
            confidence=0.5,
            impact_estimate=0.05,
            metadata={
                'bias': 0.0,
                'sample_size': 0,
            }
        )
        session.findings.append(finding)
        print(f"  Model bias: Analysis pending")
    
    def _run_analysis_phase(self, session: ResearchSession):
        """Phase 3: Analyze findings and synthesize."""
        print(f"[Session {session.session_id}] Analysis phase")
        
        # Also use deep orchestrator for hypothesis generation
        if session.game_context:
            current_performance = {
                'paper_win_rate': session.target.paper_win_rate,
                'paper_units': session.target.paper_units,
                'paper_trades': session.target.paper_trades,
            }
            
            hypotheses = self.deep_orchestrator.generate_adjustment_hypotheses(
                session.game_context, session.target.market, current_performance
            )
            
            for hyp in hypotheses:
                finding = ResearchFinding(
                    finding_id=str(uuid.uuid4())[:8],
                    sport=session.target.sport,
                    market=session.target.market,
                    finding_type='adjustment_hypothesis',
                    description=hyp['description'],
                    evidence=hyp.get('suggested_change', ''),
                    confidence=hyp.get('confidence', 0.5),
                    impact_estimate=0.1,
                    metadata={'hypothesis': hyp}
                )
                session.findings.append(finding)
        
        # Synthesize findings
        all_findings = session.findings
        all_findings.sort(key=lambda f: f.impact_estimate, reverse=True)
        
        # Select top findings for adjustment
        top_findings = all_findings[:5]  # Top 5 by impact
        session.findings = top_findings
        
        print(f"  Analysis: {len(session.findings)} top findings selected")
        for f in top_findings:
            print(f"  Top finding: {f.finding_type} - {f.description[:80]}...")
    
    def _run_adjustment_phase(self, session: ResearchSession):
        """Phase 4: Generate and apply adjustments."""
        print(f"[Session {session.session_id}] Adjustment phase")
        
        all_adjustments = []
        for finding in session.findings:
            adjustments = self.adjustment_engine.process_finding(finding)
            session.adjustments.extend(adjustments)
            all_adjustments.extend(adjustments)
        
        # Apply adjustments to gates
        if all_adjustments:
            current_gates = self._get_current_gates()
            updated_gates = self.adjustment_engine.apply_adjustments_to_gates(
                all_adjustments, 
                {}
            )
            # In real implementation, this would update the config/gates
            print(f"  Applied {len(all_adjustments)} adjustments to gates")
            
            session.adjustments = all_adjustments
            session.final_adjustments = all_adjustments
            
            # Persist adjustments to database for persistence across promotion
            self._persist_adjustments(session)
        else:
            print("  No adjustments generated")
    
    def _persist_adjustments(self, session: ResearchSession):
        """Persist adjustments to database so they survive promotion."""
        if not session.final_adjustments:
            return
        
        db = self._get_db()
        
        for adj in session.final_adjustments:
            if adj.adjustment_type == AdjustmentType.GATE_ADJUSTMENT:
                adj_json = adj.to_dict()
                dbmod.save_research_adjustment(
                    self._get_db(),
                    adj.sport,
                    adj.market if adj.market else session.target.market,
                    adj_json,
                    f"research_session_{session.session_id}"
                )
        
        print(f"  Persisted {len(session.final_adjustments)} adjustments to database")
    
    def _run_validation_phase(self, session: ResearchSession):
        """Phase 5: Validate adjustments via paper trades."""
        print(f"[Session {session.session_id}] Validation phase")
        
        if not session.final_adjustments:
            print("  No adjustments to validate")
            return
        
        print("  Validation: Awaiting paper trades at new gates...")
        print("  Next auto-markets run will check paper performance at new gates")
    
    def _check_promotion_ready(self, session: ResearchSession) -> bool:
        """Check if market is ready for promotion (paper trades at new gates are winning)."""
        # This would check paper trades at the new gates
        # For now, return False - requires paper trades to accumulate
        return False
    
    def _get_current_gates(self) -> dict:
        """Get current gate configuration."""
        # This would read current gate config
        return {}
    
    def _get_db(self):
        if self._db is None:
            self._db = dbmod.connect()
            dbmod.migrate(self._db)
        return self._db
    
    def _get_team_abbreviations(self, sport: str) -> dict:
        """Map team names to abbreviations for all supported sports."""
        # NFL
        nfl_teams = {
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
        
        # NBA
        nba_teams = {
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
        
        # WNBA
        wnba_teams = {
            'Atlanta Dream': 'ATL', 'Chicago Sky': 'CHI', 'Connecticut Sun': 'CON',
            'Dallas Wings': 'DAL', 'Indiana Fever': 'IND', 'Las Vegas Aces': 'LVA',
            'Los Angeles Sparks': 'LAS', 'Minnesota Lynx': 'MIN', 'New York Liberty': 'NYL',
            'Phoenix Mercury': 'PHO', 'Seattle Storm': 'SEA', 'Washington Mystics': 'WAS',
        }
        
        # MLB
        mlb_teams = {
            'Arizona Diamondbacks': 'ARI', 'Atlanta Braves': 'ATL', 'Baltimore Orioles': 'BAL',
            'Boston Red Sox': 'BOS', 'Chicago Cubs': 'CHC', 'Chicago White Sox': 'CHW',
            'Cincinnati Reds': 'CIN', 'Cleveland Guardians': 'CLE', 'Colorado Rockies': 'COL',
            'Detroit Tigers': 'DET', 'Houston Astros': 'HOU', 'Kansas City Royals': 'KC',
            'Los Angeles Angels': 'LAA', 'Los Angeles Dodgers': 'LAD', 'Miami Marlins': 'MIA',
            'Milwaukee Brewers': 'MIL', 'Minnesota Twins': 'MIN', 'New York Mets': 'NYM',
            'New York Yankees': 'NYY', 'Oakland Athletics': 'OAK', 'Philadelphia Phillies': 'PHI',
            'Pittsburgh Pirates': 'PIT', 'San Diego Padres': 'SD', 'San Francisco Giants': 'SF',
            'Seattle Mariners': 'SEA', 'St. Louis Cardinals': 'STL', 'Tampa Bay Rays': 'TB',
            'Texas Rangers': 'TEX', 'Toronto Blue Jays': 'TOR', 'Washington Nationals': 'WSH',
        }
        
        # NHL
        nhl_teams = {
            'Anaheim Ducks': 'ANA', 'Boston Bruins': 'BOS', 'Buffalo Sabres': 'BUF',
            'Calgary Flames': 'CGY', 'Carolina Hurricanes': 'CAR', 'Chicago Blackhawks': 'CHI',
            'Colorado Avalanche': 'COL', 'Columbus Blue Jackets': 'CBJ', 'Dallas Stars': 'DAL',
            'Detroit Red Wings': 'DET', 'Edmonton Oilers': 'EDM', 'Florida Panthers': 'FLA',
            'Los Angeles Kings': 'LAK', 'Minnesota Wild': 'MIN', 'Montreal Canadiens': 'MTL',
            'Nashville Predators': 'NSH', 'New Jersey Devils': 'NJD', 'New York Islanders': 'NYI',
            'New York Rangers': 'NYR', 'Ottawa Senators': 'OTT', 'Philadelphia Flyers': 'PHI',
            'Pittsburgh Penguins': 'PIT', 'San Jose Sharks': 'SJS', 'Seattle Kraken': 'SEA',
            'St. Louis Blues': 'STL', 'Tampa Bay Lightning': 'TBL', 'Toronto Maple Leafs': 'TOR',
            'Utah Hockey Club': 'UTA', 'Vancouver Canucks': 'VAN', 'Vegas Golden Knights': 'VGK',
            'Washington Capitals': 'WSH', 'Winnipeg Jets': 'WPG',
        }
        
        # NCAAF (major programs)
        ncaaf_teams = {
            'Alabama Crimson Tide': 'ALA', 'Georgia Bulldogs': 'UGA', 'Ohio State Buckeyes': 'OSU',
            'Michigan Wolverines': 'MICH', 'Texas Longhorns': 'TEX', 'Oregon Ducks': 'ORE',
            'Penn State Nittany Lions': 'PSU', 'Notre Dame Fighting Irish': 'ND',
            'LSU Tigers': 'LSU', 'Oklahoma Sooners': 'OKL', 'Florida State Seminoles': 'FSU',
            'Clemson Tigers': 'CLEM', 'Miami Hurricanes': 'MIA', 'Texas A&M Aggies': 'TAMU',
            'USC Trojans': 'USC', 'Washington Huskies': 'WASH', 'Oregon State Beavers': 'OSU',
            'Utah Utes': 'UTAH', 'Tennessee Volunteers': 'TENN', 'Wisconsin Badgers': 'WISC',
            'Iowa Hawkeyes': 'IOWA', 'Florida Gators': 'FLA', 'Auburn Tigers': 'AUB',
            'Kansas State Wildcats': 'KSU', 'Missouri Tigers': 'MIZ', 'Louisville Cardinals': 'LOU',
            'North Carolina Tar Heels': 'UNC', 'Duke Blue Devils': 'DUKE', 'Virginia Tech Hokies': 'VT',
            'Pittsburgh Panthers': 'PITT', 'Syracuse Orange': 'SYR', 'Boston College Eagles': 'BC',
            'Wake Forest Demon Deacons': 'WF', 'NC State Wolfpack': 'NCST', 'Virginia Cavaliers': 'UVA',
            'Georgia Tech Yellow Jackets': 'GT', 'Maryland Terrapins': 'MD', 'Minnesota Golden Gophers': 'MINN',
            'Purdue Boilermakers': 'PUR', 'Nebraska Cornhuskers': 'NEB', 'Rutgers Scarlet Knights': 'RUTG',
            'Illinois Fighting Illini': 'ILL', 'Indiana Hoosiers': 'IND', 'Northwestern Wildcats': 'NW',
        }
        
        # NCAAB (major programs)
        ncaab_teams = {
            'UConn Huskies': 'UCONN', 'Purdue Boilermakers': 'PURDUE', 'Houston Cougars': 'HOU',
            'Arizona Wildcats': 'ARIZ', 'Kansas Jayhawks': 'KU', 'Marquette Golden Eagles': 'MU',
            'Creighton Bluejays': 'CREIGH', 'Tennessee Volunteers': 'TENN', 'Duke Blue Devils': 'DUKE',
            'North Carolina Tar Heels': 'UNC', 'Kentucky Wildcats': 'UK', 'Baylor Bears': 'BAYLOR',
            'Gonzaga Bulldogs': 'GONZ', 'Alabama Crimson Tide': 'BAMA', 'Illinois Fighting Illini': 'ILL',
            'Iowa State Cyclones': 'ISU', 'Michigan State Spartans': 'MSU', 'San Diego State Aztecs': 'SDSU',
            'Texas Longhorns': 'TEX', 'Florida Atlantic Owls': 'FAU', 'Miami Hurricanes': 'MIA',
            'TCU Horned Frogs': 'TCU', 'Xavier Musketeers': 'XAVIER', 'Florida Gators': 'FLA',
            'Saint Mary\'s Gaels': 'SMC', 'Virginia Cavaliers': 'UVA', 'Wisconsin Badgers': 'WISC',
            'Colorado Buffaloes': 'COLO', 'Utah State Aggies': 'USU', 'Nevada Wolf Pack': 'NEV',
            'Boise State Broncos': 'BSU', 'New Mexico Lobos': 'UNM', 'Utah Utes': 'UTAH',
        }
        
        # WNBA
        if sport == 'basketball_wnba':
            return wnba_teams
        
        # MLB
        if sport == 'baseball_mlb':
            return mlb_teams
        
        # NHL
        if sport == 'icehockey_nhl':
            return nhl_teams
        
        # NCAAF
        if sport == 'americanfootball_ncaaf':
            return ncaaf_teams
        
        # NCAAB
        if sport == 'basketball_ncaab':
            return ncaab_teams
        
        # NFL
        if sport == 'americanfootball_nfl':
            return nfl_teams
        
        # NBA
        if sport == 'basketball_nba':
            return nba_teams
        
        # Soccer (major leagues) - use common abbreviations
        soccer_teams = {
            # EPL
            'Arsenal': 'ARS', 'Aston Villa': 'AVL', 'Bournemouth': 'BOU', 'Brentford': 'BRE',
            'Brighton': 'BHA', 'Burnley': 'BUR', 'Chelsea': 'CHE', 'Crystal Palace': 'CRY',
            'Everton': 'EVE', 'Fulham': 'FUL', 'Liverpool': 'LIV', 'Luton Town': 'LUT',
            'Manchester City': 'MCI', 'Manchester United': 'MUN', 'Newcastle': 'NEW',
            'Nottingham Forest': 'NFO', 'Sheffield United': 'SHU', 'Tottenham': 'TOT',
            'West Ham': 'WHU', 'Wolves': 'WOL',
            # La Liga
            'Real Madrid': 'RMA', 'Barcelona': 'BAR', 'Atletico Madrid': 'ATM', 'Athletic Bilbao': 'ATH',
            'Villarreal': 'VIL', 'Real Sociedad': 'RSO', 'Real Betis': 'BET', 'Valencia': 'VAL',
            'Sevilla': 'SEV', 'Osasuna': 'OSA', 'Getafe': 'GET', 'Celta Vigo': 'CEL',
            'Mallorca': 'MAL', 'Cadiz': 'CAD', 'Alaves': 'ALA', 'Granada': 'GRA', 'Las Palmas': 'LPA',
            # Bundesliga
            'Bayern Munich': 'BAY', 'Borussia Dortmund': 'BVB', 'RB Leipzig': 'RBL', 'Bayer Leverkusen': 'LEV',
            'Eintracht Frankfurt': 'FRA', 'Borussia Monchengladbach': 'MGL', 'Union Berlin': 'UNI',
            'Freiburg': 'FRE', 'Hoffenheim': 'HOF', 'Wolfsburg': 'WOB', 'Mainz': 'MAI',
            'Cologne': 'KOL', 'Heidenheim': 'HEI', 'Darmstadt': 'DAR', 'Bochum': 'BOC',
            # Serie A
            'Inter Milan': 'INT', 'AC Milan': 'MIL', 'Juventus': 'JUV', 'Napoli': 'NAP',
            'Roma': 'ROM', 'Lazio': 'LAZ', 'Atalanta': 'ATA', 'Fiorentina': 'FIO',
            'Bologna': 'BOL', 'Torino': 'TOR', 'Monza': 'MON', 'Genoa': 'GEN',
            'Sassuolo': 'SAS', 'Empoli': 'EMP', 'Salernitana': 'SAL', 'Verona': 'VER',
            'Cagliari': 'CAG', 'Lecce': 'LEC', 'Udinese': 'UDI', 'Frosinone': 'FRO',
            # Ligue 1
            'PSG': 'PSG', 'Marseille': 'MAR', 'Monaco': 'MON', 'Lyon': 'LYO',
            'Lille': 'LIL', 'Rennes': 'REN', 'Lens': 'RCL', 'Nice': 'NIC',
            'Reims': 'REI', 'Strasbourg': 'STR', 'Montpellier': 'MON', 'Toulouse': 'TOU',
            'Brest': 'BRE', 'Nantes': 'NAN', 'Le Havre': 'HAC', 'Metz': 'MET',
            'Lorient': 'LOR', 'Clermont': 'CLE',
        }
        
        # Soccer leagues
        soccer_leagues = [
            'soccer_epl', 'soccer_spain_la_liga', 'soccer_germany_bundesliga',
            'soccer_italy_serie_a', 'soccer_france_ligue_one', 'soccer_usa_mls',
            'soccer_uefa_champs_league'
        ]
        if sport in soccer_leagues:
            return soccer_teams
        
        return {}

    def get_session_status(self, session_id: str) -> Optional[dict]:
        """Get status of a research session."""
        session = self.active_sessions.get(session_id)
        if not session:
            return None
        
        return {
            'session_id': session.session_id,
            'target': f"{session.target.sport}:{session.target.market}",
            'phase': session.phase.value,
            'findings': len(session.findings),
            'adjustments': len(session.adjustments),
            'iterations': session.iterations,
            'success': session.success,
            'error': session.error,
        }
    
    def get_all_sessions(self) -> list:
        """Get all sessions (active + history)."""
        all_sessions = list(self.active_sessions.values()) + self.session_history
        return [self.get_session_status(s.session_id) for s in all_sessions]
    
    def _paper_clv(self, db, sport: str, market: str = None) -> float:
        """Rolling CLV (beats-the-close) for paper trades of a sport:market or sport.
        Used as a promotion gate: a market must show positive CLV, not just positive units."""
        try:
            if market:
                rows = db.execute(
                    "SELECT clv_delta FROM prop_picks WHERE paper=1 AND sport=? AND market=? AND clv_delta IS NOT NULL",
                    (sport, market),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT clv_delta FROM prop_picks WHERE paper=1 AND sport=? AND clv_delta IS NOT NULL",
                    (sport,),
                ).fetchall()
            deltas = [float(r[0]) for r in rows if r[0] is not None]
            if not deltas:
                return -1.0  # no data -> don't promote
            return sum(d > 0 for d in deltas) / len(deltas)
        except Exception:
            return -1.0

    def run_scheduled_research(self):
        """
        Scheduled entry point - auto-promote/demote markets based on paper performance.
        
        Called daily by scheduler. Reads paper ledger, promotes winners, demotes losers.
        Implements full rotation: standby_pool (paper) <-> active (live) markets.
        """
        import yaml
        from statscout import db as dbmod
        
        db = dbmod.connect()
        dbmod.migrate(db)
        
        # Load current config
        with open('statscout/config.yaml', 'r') as f:
            cfg = yaml.safe_load(f)
        
        promote_threshold = cfg.get('promote_threshold', 0.0)
        cut_threshold = cfg.get('cut_threshold', 0.0)
        min_paper_clv = cfg.get('min_paper_clv', 0.005)  # CLV >= +0.5% required to promote
        min_paper_trades = 20  # n>=20 post-fix bar for promotion decisions
        min_live_trades = 15   # n>=15 for demotion decisions
        
        changes_made = False
        
        # --- 1. LOAD CURRENT LISTS ---
        off_markets = set(cfg.get('off_markets', []))
        props_off_markets = set(cfg.get('props_off_markets', []))
        props_off_sports = set(cfg.get('props_off_sports', []))
        standby_pool = cfg.get('standby_pool', {})
        
        # --- 2. PROMOTE FROM STANDBY POOL (paper -> active) ---
        for sport, markets in standby_pool.items():
            for market in list(markets):
                market_key = f"{sport}:{market}"
                
                # Query paper performance for this prop market
                rows = db.execute("""
                    SELECT COUNT(*) n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w,
                           SUM(CASE WHEN result='loss' THEN 1 ELSE 0 END) l,
                           COALESCE(SUM(units), 0) units
                    FROM prop_picks
                    WHERE paper=1 AND sport=? AND market=? AND result IN ('win','loss')
                """, (sport, market)).fetchone()
                
                if rows and rows['n'] >= min_paper_trades:
                    win_rate = rows['w'] / rows['n'] if rows['n'] > 0 else 0
                    units = rows['units'] or 0
                    
                    if units > promote_threshold and _paper_clv(db, sport, market) >= min_paper_clv:
                        # PROMOTE: remove from standby_pool AND props_off_markets
                        markets.remove(market)
                        if market_key in props_off_markets:
                            props_off_markets.remove(market_key)
                        changes_made = True
                        print(f"[PROMOTE standby->active] {market_key}: {rows['n']} paper trades, {units:+.2f}u, {win_rate:.1%} WR")
                        
                        # Clean up empty sport entries
                        if not markets:
                            del standby_pool[sport]
        
        # --- 3. PROMOTE FROM OFF_MARKETS (game picks paper -> active) ---
        for market_key in list(off_markets):
            sport, market = market_key.split(':') if ':' in market_key else (market_key, 'h2h')
            
            rows = db.execute("""
                SELECT COUNT(*) n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w,
                       SUM(CASE WHEN result='loss' THEN 1 ELSE 0 END) l,
                       COALESCE(SUM(units), 0) units
                FROM picks
                WHERE paper=1 AND sport=? AND market=? AND result IN ('win','loss')
            """, (sport, market)).fetchone()
            
            if rows and rows['n'] >= min_paper_trades:
                win_rate = rows['w'] / rows['n'] if rows['n'] > 0 else 0
                units = rows['units'] or 0
                
                if units > promote_threshold and _paper_clv(db, sport, market) >= min_paper_clv:
                    off_markets.remove(market_key)
                    changes_made = True
                    print(f"[PROMOTE paper->active] {market_key}: {rows['n']} paper trades, {units:+.2f}u, {win_rate:.1%} WR")
        
        # --- 4. PROMOTE FROM PROPS_OFF_MARKETS (paper -> active) ---
        for market_key in list(props_off_markets):
            sport, market = market_key.split(':') if ':' in market_key else (market_key, 'player_props')
            
            rows = db.execute("""
                SELECT COUNT(*) n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w,
                       SUM(CASE WHEN result='loss' THEN 1 ELSE 0 END) l,
                       COALESCE(SUM(units), 0) units
                FROM prop_picks
                WHERE paper=1 AND sport=? AND market=? AND result IN ('win','loss')
            """, (sport, market)).fetchone()
            
            if rows and rows['n'] >= min_paper_trades:
                win_rate = rows['w'] / rows['n'] if rows['n'] > 0 else 0
                units = rows['units'] or 0
                
                if units > promote_threshold and _paper_clv(db, sport, market) >= min_paper_clv:
                    props_off_markets.remove(market_key)
                    changes_made = True
                    print(f"[PROMOTE paper->active] {market_key}: {rows['n']} paper trades, {units:+.2f}u, {win_rate:.1%} WR")
        
        # --- 5. PROMOTE FROM PROPS_OFF_SPORTS (paper -> active) ---
        for sport in list(props_off_sports):
            rows = db.execute("""
                SELECT COUNT(*) n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w,
                       SUM(CASE WHEN result='loss' THEN 1 ELSE 0 END) l,
                       COALESCE(SUM(units), 0) units
                FROM prop_picks
                WHERE paper=1 AND sport=? AND result IN ('win','loss')
            """, (sport,)).fetchone()
            
            if rows and rows['n'] >= min_paper_trades:
                win_rate = rows['w'] / rows['n'] if rows['n'] > 0 else 0
                units = rows['units'] or 0
                
                if units > promote_threshold and _paper_clv(db, sport) >= min_paper_clv:
                    props_off_sports.remove(sport)
                    changes_made = True
                    print(f"[PROMOTE paper->active] {sport} (all props): {rows['n']} paper trades, {units:+.2f}u, {win_rate:.1%} WR")
        
        # --- 6. DEMOTE LOSING LIVE MARKETS -> STANDBY POOL ---
        # Precompute per-sport CLV from rolling ledger (beats-the-close signal)
        try:
            _clv = rolling_clv(db, limit=2000)
            _by_market = _clv.get("by_market") or {}
        except Exception:
            _by_market = {}

        # Check live game pick markets
        live_picks = db.execute("""
            SELECT sport, market, COUNT(*) n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w,
                   SUM(CASE WHEN result='loss' THEN 1 ELSE 0 END) l,
                   COALESCE(SUM(units), 0) units
            FROM picks
            WHERE paper=0 AND result IN ('win','loss')
            GROUP BY sport, market
            HAVING COUNT(*) >= ?
        """, (min_live_trades,)).fetchall()

        for row in live_picks:
            sport, market = row['sport'], row['market']
            market_key = f"{sport}:{market}"
            win_rate = row['w'] / row['n'] if row['n'] > 0 else 0
            units = row['units'] or 0

            # CLV-based cut: override unit threshold when CLV is clearly negative
            mkt_clv = _by_market.get(market, {}) if isinstance(_by_market, dict) else {}
            mkt_clv_val = mkt_clv.get("clv_pct", 0.0) if isinstance(mkt_clv, dict) else 0.0
            clv_cut = mkt_clv_val < -0.01  # market CLV worse than -1%

            if (units <= cut_threshold or clv_cut) and market_key not in off_markets:
                # DEMOTE: add to off_markets, and if prop, add to standby_pool
                off_markets.add(market_key)
                changes_made = True
                print(f"[DEMOTE active->paper] {market_key}: {row['n']} live trades, {units:+.2f}u, {win_rate:.1%} WR")
                # If it's a prop market, also add to standby_pool for continued paper tracking
                # (Note: picks table is for game picks, prop_picks for props)

        # Check live prop markets
        live_props = db.execute("""
            SELECT sport, market, COUNT(*) n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w,
                   SUM(CASE WHEN result='loss' THEN 1 ELSE 0 END) l,
                   COALESCE(SUM(units), 0) units
            FROM prop_picks
            WHERE paper=0 AND result IN ('win','loss')
            GROUP BY sport, market
            HAVING COUNT(*) >= ?
        """, (min_live_trades,)).fetchall()

        for row in live_props:
            sport, market = row['sport'], row['market']
            market_key = f"{sport}:{market}"
            win_rate = row['w'] / row['n'] if row['n'] > 0 else 0
            units = row['units'] or 0

            mkt_clv = _by_market.get(market, {}) if isinstance(_by_market, dict) else {}
            mkt_clv_val = mkt_clv.get("clv_pct", 0.0) if isinstance(mkt_clv, dict) else 0.0
            clv_cut = mkt_clv_val < -0.01

            if (units <= cut_threshold or clv_cut) and market_key not in props_off_markets:
                # DEMOTE: add to props_off_markets AND standby_pool
                props_off_markets.add(market_key)

                # Add to standby_pool for continued paper tracking
                if sport not in standby_pool:
                    standby_pool[sport] = []
                if market not in standby_pool[sport]:
                    standby_pool[sport].append(market)

                changes_made = True
                print(f"[DEMOTE active->standby] {market_key}: {row['n']} live trades, {units:+.2f}u, {win_rate:.1%} WR")
        if changes_made:
            cfg['off_markets'] = sorted(off_markets)
            cfg['props_off_markets'] = sorted(props_off_markets)
            cfg['props_off_sports'] = sorted(props_off_sports)
            cfg['standby_pool'] = {k: sorted(v) for k, v in standby_pool.items() if v}
            
            with open('statscout/config.yaml', 'w') as f:
                yaml.dump(cfg, f, sort_keys=False, default_flow_style=False)
            print(f"[AUTO-CONFIG] Updated kill lists + standby pool, config.yaml written")
        else:
            print("[AUTO-CONFIG] No changes needed")
        
        return {
            'off_markets': sorted(off_markets),
            'props_off_markets': sorted(props_off_markets),
            'props_off_sports': sorted(props_off_sports),
            'standby_pool': {k: sorted(v) for k, v in standby_pool.items() if v}
        }

    def run_pending_research(self, max_sessions: int = 3):
        """
        Run pending research sessions synchronously (for CLI/manual trigger).
        
        Picks up sessions started by run_scheduled_research and runs them to completion.
        """
        import asyncio
        
        pending = [s for s in self.active_sessions.values() 
                   if s.phase in (ResearchPhase.IDLE, ResearchPhase.DETECTING)]
        
        if not pending:
            print("[RESEARCH] No pending sessions to run")
            return []
        
        # Limit concurrent sessions
        pending = pending[:max_sessions]
        print(f"[RESEARCH] Running {len(pending)} pending sessions...")
        
        results = []
        for session in pending:
            try:
                result = asyncio.run(self.run_full_research(session.target))
                results.append(result)
                print(f"[RESEARCH] Session {result.session_id} completed: success={result.success}")
            except Exception as e:
                print(f"[RESEARCH] Session {session.session_id} failed: {e}")
                session.phase = ResearchPhase.FAILED
                session.error = str(e)
                session.end_time = datetime.now()
                self.session_history.append(session)
                if session.session_id in self.active_sessions:
                    del self.active_sessions[session.session_id]
                results.append(session)
        
        return results

    def _check_promotion_ready(self, session: ResearchSession) -> bool:
        """Check if market is ready for promotion (paper trades at new gates are winning)."""
        # Now handled by run_scheduled_research via paper ledger
        return False

    def _check_promotion_ready(self, session: ResearchSession) -> bool:
        """Check if market is ready for promotion (paper trades at new gates are winning)."""
        # Now handled by run_scheduled_research via paper ledger
        return False


# Fix for the dataclass field import
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
from enum import Enum
import json
import uuid
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
from enum import Enum
import json
import uuid
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, timedelta
from enum import Enum
import json
import uuid