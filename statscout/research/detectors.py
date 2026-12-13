"""Detectors for research-driven features that can be integrated into the model.

Provides deep game analysis: pacing, rivalry, historical patterns, player matchups,
team dynamics, line movement, market context, and situational factors.
"""

import re
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
from enum import Enum
from collections import defaultdict

from statscout.fetch.espn import teams as espn_teams
from statscout.fetch.league_apis import nflverse_injuries, nflverse_depth_qb
from statscout.fetch import odds as odds_api
from statscout import db as dbmod


class PaceCategory(Enum):
    SLOW = "slow"
    AVERAGE = "average"
    FAST = "fast"


class RivalryIntensity(Enum):
    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    INTENSE = "intense"


@dataclass
class QBChange:
    """Represents a QB change detection result."""
    team: str
    old_qb: str
    new_qb: str
    reason: str  # 'injury', 'bench', 'rookie_takeover', 'trade'
    confidence: float  # 0-1
    days_before_game: int
    source: str


@dataclass
class InjuryImpact:
    """Represents an injury impact assessment."""
    player: str
    team: str
    position: str
    injury_type: str
    status: str  # 'out', 'doubtful', 'questionable', 'probable'
    impact_score: float  # 0-1, estimated impact on team performance
    games_missed: int
    source: str


class QBChangeDetector:
    """Detects QB changes and assesses their impact on team performance."""
    
    def __init__(self):
        self._depth_cache = None
        self._depth_cache_time = None
    
    def _get_depth_chart(self):
        """Get cached depth chart from nflverse."""
        import time as _t
        now = _t.time()
        from statscout.engine.cache import get_cache_manager
        cache = get_cache_manager()
        cached = cache.get("nflverse_depth_qb", "depth_chart")
        if cached is not None:
            return cached
        try:
            from statscout.fetch.league_apis import nflverse_depth_qb
            # Use a shorter timeout wrapper - if it hangs, return empty
            import threading
            result = {}
            def fetch():
                nonlocal result
                try:
                    result = nflverse_depth_qb() or {}
                except Exception:
                    result = {}
            
            t = threading.Thread(target=fetch)
            t.daemon = True
            t.start()
            t.join(timeout=5)  # 5 second timeout
            depth = result
            cache.set("nflverse_depth_qb", "depth_chart", depth, ttl=3600)
            return depth
        except Exception:
            return {}
    
    def detect_qb_change(self, team_abbr: str, game_date: datetime) -> Optional['QBChange']:
        """
        Detect if a QB change has occurred for a team before a game.
        
        Args:
            team_abbr: Team abbreviation (e.g., 'KC', 'BUF')
            game_date: Date of the game
            
        Returns:
            QBChange object if change detected, None otherwise
        """
        depth = self._get_depth_chart()
        if not depth:
            return None
        
        team_key = team_abbr.upper()
        if team_key not in depth:
            return None
        
        qb_info = depth[team_key]
        if not qb_info:
            return None
        
        # nflverse_depth_qb returns {team_abbr: {'starter': qb_name, 'backup': qb_name}}
        if isinstance(qb_info, dict):
            starter = qb_info.get('starter', '')
            backup = qb_info.get('backup', '')
        else:
            # Legacy format fallback
            starter = qb_info if isinstance(qb_info, str) else qb_info.get('starter', '')
            backup = ''
        
        if not starter:
            return None
        
        # Get recent injury reports for this team
        try:
            from statscout.fetch.league_apis import nflverse_injuries
            # Timeout wrapper for nflverse_injuries
            import threading
            injuries_result = {}
            def fetch_injuries():
                nonlocal injuries_result
                try:
                    injuries_result = nflverse_injuries() or []
                except Exception:
                    injuries_result = []
            
            t = threading.Thread(target=fetch_injuries)
            t.daemon = True
            t.start()
            t.join(timeout=5)
            injuries = injuries_result
            
            # nflverse_injuries returns a LIST of rows, filter by team
            team_key = team_abbr.upper()
            team_injuries = [
                inj for inj in injuries 
                if str(inj.get('team', '')).upper() == team_key
            ]
        except Exception:
            team_injuries = []
        
        # Check if starter is injured
        starter_injured = any(
            (inj.get('full_name') or inj.get('player', '')).lower() == starter.lower() 
            and (inj.get('report_status') or inj.get('status', '')).lower() in ('out', 'doubtful', 'questionable')
            for inj in team_injuries
        )
        
        if starter_injured and backup:
            return QBChange(
                team=team_key,
                old_qb=starter,
                new_qb=backup,
                reason='injury',
                confidence=0.85,
                days_before_game=(game_date - datetime.now()).days,
                source='nflverse_injuries'
            )
        
        return None
    
    def get_qb_stats_comparison(self, old_qb: str, new_qb: str) -> dict:
        """Get statistical comparison between old and new QB."""
        return {
            'old_qb': old_qb,
            'new_qb': new_qb,
            'passing_yards_diff': 0.0,
            'td_rate_diff': 0.0,
            'int_rate_diff': 0.0,
            'rushing_threat_diff': 0.0,
            'notes': 'QB stats comparison not yet implemented'
        }


class InjuryImpactDetector:
    """Assesses the impact of injuries on team performance."""
    
    def __init__(self):
        self.position_impact_weights = {
            'QB': 1.0,
            'RB': 0.7,
            'WR': 0.6,
            'TE': 0.5,
            'LT': 0.6,
            'RT': 0.5,
            'C': 0.4,
            'G': 0.3,
            'DE': 0.5,
            'DT': 0.4,
            'LB': 0.5,
            'CB': 0.5,
            'S': 0.4,
            'K': 0.2,
        }
    
    def assess_injury_impact(self, team: str, game_date: datetime) -> list:
        """Assess all injuries for a team before a game."""
        try:
            from statscout.fetch.league_apis import nflverse_injuries
            # Timeout wrapper for nflverse_injuries
            import threading
            injuries_result = {}
            def fetch_injuries():
                nonlocal injuries_result
                try:
                    injuries_result = nflverse_injuries() or []
                except Exception:
                    injuries_result = []
            
            t = threading.Thread(target=fetch_injuries)
            t.daemon = True
            t.start()
            t.join(timeout=5)
            injuries = injuries_result
            
            # nflverse_injuries returns a LIST of rows, filter by team
            team_key = team.upper()
            team_injuries = [
                inj for inj in injuries 
                if str(inj.get('team', '')).upper() == team_key
            ]
        except Exception:
            team_injuries = []
        
        impacts = []
        for inj in team_injuries:
            # nflverse injuries CSV uses 'full_name' and 'report_status', not 'player' and 'status'
            player = inj.get('full_name', '') or inj.get('player', '')
            position = inj.get('position', '')
            status = (inj.get('report_status', '') or inj.get('status', '')).lower()
            injury_type = inj.get('injury', '')
            
            position_weight = self.position_impact_weights.get(position.upper(), 0.3)
            status_multiplier = {
                'out': 1.0,
                'doubtful': 0.8,
                'questionable': 0.5,
                'probable': 0.2,
            }.get(status, 0.3)
            
            impact_score = position_weight * status_multiplier
            
            games_missed = {
                'out': 1,
                'doubtful': 1,
                'questionable': 0,
                'probable': 0,
            }.get(status, 0)
            
            if impact_score > 0.15:
                impacts.append(InjuryImpact(
                    player=player,
                    team=team,
                    position=position,
                    injury_type=injury_type,
                    status=status,
                    impact_score=impact_score,
                    games_missed=games_missed,
                    source='nflverse_injuries'
                ))
        
        impacts.sort(key=lambda x: x.impact_score, reverse=True)
        return impacts
    
    def get_team_impact_summary(self, team: str, game_date: datetime) -> dict:
        """Get overall team impact summary from injuries."""
        impacts = self.assess_injury_impact(team, game_date)
        
        total_impact = sum(i.impact_score for i in impacts)
        key_players_out = [i.player for i in impacts if i.status == 'out']
        
        return {
            'team': team,
            'total_impact_score': total_impact,
            'key_players_out': key_players_out,
            'total_injuries': len(impacts),
            'impacts': impacts,
            'summary': self._generate_summary(impacts)
        }
    
    def _generate_summary(self, impacts: list) -> str:
        if not impacts:
            return "No significant injuries reported."
        
        out_players = [i.player for i in impacts if i.status == 'out']
        questionable = [i.player for i in impacts if i.status == 'questionable']
        
        parts = []
        if out_players:
            parts.append(f"OUT: {', '.join(out_players)}")
        if questionable:
            parts.append(f"QUESTIONABLE: {', '.join(questionable)}")
        
        return "; ".join(parts) if parts else "Minor injuries only."


class WeatherImpactDetector:
    """Detects and assesses weather impact on games."""
    
    def __init__(self):
        pass
    
    def assess_weather_impact(self, game_id: str, game_date: datetime) -> dict:
        """Assess weather impact for a specific game."""
        return {
            'temperature': None,
            'wind_speed': None,
            'precipitation': None,
            'dome': False,
            'impact_score': 0.0,
            'notes': 'Weather impact detection not yet implemented'
        }


@dataclass
class GameContext:
    """Rich contextual data about a game."""
    game_id: str
    sport: str
    home_team: str
    away_team: str
    game_date: datetime
    
    # Pacing
    home_pace: Optional[float] = None
    away_pace: Optional[float] = None
    expected_pace: Optional[float] = None
    pace_category: Optional[PaceCategory] = None
    
    # Rivalry
    rivalry_intensity: RivalryIntensity = RivalryIntensity.NONE
    head_to_head_record: str = ""
    recent_h2h: List[Dict] = field(default_factory=list)
    
    # Team form
    home_recent_form: List[Dict] = field(default_factory=list)
    away_recent_form: List[Dict] = field(default_factory=list)
    home_rest_days: int = 0
    away_rest_days: int = 0
    
    # Situational
    is_primetime: bool = False
    is_divisional: bool = False
    is_playoff_implication: bool = False
    revenge_game: bool = False
    lookahead_game: bool = False
    letdown_game: bool = False
    
    # Historical patterns
    home_vs_spread_last_10: Optional[Dict] = None
    away_vs_spread_last_10: Optional[Dict] = None
    home_overs_unders_last_10: Optional[Dict] = None
    away_overs_unders_last_10: Optional[Dict] = None
    
    # Line movement
    opening_spread: Optional[float] = None
    current_spread: Optional[float] = None
    spread_movement: Optional[float] = None
    opening_total: Optional[float] = None
    current_total: Optional[float] = None
    total_movement: Optional[float] = None
    reverse_line_movement: bool = False
    steam_on_side: Optional[str] = None
    
    # Market context
    public_betting_pct: Optional[float] = None
    sharp_side: Optional[str] = None
    consensus_pick: Optional[str] = None
    money_vs_tickets: Optional[float] = None
    
    # Player-specific
    key_player_out: List[str] = field(default_factory=list)
    key_player_questionable: List[str] = field(default_factory=list)
    home_qb_change: bool = False
    away_qb_change: bool = False
    
    # Weather
    weather_impact: float = 0.0
    weather_details: Dict = field(default_factory=dict)
    
    # Pace of play
    expected_pace_rank: Optional[int] = None
    pace_matchup_favor: Optional[str] = None  # "home", "away", "neutral"


class GameContextDetector:
    """Deep game context analysis - pacing, rivalry, patterns, situational factors."""
    
    def __init__(self, sport: str = None):
        self.sport = sport
        self._team_stats_cache = {}
        self._h2h_cache = {}
        self._pace_cache = {}
        self._rivalry_cache = {}
    
    def _get_team_abbreviation(self, team_name: str, sport: str = None) -> str:
        """Map team name to abbreviation."""
        sport = sport or self.sport
        team_map = self._get_team_map(sport)
        return team_map.get(team_name, '')
    
    def _get_team_map(self, sport: str) -> Dict[str, str]:
        """Get team abbreviation map for a sport."""
        # NFL
        if sport == "americanfootball_nfl":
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
        
        # NBA
        if sport == "basketball_nba":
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
        
        # WNBA
        if sport == "basketball_wnba":
            return {
                'Atlanta Dream': 'ATL', 'Chicago Sky': 'CHI', 'Connecticut Sun': 'CON',
                'Dallas Wings': 'DAL', 'Indiana Fever': 'IND', 'Las Vegas Aces': 'LVA',
                'Los Angeles Sparks': 'LAS', 'Minnesota Lynx': 'MIN', 'New York Liberty': 'NYL',
                'Phoenix Mercury': 'PHO', 'Seattle Storm': 'SEA', 'Washington Mystics': 'WAS',
            }
        
        # MLB
        if sport == "baseball_mlb":
            return {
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
        if sport == "icehockey_nhl":
            return {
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
        
        # NCAAF
        if sport == "americanfootball_ncaaf":
            return {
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
        
        # NCAAB
        if sport == "basketball_ncaab":
            return {
                'UConn Huskies': 'UCONN', 'Purdue Boilermakers': 'PURDUE', 'Houston Cougars': 'HOU',
                'Arizona Wildcats': 'ARIZ', 'Kansas Jayhawks': 'KU', 'Marquette Golden Eagles': 'MU',
                'Creighton Bluejays': 'CREIGH', 'Tennessee Volunteers': 'TENN', 'Duke Blue Devils': 'DUKE',
                'North Carolina Tar Heels': 'UNC', 'Kentucky Wildcats': 'UK', 'Baylor Bears': 'BAYLOR',
                'Gonzaga Bulldogs': 'GONZ', 'Alabama Crimson Tide': 'BAMA', 'Illinois Fighting Illini': 'ILL',
                'Iowa State Cyclones': 'ISU', 'Michigan State Spartans': 'MSU', 'San Diego State Aztecs': 'SDSU',
                'Texas Longhorns': 'TEX', 'Florida Atlantic Owls': 'FAU', 'Miami Hurricanes': 'MIA',
                'TCU Horned Frogs': 'TCU', 'Xavier Musketeers': 'XAVIER', 'Florida Gators': 'FLA',
                "Saint Mary's Gaels": 'SMC', 'Virginia Cavaliers': 'UVA', 'Wisconsin Badgers': 'WISC',
                'Colorado Buffaloes': 'COLO', 'Utah State Aggies': 'USU', 'Nevada Wolf Pack': 'NEV',
                'Boise State Broncos': 'BSU', 'New Mexico Lobos': 'UNM', 'Utah Utes': 'UTAH',
            }
        
        # Soccer
        soccer_leagues = [
            'soccer_epl', 'soccer_spain_la_liga', 'soccer_germany_bundesliga',
            'soccer_italy_serie_a', 'soccer_france_ligue_one', 'soccer_usa_mls',
            'soccer_uefa_champs_league'
        ]
        if sport in [
            'soccer_epl', 'soccer_spain_la_liga', 'soccer_germany_bundesliga',
            'soccer_italy_serie_a', 'soccer_france_ligue_one', 'soccer_usa_mls',
            'soccer_uefa_champs_league'
        ]:
            return {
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
        
        return {}
    def _get_pace_data(self, team_abbr: str, sport: str) -> Dict:
        """Get pace statistics for a team."""
        cache_key = f"{sport}:{team_abbr}"
        if cache_key in self._pace_cache:
            return self._pace_cache[cache_key]
        
        pace_data = {
            'pace': 0.0,
            'rank': 0,
            'offensive_pace': 0.0,
            'defensive_pace': 0.0
        }
        self._pace_cache[cache_key] = pace_data
        return pace_data
    
    def _get_rivalry_intensity(self, home_abbr: str, away_abbr: str, sport: str) -> RivalryIntensity:
        """Determine rivalry intensity between two teams."""
        cache_key = f"{sport}:{home_abbr}:{away_abbr}"
        if cache_key in self._rivalry_cache:
            return self._rivalry_cache[cache_key]
        
        nfl_rivalries = {
            ('DAL', 'WSH'): RivalryIntensity.INTENSE,
            ('DAL', 'PHI'): RivalryIntensity.INTENSE,
            ('DAL', 'NYG'): RivalryIntensity.INTENSE,
            ('GB', 'CHI'): RivalryIntensity.INTENSE,
            ('PIT', 'BAL'): RivalryIntensity.INTENSE,
            ('PIT', 'CIN'): RivalryIntensity.HIGH,
            ('NE', 'NYJ'): RivalryIntensity.HIGH,
            ('NE', 'BUF'): RivalryIntensity.HIGH,
            ('NE', 'MIA'): RivalryIntensity.MODERATE,
            ('KC', 'LV'): RivalryIntensity.MODERATE,
            ('SF', 'SEA'): RivalryIntensity.HIGH,
            ('LAC', 'LV'): RivalryIntensity.LOW,
            ('LAR', 'SF'): RivalryIntensity.HIGH,
            ('LAR', 'SEA'): RivalryIntensity.HIGH,
        }
        
        key = tuple(sorted([home_abbr, away_abbr]))
        intensity = nfl_rivalries.get(key, RivalryIntensity.NONE)
        self._rivalry_cache[cache_key] = intensity
        return intensity
    
    def _get_head_to_head(self, home_abbr: str, away_abbr: str, sport: str, limit: int = 10) -> List[Dict]:
        """Get head-to-head history between two teams."""
        cache_key = f"{sport}:{home_abbr}:{away_abbr}"
        if cache_key in self._h2h_cache:
            return self._h2h_cache[cache_key]
        
        h2h = []
        self._h2h_cache[cache_key] = h2h
        return h2h
    
    def _get_recent_form(self, team_abbr: str, sport: str, games: int = 10) -> List[Dict]:
        """Get recent form for a team."""
        return []
    
    def _get_rest_days(self, team_abbr: str, sport: str, game_date: datetime) -> int:
        """Calculate rest days for a team before a game."""
        return 7
    
    def _get_line_movement(self, game_id: str, sport: str) -> Dict:
        """Get line movement data for a game."""
        return {}
    
    def _get_public_betting(self, game_id: str, sport: str) -> Dict:
        """Get public betting percentages."""
        return {}
    
    def _get_sharp_action(self, game_id: str, sport: str) -> Dict:
        """Detect sharp action from line movement."""
        return {}
    
    def _get_situational_flags(self, home_abbr: str, away_abbr: str, sport: str, game_date: datetime) -> Dict:
        """Get situational flags for the game."""
        flags = {
            'is_primetime': False,
            'is_divisional': False,
            'is_playoff_implication': False,
            'revenge_game': False,
            'lookahead_game': False,
            'letdown_game': False,
        }
        return flags
    
    def _get_historical_patterns(self, team_abbr: str, sport: str, market: str) -> Dict:
        """Get historical ATS/Overs patterns for a team."""
        return {
            'ats_last_10': {'wins': 0, 'losses': 0, 'pushes': 0},
            'overs_unders_last_10': {'overs': 0, 'unders': 0, 'pushes': 0},
            'home_ats': {'wins': 0, 'losses': 0},
            'away_ats': {'wins': 0, 'losses': 0},
        }
    
    def _get_qb_changes(self, home_abbr: str, away_abbr: str, sport: str, game_date: datetime) -> Dict:
        """Check for QB changes."""
        return {'home_qb_change': False, 'away_qb_change': False}
    
    def _get_weather_impact(self, game_id: str, game_date: datetime) -> Dict:
        """Get weather impact."""
        return {'impact_score': 0.0}
    
    def build_game_context(self, game_id: str, sport: str, home_team: str, away_team: str, game_date: datetime) -> GameContext:
        """Build comprehensive game context for deep analysis."""
        home_abbr = self._get_team_abbreviation(home_team, sport)
        away_abbr = self._get_team_abbreviation(away_team, sport)
        
        context = GameContext(
            game_id=game_id,
            sport=sport,
            home_team=home_team,
            away_team=away_team,
            game_date=game_date,
        )
        
        # Get pace data
        home_pace = self._get_pace_data(home_abbr, sport)
        away_pace = self._get_pace_data(away_abbr, sport)
        context.home_pace = home_pace.get('pace', 0)
        context.away_pace = away_pace.get('pace', 0)
        context.expected_pace = (context.home_pace + context.away_pace) / 2 if context.home_pace and context.away_pace else None
        
        # Determine pace category
        if context.expected_pace:
            if context.expected_pace > 70:
                context.pace_category = PaceCategory.FAST
            elif context.expected_pace < 60:
                context.pace_category = PaceCategory.SLOW
            else:
                context.pace_category = PaceCategory.AVERAGE
        
        # Rivalry
        context.rivalry_intensity = self._get_rivalry_intensity(home_abbr, away_abbr, sport)
        
        # Head-to-head
        context.recent_h2h = self._get_head_to_head(home_abbr, away_abbr, sport)
        if context.recent_h2h:
            wins = sum(1 for g in context.recent_h2h if g.get('winner') == home_abbr)
            losses = len(context.recent_h2h) - wins
            context.head_to_head_record = f"{wins}-{losses}"
        
        # Team form
        context.home_recent_form = self._get_recent_form(home_abbr, sport)
        context.away_recent_form = self._get_recent_form(away_abbr, sport)
        
        # Rest days
        context.home_rest_days = self._get_rest_days(home_abbr, sport, game_date)
        context.away_rest_days = self._get_rest_days(away_abbr, sport, game_date)
        
        # Situational flags
        situational = self._get_situational_flags(home_abbr, away_abbr, sport, game_date)
        context.is_primetime = situational.get('is_primetime', False)
        context.is_divisional = situational.get('is_divisional', False)
        context.is_playoff_implication = situational.get('is_playoff_implication', False)
        context.revenge_game = situational.get('revenge_game', False)
        context.lookahead_game = situational.get('lookahead_game', False)
        context.letdown_game = situational.get('letdown_game', False)
        
        # Historical patterns
        context.home_vs_spread_last_10 = self._get_historical_patterns(home_abbr, sport, 'spreads')
        context.away_vs_spread_last_10 = self._get_historical_patterns(away_abbr, sport, 'spreads')
        context.home_overs_unders_last_10 = self._get_historical_patterns(home_abbr, sport, 'totals')
        context.away_overs_unders_last_10 = self._get_historical_patterns(away_abbr, sport, 'totals')
        
        # Line movement
        line_movement = self._get_line_movement('', sport)
        context.opening_spread = line_movement.get('opening_spread')
        context.current_spread = line_movement.get('current_spread')
        context.spread_movement = line_movement.get('spread_movement')
        context.reverse_line_movement = line_movement.get('reverse_line_movement', False)
        context.steam_on_side = line_movement.get('steam_on_side')
        
        # Market context
        public_betting = {}
        context.public_betting_pct = public_betting.get('home_pct')
        context.sharp_side = public_betting.get('sharp_side')
        context.money_vs_tickets = public_betting.get('money_vs_tickets')
        
        # QB changes
        qb_changes = self._get_qb_changes(home_abbr, away_abbr, sport, game_date)
        context.home_qb_change = qb_changes.get('home_qb_change', False)
        context.away_qb_change = qb_changes.get('away_qb_change', False)
        
        # Weather
        weather = self._get_weather_impact('', datetime.now())
        context.weather_impact = weather.get('impact_score', 0)
        context.weather_details = weather
        
        # Pace matchup
        context.expected_pace_rank = 0
        context.pace_matchup_favor = 'neutral'
        
        return context


class PlayerMatchupDetector:
    """Deep player-level matchup analysis."""
    
    def __init__(self):
        pass
    
    def analyze_player_matchup(self, player_name: str, opponent_team: str, sport: str, market: str) -> Dict:
        """Analyze specific player vs opponent matchup."""
        return {
            'historical_vs_opp': {},
            'recent_form': [],
            'home_away_split': {},
            'vs_position_rank': 0,
            'usage_rate': 0.0,
            'matchup_difficulty': 0.0,
        }
    
    def get_player_trends(self, player_name: str, sport: str, games: int = 10) -> Dict:
        """Get player trends over recent games."""
        return {
            'recent_avg': 0.0,
            'trend': 'stable',
            'consistency': 0.0,
            'home_away_split': {},
        }
    
    def get_usage_rate(self, player_name: str, sport: str) -> float:
        """Get player usage rate."""
        return 0.0
    
    def get_matchup_difficulty(self, player_name: str, opponent_team: str, sport: str, market: str) -> float:
        """Get matchup difficulty score (0-1, higher = tougher)."""
        return 0.5


class LineMovementDetector:
    """Detects and analyzes line movement patterns."""
    
    def __init__(self):
        pass
    
    def analyze_line_movement(self, game_id: str, sport: str) -> Dict:
        """Analyze line movement for a game."""
        return {
            'opening_spread': 0.0,
            'current_spread': 0.0,
            'spread_movement': 0.0,
            'opening_total': 0.0,
            'current_total': 0.0,
            'total_movement': 0.0,
            'reverse_line_movement': False,
            'steam_detected': False,
            'steam_side': None,
            'sharp_action_detected': False,
            'sharp_side': None,
            'money_percentage': 0.0,
            'ticket_percentage': 0.0,
            'money_vs_tickets': 0.0,
        }
    
    def detect_steam(self, game_id: str, sport: str) -> Dict:
        """Detect steam moves."""
        return {}
    
    def detect_reverse_line_movement(self, game_id: str, sport: str) -> bool:
        """Detect reverse line movement."""
        return False
    
    def get_sharp_side(self, game_id: str, sport: str) -> Optional[str]:
        """Identify sharp side."""
        return None


class MarketContextDetector:
    """Analyzes market context - public vs sharp money, consensus, etc."""
    
    def __init__(self):
        pass
    
    def get_market_context(self, game_id: str, sport: str) -> Dict:
        """Get comprehensive market context."""
        return {
            'public_betting_pct': 0.5,
            'sharp_side': None,
            'consensus_pick': None,
            'money_vs_tickets': 0.0,
            'line_movement_vs_public': 'neutral',
            'sharp_action_detected': False,
            'steam_moves': [],
            'reverse_line_movement': False,
        }
    
    def get_public_betting(self, game_id: str, sport: str) -> Dict:
        """Get public betting percentages."""
        return {}
    
    def get_sharp_action(self, game_id: str, sport: str) -> Dict:
        """Get sharp action indicators."""
        return {}
    
    def get_consensus(self, game_id: str, sport: str) -> Dict:
        """Get consensus picks."""
        return {}
    
    def detect_sharp_vs_public_disagreement(self, game_id: str, sport: str) -> bool:
        """Detect sharp vs public disagreement."""
        return False


class HistoricalPatternDetector:
    """Detects historical patterns and trends."""
    
    def __init__(self):
        pass
    
    def get_team_trends(self, team_abbr: str, sport: str, market: str, games: int = 20) -> Dict:
        """Get team trends for a market."""
        return {
            'ats_record': {'wins': 0, 'losses': 0, 'pushes': 0},
            'ats_trend': 'neutral',
            'overs_record': {'overs': 0, 'unders': 0, 'pushes': 0},
            'overs_trend': 'neutral',
            'home_ats': {'wins': 0, 'losses': 0},
            'away_ats': {'wins': 0, 'losses': 0},
            'home_overs': {'overs': 0, 'unders': 0},
            'away_overs': {'overs': 0, 'unders': 0},
            'rest_days_correlation': {},
            'revenge_game_record': {'wins': 0, 'losses': 0},
            'primetime_record': {'wins': 0, 'losses': 0},
            'divisional_record': {'wins': 0, 'losses': 0},
        }
    
    def get_h2h_trends(self, home_abbr: str, away_abbr: str, sport: str) -> Dict:
        """Get head-to-head trends."""
        return {
            'h2h_ats': {'home_wins': 0, 'away_wins': 0, 'pushes': 0},
            'h2h_overs': {'overs': 0, 'unders': 0, 'pushes': 0},
            'recent_h2h_winner': None,
            'h2h_streak': None,
        }
    
    def get_situational_splits(self, team_abbr: str, sport: str) -> Dict:
        """Get situational performance splits."""
        return {
            'rest_0_days': {'wins': 0, 'losses': 0},
            'rest_1_day': {'wins': 0, 'losses': 0},
            'rest_2_days': {'wins': 0, 'losses': 0},
            'rest_3plus_days': {'wins': 0, 'losses': 0},
            'after_win': {'wins': 0, 'losses': 0},
            'after_loss': {'wins': 0, 'losses': 0},
            'as_favorite': {'wins': 0, 'losses': 0},
            'as_underdog': {'wins': 0, 'losses': 0},
            'home_favorite': {'wins': 0, 'losses': 0},
            'away_underdog': {'wins': 0, 'losses': 0},
            'after_bye': {'wins': 0, 'losses': 0},
            'primetime': {'wins': 0, 'losses': 0},
            'divisional': {'wins': 0, 'losses': 0},
        }


class DeepResearchOrchestrator:
    """Orchestrates deep research across all detectors."""
    
    def __init__(self, sport: str = None):
        self.sport = sport
        self.context_detector = GameContextDetector(sport=sport)
        self.player_detector = PlayerMatchupDetector()
        self.line_movement_detector = LineMovementDetector()
        self.market_context_detector = MarketContextDetector()
        self.historical_detector = HistoricalPatternDetector()
    
    def deep_analyze_game(self, game_id: str, sport: str, home_team: str, away_team: str, 
                          game_date: datetime, market: str) -> GameContext:
        """Perform comprehensive deep research on a game."""
        # Use sport from constructor or parameter
        sport = sport or self.sport
        self.context_detector.sport = sport
        context = self.context_detector.build_game_context(game_id, sport, home_team, away_team, game_date)
        return context
    
    def generate_adjustment_hypotheses(self, context: GameContext, market: str, 
                                       current_performance: Dict) -> List[Dict]:
        """Generate hypotheses for why a market is underperforming and potential adjustments."""
        hypotheses = []
        
        if context.pace_category == PaceCategory.FAST and context.pace_matchup_favor == 'away':
            hypotheses.append({
                'type': 'pace_mismatch',
                'description': f"Fast pace favors away team but model underweights away pace",
                'adjustment_type': 'pace_weight',
                'suggested_change': 'increase_away_pace_weight',
                'confidence': 0.7,
            })
        
        if context.rivalry_intensity in (RivalryIntensity.HIGH, RivalryIntensity.INTENSE):
            hypotheses.append({
                'type': 'rivalry_factor',
                'description': f"High-intensity rivalry ({context.rivalry_intensity.value}) may affect scoring",
                'adjustment_type': 'rivalry_adjustment',
                'suggested_change': 'adjust_total_down',
                'confidence': 0.6,
            })
        
        if context.revenge_game:
            hypotheses.append({
                'type': 'revenge_factor',
                'description': f"Revenge game motivation may affect performance",
                'adjustment_type': 'revenge_adjustment',
                'suggested_change': 'increase_revenge_team_edge',
                'confidence': 0.65,
            })
        
        if context.reverse_line_movement:
            hypotheses.append({
                'type': 'reverse_line_movement',
                'description': 'Sharp money moving opposite public',
                'adjustment_type': 'sharp_follow',
                'suggested_change': 'follow_sharp_side',
                'confidence': 0.8,
            })
        
        if context.pace_category == PaceCategory.FAST and context.current_total:
            hypotheses.append({
                'type': 'pace_total_correlation',
                'description': 'Fast pace correlates with overs',
                'adjustment_type': 'total_adjustment',
                'suggested_change': 'increase_total_weight',
                'confidence': 0.7,
            })
        
        return hypotheses


__all__ = [
    'GameContext',
    'PaceCategory',
    'RivalryIntensity',
    'QBChange',
    'InjuryImpact',
    'QBChangeDetector',
    'InjuryImpactDetector',
    'WeatherImpactDetector',
    'GameContextDetector',
    'PlayerMatchupDetector',
    'LineMovementDetector',
    'MarketContextDetector',
    'HistoricalPatternDetector',
    'DeepResearchOrchestrator',
]