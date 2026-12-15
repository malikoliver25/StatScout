"""
NBA API Integration (nba_api package).
130+ NBA.com endpoints: PBP, shots, box scores, player tracking, no API key.
Renamed from nba_api to avoid shadowing the installed nba_api package.
"""
import pandas as pd
from typing import Dict, List, Optional, Any

try:
    from nba_api.stats.endpoints import (
        leaguegamefinder, playbyplayv2, boxscoretraditionalv2,
        shotchartdetail, playergamelog, teamgamelog,
        leaguedashplayerstats, leaguedashteamstats,
        playercareerstats, commonplayerinfo
    )
    from nba_api.stats.static import players, teams
    NBA_API_AVAILABLE = True
except ImportError:
    NBA_API_AVAILABLE = False

def check_available() -> bool:
    return NBA_API_AVAILABLE

# Player Game Logs
def get_player_gamelog(player_id: str, season: str = "2024-25", season_type: str = "Regular Season") -> pd.DataFrame:
    if not NBA_API_AVAILABLE:
        return pd.DataFrame()
    gamelog = playergamelog.PlayerGameLog(
        player_id=player_id, season=season, season_type_all_star=season_type
    )
    return gamelog.get_data_frames()[0]

# Team Game Logs
def get_team_gamelog(team_id: str, season: str = "2024-25", season_type: str = "Regular Season") -> pd.DataFrame:
    if not NBA_API_AVAILABLE:
        return pd.DataFrame()
    gamelog = teamgamelog.TeamGameLog(team_id=team_id, season=season, season_type_all_star=season_type)
    return gamelog.get_data_frames()[0]

# Play-by-Play
def get_pbp(game_id: str) -> pd.DataFrame:
    if not NBA_API_AVAILABLE:
        return pd.DataFrame()
    pbp = playbyplayv2.PlayByPlayV2(game_id=game_id)
    return pbp.get_data_frames()[0]

# Box Score
def get_box_score(game_id: str) -> pd.DataFrame:
    if not NBA_API_AVAILABLE:
        return pd.DataFrame()
    box = boxscoretraditionalv2.BoxScoreTraditionalV2(game_id=game_id)
    return box.get_data_frames()[0]

# Shot Chart
def get_shot_chart(player_id: str, season: str = "2024-25", season_type: str = "Regular Season") -> pd.DataFrame:
    if not NBA_API_AVAILABLE:
        return pd.DataFrame()
    shots = shotchartdetail.ShotChartDetail(
        player_id=player_id, season_nullable=season, season_type_all_star=season_type
    )
    return shots.get_data_frames()[0]

# Player Stats (Dashboard)
def get_player_stats(season: str = "2024-25", season_type: str = "Regular Season", per_mode: str = "PerGame") -> pd.DataFrame:
    if not NBA_API_AVAILABLE:
        return pd.DataFrame()
    stats = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season, season_type_all_star=season_type, per_mode_detailed=per_mode
    )
    return stats.get_data_frames()[0]

# Team Stats (Dashboard)
def get_team_stats(season: str = "2024-25", season_type: str = "Regular Season", per_mode: str = "PerGame") -> pd.DataFrame:
    if not NBA_API_AVAILABLE:
        return pd.DataFrame()
    stats = leaguedashteamstats.LeagueDashTeamStats(
        season=season, season_type_all_star=season_type, per_mode_detailed=per_mode
    )
    return stats.get_data_frames()[0]

# Player Career Stats
def get_player_career(player_id: str) -> pd.DataFrame:
    if not NBA_API_AVAILABLE:
        return pd.DataFrame()
    career = playercareerstats.PlayerCareerStats(player_id=player_id)
    return career.get_data_frames()[0]

# Player Info
def get_player_info(player_id: str) -> Dict:
    if not NBA_API_AVAILABLE:
        return {}
    info = commonplayerinfo.CommonPlayerInfo(player_id=player_id)
    df = info.get_data_frames()[0]
    return df.iloc[0].to_dict() if not df.empty else {}

# Find Player ID by Name
def find_player_id(name: str) -> Optional[str]:
    if not NBA_API_AVAILABLE:
        return None
    all_players = players.get_players()
    matches = [p for p in all_players if name.lower() in p["full_name"].lower()]
    return matches[0]["id"] if matches else None

# Find Team ID by Name
def find_team_id(name: str) -> Optional[str]:
    if not NBA_API_AVAILABLE:
        return None
    all_teams = teams.get_teams()
    matches = [t for t in all_teams if name.lower() in t["full_name"].lower()]
    return matches[0]["id"] if matches else None

# Game Finder
def find_games(team_id: str = None, season: str = "2024-25", season_type: str = "Regular Season", date_from: str = None, date_to: str = None) -> pd.DataFrame:
    if not NBA_API_AVAILABLE:
        return pd.DataFrame()
    finder = leaguegamefinder.LeagueGameFinder(
        team_id_nullable=team_id, season_nullable=season, season_type_nullable=season_type
    )
    return finder.get_data_frames()[0]

# Get all players
def get_all_players() -> List[Dict]:
    if not NBA_API_AVAILABLE:
        return []
    return players.get_players()

# Get all teams
def get_all_teams() -> List[Dict]:
    if not NBA_API_AVAILABLE:
        return []
    return teams.get_teams()


__all__ = [
    "check_available", "get_player_gamelog", "get_team_gamelog", "get_pbp",
    "get_box_score", "get_shot_chart", "get_player_stats", "get_team_stats",
    "get_player_career", "get_player_info", "find_player_id", "find_team_id",
    "find_games", "get_all_players", "get_all_teams",
]
