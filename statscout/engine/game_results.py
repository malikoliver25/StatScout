"""
Full game results table populated from ESPN/CFBD APIs.
Provides unbiased game results for all leagues (not just games we bet on).
Used for Glicko2 rating updates and model calibration.
"""

from __future__ import annotations
import sqlite3
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

try:
    from ..fetch import espn
    from ..fetch import league_apis as la
except ImportError:
    pass

# Schema for game_results table
GAME_RESULTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS game_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sport TEXT NOT NULL,
    event_id TEXT NOT NULL,           -- ESPN event ID or CFBD game ID
    event_label TEXT NOT NULL,        -- "TEAM1 vs TEAM2"
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    home_score REAL NOT NULL,
    away_score REAL NOT NULL,
    home_win INTEGER NOT NULL,        -- 1 if home won, 0 if away won, -1 for push/tie
    game_date TIMESTAMP NOT NULL,     -- Game date (UTC)
    season INTEGER,                   -- Season year
    week INTEGER,                     -- Week number (if applicable)
    is_postseason INTEGER DEFAULT 0,  -- 1 if postseason
    is_final INTEGER DEFAULT 1,       -- 1 if final, 0 if not final
    source TEXT NOT NULL,             -- 'espn', 'cfbd', 'nflverse', 'mlbstatsapi', etc.
    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(sport, event_id)
);

CREATE INDEX IF NOT EXISTS idx_game_results_sport_date ON game_results(sport, game_date);
CREATE INDEX IF NOT EXISTS idx_game_results_teams ON game_results(home_team, away_team);
"""

class GameResultsStore:
    """Stores and retrieves full game results from ESPN/CFBD APIs."""
    
    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self._lock = threading.Lock()
        self._ensure_tables()
    
    def _ensure_tables(self):
        """Create game_results table if it doesn't exist."""
        with self._lock:
            self.db.executescript(GAME_RESULTS_SCHEMA)
            self.db.commit()
    
    def _normalize_team(self, name: str) -> str:
        """Normalize team name for matching."""
        from ..engine.calibrate import _normalize_team
        return _normalize_team(name)
    
    def upsert_result(self, sport: str, event_id: str, event_label: str,
                      home_team: str, away_team: str,
                      home_score: float, away_score: float,
                      game_date: datetime, season: Optional[int] = None,
                      week: Optional[int] = None, is_postseason: int = 0,
                      source: str = "espn") -> int:
        """Insert or update a game result. Returns the row ID."""
        if home_score > away_score:
            home_win = 1
        elif home_score < away_score:
            home_win = 0
        else:
            home_win = -1  # tie
        
        # Extract season from game_date if not provided
        if season is None:
            season = game_date.year
            # Adjust for sports where season spans year boundary
            if game_date.month >= 7:  # NFL, CFB, NBA seasons start mid-year
                season = game_date.year
            else:
                season = game_date.year - 1
        
        with self._lock:
            cursor = self.db.execute("""
                INSERT INTO game_results 
                (sport, event_id, event_label, home_team, away_team, 
                 home_score, away_score, home_win, game_date, 
                 season, week, is_postseason, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sport, event_id) DO UPDATE SET
                    home_score = excluded.home_score,
                    away_score = excluded.away_score,
                    home_win = excluded.home_win,
                    game_date = excluded.game_date,
                    season = excluded.season,
                    week = excluded.week,
                    is_postseason = excluded.is_postseason,
                    is_final = 1,
                    fetched_at = CURRENT_TIMESTAMP
            """, (sport, event_id, event_label, 
                  home_team, away_team, 
                  home_score, away_score, 
                  1 if home_score > away_score else (0 if home_score < away_score else -1),
                  game_date.isoformat(), 
                  season, week, 1, source))
            self.db.commit()
            return cursor.lastrowid
    
    def get_results(self, sport: str, start_date: Optional[datetime] = None, 
                    end_date: Optional[datetime] = None, 
                    limit: int = 1000) -> List[Dict]:
        """Get game results for a sport within date range."""
        query = """
            SELECT sport, event_id, event_label, home_team, away_team,
                   home_score, away_score, home_win, game_date, season, week, is_postseason, source
            FROM game_results
            WHERE sport = ?
        """
        params = [sport]
        if start_date:
            query += " AND game_date >= ?"
            params.append(start_date.isoformat())
        if end_date:
            query += " AND game_date <= ?"
            params.append(end_date.isoformat())
        query += " ORDER BY game_date DESC LIMIT ?"
        params.append(limit)
        
        cursor = self.db.execute(query, params)
        columns = [desc[0] for desc in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]
    
    def get_team_results(self, sport: str, team: str, 
                         start_date: Optional[datetime] = None,
                         end_date: Optional[datetime] = None,
                         limit: int = 100) -> List[Dict]:
        """Get all results for a specific team."""
        query = """
            SELECT sport, event_id, event_label, home_team, away_team,
                   home_score, away_score, home_win, game_date, season, week, is_postseason, source
            FROM game_results
            WHERE sport = ? AND (home_team = ? OR away_team = ?)
        """
        params = [sport, team, team]
        if start_date:
            query += " AND game_date >= ?"
            params.append(start_date.isoformat())
        if end_date:
            query += " AND game_date <= ?"
            params.append(end_date.isoformat())
        query += " ORDER BY game_date DESC LIMIT ?"
        params.append(limit)
        
        cursor = self.db.execute(query, params)
        columns = [desc[0] for desc in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]


def fetch_espn_scores(sport: str, days_back: int = 7) -> List[Dict]:
    """Fetch recent game results from ESPN for a sport."""
    results = []
    try:
        # Get scoreboard for the last N days
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        # ESPN scoreboard endpoint
        scoreboard = espn.scoreboard(sport, days_back=days_back)
        if not scoreboard or "events" not in scoreboard:
            return []
        
        for event in scoreboard["events"]:
            if event.get("status", {}).get("type", {}).get("completed", False):
                competition = event.get("competitions", [{}])[0]
                competitors = competition.get("competitors", [])
                if len(competitors) != 2:
                    continue
                
                home = next((c for c in competitors if c.get("homeAway") == "home"), {})
                away = next((c for c in competitors if c.get("homeAway") == "away"), {})
                
                home_team = home.get("team", {}).get("displayName", "")
                away_team = away.get("team", {}).get("displayName", "")
                
                try:
                    home_score = float(home.get("score", 0))
                    away_score = float(away.get("score", 0))
                except (ValueError, TypeError):
                    continue
                
                event_id = event.get("id", "")
                event_date = event.get("date", "")
                
                try:
                    game_date = datetime.fromisoformat(event_date.replace("Z", "+00:00"))
                except:
                    game_date = datetime.now()
                
                results.append({
                    "event_id": event_id,
                    "event_label": f"{away_team} vs {home_team}",
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_score": home_score,
                    "away_score": away_score,
                    "game_date": game_date,
                    "sport": event_id.split("_")[0] if "_" in event_id else "unknown",
                    "source": "espn"
                })
    except Exception as e:
        import sys
        print(f"ESPN scoreboard fetch failed for {sport}: {e}", file=sys.stderr)
    
    return results


def fetch_cfbd_results(year: int = None) -> List[Dict]:
    """Fetch CFB game results from CFBD API."""
    results = []
    if year is None:
        year = datetime.now().year
    try:
        # Use existing cfbd_elo_ratings fetcher pattern
        from ..fetch import league_apis as la
        games = la.cfbd_games(year=year)
        if not games:
            return []
        
        for game in games:
            if game.get("home_points") is not None and game.get("away_points") is not None:
                home_team = game.get("home_team", "")
                away_team = game.get("away_team", "")
                
                try:
                    game_date = datetime.fromisoformat(game.get("start_date", "").replace("Z", "+00:00"))
                except:
                    game_date = datetime.now()
                
                results.append({
                    "event_id": f"cfbd_{game.get('id', '')}",
                    "event_label": f"{away_team} vs {home_team}",
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_score": float(game.get("home_points", 0)),
                    "away_score": float(game.get("away_points", 0)),
                    "game_date": game_date,
                    "season": year,
                    "week": game.get("week"),
                    "is_postseason": 1 if game.get("season_type") == "postseason" else 0,
                    "source": "cfbd"
                })
    except Exception as e:
        import sys
        print(f"CFBD results fetch failed: {e}", file=sys.stderr)
    
    return results


def fetch_nflverse_results(year: int = None) -> List[Dict]:
    """Fetch NFL game results from nflverse (nfl-data-py)."""
    results = []
    try:
        import nfl_data_py as nfl
        if year is None:
            year = datetime.now().year
        # nflverse has schedule + results
        sched = nfl.import_schedules([year])
        for _, row in sched.iterrows():
            if pd.notna(row.get("home_score")) and pd.notna(row.get("away_score")):
                try:
                    game_date = datetime.fromisoformat(str(row["gameday"]))
                except:
                    game_date = datetime.now()
                
                results.append({
                    "event_id": f"nflverse_{row.get('game_id', '')}",
                    "event_label": f"{row['away_team']} vs {row['home_team']}",
                    "home_team": row.get("home_team", ""),
                    "away_team": row.get("away_team", ""),
                    "home_score": float(row.get("home_score", 0)),
                    "away_score": float(row.get("away_score", 0)),
                    "game_date": game_date,
                    "season": year,
                    "week": row.get("week"),
                    "is_postseason": 1 if row.get("game_type") == "POST" else 0,
                    "source": "nflverse"
                })
    except Exception as e:
        import sys
        print(f"nflverse fetch failed: {e}", file=sys.stderr)
    
    return results


def backfill_game_results(db: sqlite3.Connection, days_back: int = 365) -> Dict:
    """
    Backfill game results from all sources into game_results table.
    Returns counts of games inserted per source.
    """
    store = GameResultsStore(db)
    counts = {"espn": 0, "cfbd": 0, "nflverse": 0, "errors": 0}
    
    # ESPN scores for all active sports
    sports = ["americanfootball_nfl", "basketball_nba", "basketball_ncaab", 
              "americanfootball_ncaaf", "icehockey_nhl", "baseball_mlb"]
    
    for sport in sports:
        try:
            results = fetch_espn_scores(sport, days_back=days_back)
            for r in results:
                r["sport"] = r.pop("sport", "")
                try:
                    store.upsert_result(**r)
                    counts["espn"] += 1
                except Exception as e:
                    counts["errors"] += 1
        except Exception as e:
            counts["errors"] += 1
    
    # CFBD
    try:
        year = datetime.now().year
        results = fetch_cfbd_results(year)
        for r in results:
            r["sport"] = "americanfootball_ncaaf"
            store.upsert_result(**r)
            counts["cfbd"] += 1
    except Exception:
        counts["errors"] += 1
    
    # NFLVerse
    try:
        results = fetch_nflverse_results()
        for r in results:
            r["sport"] = "americanfootball_nfl"
            store.upsert_result(**r)
            counts["nflverse"] += 1
    except Exception:
        counts["errors"] += 1
    
    return counts


def update_glicko2_from_game_results(db: sqlite3.Connection) -> int:
    """
    Update Glicko2 ratings from the game_results table (unbiased full results).
    This replaces the biased picks-based update.
    """
    from .glicko2 import get_glicko2_engine
    
    engine = get_glicko2_engine(db)
    
    # Get all games that haven't been processed for Glicko2
    cursor = db.execute("""
        SELECT sport, event_id, home_team, away_team, home_score, away_score, game_date
        FROM game_results
        WHERE is_final = 1
        AND NOT EXISTS (
            SELECT 1 FROM glicko2_updates gu 
            WHERE gu.game_id = game_results.event_id
        )
        ORDER BY game_date
    """)
    
    updated = 0
    for row in cursor.fetchall():
        sport, event_id, home_team, away_team, home_score, away_score, game_date = row
        try:
            engine.update_from_game(
                sport=row[0],
                team_a=row[2],  # home_team
                team_b=row[3],  # away_team
                score_a=row[4],  # home_score
                score_b=row[5],  # away_score
                game_id=row[1],  # event_id
                game_date=str(row[6])[:10]  # date part
            )
            updated += 1
        except Exception:
            pass
    
    return updated


# Global store instance
_game_results_store: Optional[GameResultsStore] = None
_store_lock = threading.Lock()


def get_game_results_store(db: sqlite3.Connection) -> GameResultsStore:
    """Get or create global GameResultsStore."""
    global _game_results_store
    with _store_lock:
        if _game_results_store is None:
            _game_results_store = GameResultsStore(db)
        return _game_results_store