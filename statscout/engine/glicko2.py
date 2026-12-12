"""
Local Glicko2 rating system for all leagues.
Updates after every graded game, provides rating + deviation (uncertainty).
Integrates with existing rating_scale system in score.py.
"""

from __future__ import annotations
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Optional, List, Tuple
from collections import defaultdict

try:
    import bpl
    BPL_AVAILABLE = True
except ImportError:
    BPL_AVAILABLE = False

# Glicko2 constants
DEFAULT_RATING = 1500.0
DEFAULT_DEVIATION = 350.0
DEFAULT_VOLATILITY = 0.06
TAU = 0.5  # System constant for volatility updates


@dataclass
class Glicko2Rating:
    """Glicko2 rating with deviation and volatility."""
    rating: float = DEFAULT_RATING
    deviation: float = DEFAULT_DEVIATION
    volatility: float = DEFAULT_VOLATILITY

    def to_tuple(self) -> Tuple[float, float, float]:
        return (self.rating, self.deviation, self.volatility)

    @classmethod
    def from_tuple(cls, t: Tuple[float, float, float]) -> "Glicko2Rating":
        return cls(rating=t[0], deviation=t[1], volatility=t[2])


class Glicko2Engine:
    """
    Local Glicko2 engine that updates ratings from graded games.
    Stores ratings in SQLite, updates after every graded game.
    """

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self._lock = threading.Lock()
        self._ratings_cache: Dict[str, Dict[str, Glicko2Rating]] = {}  # sport -> team -> rating
        self._initialized = False

    def _ensure_tables(self):
        """Create ratings tables if they don't exist."""
        with self._lock:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS glicko2_ratings (
                    sport TEXT NOT NULL,
                    team TEXT NOT NULL,
                    rating REAL NOT NULL DEFAULT 1500.0,
                    deviation REAL NOT NULL DEFAULT 350.0,
                    volatility REAL NOT NULL DEFAULT 0.06,
                    games_played INTEGER NOT NULL DEFAULT 0,
                    last_updated TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (sport, team)
                );

                CREATE INDEX IF NOT EXISTS idx_glicko2_sport ON glicko2_ratings(sport);

                CREATE TABLE IF NOT EXISTS glicko2_updates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sport TEXT NOT NULL,
                    team TEXT NOT NULL,
                    old_rating REAL NOT NULL,
                    new_rating REAL NOT NULL,
                    old_deviation REAL NOT NULL,
                    new_deviation REAL NOT NULL,
                    game_id TEXT,
                    game_date TIMESTAMP,
                    result TEXT,  -- 'win', 'loss', 'draw'
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
            """)
            self.db.commit()

    def _load_ratings(self, sport: str) -> Dict[str, Glicko2Rating]:
        """Load all ratings for a sport from database."""
        if sport in self._ratings_cache:
            return self._ratings_cache[sport]

        cursor = self.db.execute(
            "SELECT team, rating, deviation, volatility FROM glicko2_ratings WHERE sport = ?",
            (sport,)
        )
        ratings = {}
        for row in cursor.fetchall():
            team, rating, deviation, volatility = row
            ratings[team] = Glicko2Rating(
                rating=rating,
                deviation=deviation,
                volatility=volatility
            )
        self._ratings_cache[sport] = ratings
        return ratings

    def get_rating(self, sport: str, team: str) -> Glicko2Rating:
        """Get rating for a team, initializing if needed."""
        ratings = self._load_ratings(sport)
        if team not in ratings:
            ratings[team] = Glicko2Rating()
            self._save_rating(sport, team, ratings[team])
        return ratings[team]

    def _save_rating(self, sport: str, team: str, rating: Glicko2Rating):
        """Save a single rating to database."""
        with self._lock:
            self.db.execute("""
                INSERT INTO glicko2_ratings (sport, team, rating, deviation, volatility, games_played, last_updated)
                VALUES (?, ?, ?, ?, ?, 
                    COALESCE((SELECT games_played FROM glicko2_ratings WHERE sport = ? AND team = ?), 0),
                    CURRENT_TIMESTAMP)
                ON CONFLICT(sport, team) DO UPDATE SET
                    rating = excluded.rating,
                    deviation = excluded.deviation,
                    volatility = excluded.volatility,
                    games_played = games_played + 1,
                    last_updated = CURRENT_TIMESTAMP
            """, (sport, team, rating.rating, rating.deviation, rating.volatility, sport, team))
            self.db.commit()

    def _log_update(self, sport: str, team: str, old: Glicko2Rating, new: Glicko2Rating,
                    game_id: str, game_date: str, result: str):
        """Log rating update for audit trail."""
        with self._lock:
            self.db.execute("""
                INSERT INTO glicko2_updates 
                (sport, team, old_rating, new_rating, old_deviation, new_deviation, 
                 game_id, game_date, result)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (sport, team, old.rating, new.rating, old.deviation, new.deviation,
                  game_id, game_date, result))
            self.db.commit()

    def update_from_game(self, sport: str, team_a: str, team_b: str, 
                         score_a: int, score_b: int, game_id: str, game_date: str):
        """
        Update ratings from a completed game.
        
        Args:
            sport: Sport identifier
            team_a: Team A name
            team_b: Team B name
            score_a: Team A score
            score_b: Team B score
            game_id: Game identifier
            game_date: Game date string
        """
        # Determine result from team A perspective
        if score_a > score_b:
            result_a, result_b = 1.0, 0.0
        elif score_a < score_b:
            result_a, result_b = 0.0, 1.0
        else:
            result_a, result_b = 0.5, 0.5

        # Get current ratings
        rating_a = self.get_rating(sport, team_a)
        rating_b = self.get_rating(sport, team_b)

        # Use bpl if available, else manual Glicko2 update
        if BPL_AVAILABLE:
            self._update_bpl(sport, team_a, team_b, result_a, result_b, game_id, game_date)
        else:
            self._update_manual(sport, team_a, team_b, result_a, result_b, game_id, game_date)

    def _update_bpl(self, sport: str, team_a: str, team_b: str, 
                    result_a: float, result_b: float, game_id: str, game_date: str):
        """Update using bpl library."""
        try:
            # Get current ratings
            ra = self.get_rating(sport, team_a)
            rb = self.get_rating(sport, team_b)

            # Create bpl players
            player_a = bpl.Player(rating=ra.rating, rd=ra.deviation, vol=ra.volatility)
            player_b = bpl.Player(rating=rb.rating, rd=rb.deviation, vol=rb.volatility)

            # Update based on result
            if result_a == 1.0 and result_b == 0.0:
                player_a.update_player([rb.rating], [rb.deviation], [1.0])
                player_b.update_player([ra.rating], [ra.deviation], [0.0])
            elif result_a == 0.0 and result_b == 1.0:
                player_a.update_player([rb.rating], [rb.deviation], [0.0])
                player_b.update_player([ra.rating], [ra.deviation], [1.0])
            else:
                player_a.update_player([rb.rating], [rb.deviation], [0.5])
                player_b.update_player([ra.deviation], [rb.deviation], [0.5])

            # Save updated ratings
            new_a = Glicko2Rating(rating=player_a.rating, deviation=player_a.rd, volatility=player_a.vol)
            new_b = Glicko2Rating(rating=player_b.rating, deviation=player_b.rd, volatility=player_b.vol)

            self._save_rating(sport, team_a, new_a)
            self._save_rating(sport, team_b, new_b)

            # Log updates
            self._log_update(sport, team_a, 
                           Glicko2Rating(ra.rating, ra.deviation, ra.volatility), new_a,
                           "", "", "win" if result_a > 0.5 else "loss" if result_a < 0.5 else "draw")
            self._log_update(sport, team_b,
                           Glicko2Rating(rb.rating, rb.deviation, rb.volatility), new_b,
                           "", "", "win" if result_b > 0.5 else "loss" if result_b < 0.5 else "draw")

        except Exception as e:
            import sys
            print(f"Glicko2 bpl update failed: {e}", file=sys.stderr)
            self._update_manual(sport, team_a, team_b, 
                              1.0 if result_a > 0.5 else 0.0 if result_a < 0.5 else 0.5,
                              1.0 if result_b > 0.5 else 0.0 if result_b < 0.5 else 0.5,
                              "", "")

    def _update_manual(self, sport: str, team_a: str, team_b: str,
                       result_a: float, result_b: float, game_id: str, game_date: str):
        """Manual Glicko2 update (fallback when bpl not available)."""
        ra = self.get_rating(sport, team_a)
        rb = self.get_rating(sport, team_b)

        # Simplified Glicko2 update (single opponent)
        q = 0.00575646273  # ln(10)/400

        # Expected score
        def expected(r_a, r_b, rd_a, rd_b):
            g = 1 / (1 + 3 * rd_b**2 / 3.14159**2)**0.5
            return 1 / (1 + 10**(-g * (r_a - r_b) / 400))

        e_a = expected(ra.rating, rb.rating, ra.deviation, rb.deviation)
        e_b = expected(rb.rating, ra.rating, rb.deviation, ra.deviation)

        # Rating deviation update
        d2_a = 1 / (q**2 * g(rb.deviation)**2 * e_a * (1 - e_a)) if e_a not in (0, 1) else float('inf')
        d2_b = 1 / (q**2 * g(ra.deviation)**2 * e_b * (1 - e_b)) if e_b not in (0, 1) else float('inf')

        def g(rd):
            return 1 / (1 + 3 * rd**2 / 3.14159**2)**0.5

        # New ratings
        new_rating_a = ra.rating + q * g(rb.deviation) * (result_a - e_a) * d2_a / (1/ra.deviation**2 + 1/d2_a)
        new_rating_b = rb.rating + q * g(ra.deviation) * (result_b - e_b) * d2_b / (1/rb.deviation**2 + 1/d2_b)

        # New deviations
        new_dev_a = (1/ra.deviation**2 + 1/d2_a)**-0.5 if d2_a != float('inf') else ra.deviation
        new_dev_b = (1/rb.deviation**2 + 1/d2_b)**-0.5 if d2_b != float('inf') else rb.deviation

        new_a = Glicko2Rating(rating=new_rating_a, deviation=new_dev_a, volatility=ra.volatility)
        new_b = Glicko2Rating(rating=new_rating_b, deviation=new_dev_b, volatility=rb.volatility)

        self._save_rating(sport, team_a, new_a)
        self._save_rating(sport, team_b, new_b)

        self._log_update(sport, team_a, ra, new_a, "", "", 
                        "win" if result_a > 0.5 else "loss" if result_a < 0.5 else "draw")
        self._log_update(sport, team_b, rb, new_b, "", "",
                        "win" if result_b > 0.5 else "loss" if result_b < 0.5 else "draw")

    def get_rating_dict(self, sport: str) -> Dict[str, Dict]:
        """Get all ratings for a sport as dict for score.py integration."""
        ratings = self._load_ratings(sport)
        return {
            team: {
                "rating": r.rating,
                "deviation": r.deviation,
                "volatility": r.volatility
            }
            for team, r in ratings.items()
        }

    def get_rating_for_team(self, sport: str, team: str) -> Optional[Dict]:
        """Get rating for a specific team."""
        r = self.get_rating(sport, team)
        return {
            "rating": r.rating,
            "deviation": r.deviation,
            "volatility": r.volatility
        }

    def process_pending_games(self):
        """Process all graded games that haven't been rated yet."""
        cursor = self.db.execute("""
            SELECT p.event_id, p.sport, p.event_label, p.result, p.ts,
                   p.home_team, p.away_team, p.home_score, p.away_score
            FROM picks p
            WHERE p.result IS NOT NULL
            AND NOT EXISTS (
                SELECT 1 FROM glicko2_updates gu 
                WHERE gu.game_id = p.event_id
            )
            ORDER BY p.ts
        """)

        for row in cursor.fetchall():
            event_id, sport, event_label, result, ts, home_team, away_team, home_score, away_score = row
            if home_score is not None and away_score is not None:
                self.update_from_game(
                    sport=sport,
                    team_a=home_team,
                    team_b=away_team,
                    score_a=home_score,
                    score_b=away_score,
                    game_id=event_id,
                    game_date=datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
                )


# Global engine instance
_glicko2_engine: Optional[Glicko2Engine] = None
_engine_lock = threading.Lock()


def get_glicko2_engine(db: sqlite3.Connection) -> Glicko2Engine:
    """Get or create global Glicko2 engine."""
    global _glicko2_engine
    with _engine_lock:
        if _glicko2_engine is None:
            _glicko2_engine = Glicko2Engine(db)
            _glicko2_engine._ensure_tables()
        return _glicko2_engine


def update_ratings_from_picks(db: sqlite3.Connection):
    """Update Glicko2 ratings from all graded picks."""
    engine = get_glicko2_engine(db)
    engine.process_pending_games()


def get_glicko2_ratings(sport: str, db: sqlite3.Connection) -> Dict[str, Dict]:
    """Get all Glicko2 ratings for a sport."""
    engine = get_glicko2_engine(db)
    return engine.get_rating_dict(sport)


def get_glicko2_rating(team: str, sport: str, db: sqlite3.Connection) -> Optional[Dict]:
    """Get Glicko2 rating for a specific team."""
    engine = get_glicko2_engine(db)
    return engine.get_rating_for_team(sport, team)