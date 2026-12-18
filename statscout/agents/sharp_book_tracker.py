"""
SharpBookTrackerAgent - Tracks sharp book (Pinnacle, Circa, BetOnline, Bookmaker) line movements.
Authenticates steam moves, detects sharp divergence from public books.
All free data from Odds API.
"""
import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any
from .. import db as dbmod
from ..engine import odds_math as om
from .base import BaseAgent, AgentConfig, Event, EventBus


# Sharp books that lead the market
SHARP_BOOKS = ["pinnacle", "circa", "betonline", "bookmaker", "lowvig"]
PUBLIC_BOOKS = ["fanduel", "draftkings", "betmgm", "betrivers", "espnbet", "hardrockbet", "prizepicks", "underdog"]
# Exchange books for fair value - use actual sharp books that are fetched from Odds API
# These are the sharp books that lead the market and have free Odds API access
EXCHANGE_BOOKS = ["pinnacle", "circa", "betonline", "bookmaker", "lowvig"]

# Minimum divergence to flag (15pp = 15 percentage points)
SHARP_DIVERGENCE_THRESHOLD = 0.15
MIN_BOOKS_FOR_STEAM = 3
STEAM_WINDOW_MIN = 5
MIN_LINE_MOVE = 0.5

# Exchange fair value settings
EXCHANGE_MIN_LIQUIDITY = 1000  # Minimum liquidity for valid fair value
EXCHANGE_MAX_SPREAD_PCT = 0.02  # Max spread as % of mid (2%)


@dataclass
class LineSnapshot:
    """Single book's line at a point in time."""
    book: str
    market: str
    outcome: str
    price: int
    point: Optional[float]
    ts: float


@dataclass
class SharpDivergence:
    """Detected sharp vs public divergence."""
    event_id: str
    sport: str
    market: str
    outcome: str
    sharp_books: List[str]
    public_books: List[str]
    sharp_line: float
    public_line: float
    divergence_pp: float
    ts: float
    direction: str  # "sharp_favorite" or "sharp_underdog"


@dataclass
class SteamMove:
    """Authenticated steam move across sharp books."""
    event_id: str
    sport: str
    market: str
    outcome: str
    books: List[str]
    old_line: float
    new_line: float
    move_size: float
    ts: float
    is_sharp: bool


class SharpBookTrackerAgent(BaseAgent):
    """Tracks sharp book movements and authenticates market moves."""
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._line_history: Dict[str, List[LineSnapshot]] = defaultdict(list)
        self._divergences: List[SharpDivergence] = []
        self._steam_moves: List[SteamMove] = []
        self._last_check: Dict[str, float] = {}
        self._running = False
    
    async def _on_start(self) -> None:
        self._running = True
        self.logger.info("SharpBookTrackerAgent started")
    
    async def _on_stop(self) -> None:
        self._running = False
        self.logger.info("SharpBookTrackerAgent stopped")
    
    async def _run_once(self) -> None:
        """Periodic check for sharp movements."""
        if not self._running:
            return
        
        try:
            await self._check_sharp_movements()
        except Exception as e:
            self.logger.error(f"Sharp book check failed: {e}")
    
    async def _check_sharp_movements(self) -> None:
        """Check for sharp divergences and steam moves."""
        # Get recent odds snapshots from DB
        db = dbmod.connect()
        cutoff = time.time() - 3600  # Last hour
        
        rows = db.execute("""
            SELECT event_id, sport, market, outcome, book, price, point, ts
            FROM odds_snapshots
            WHERE ts >= ?
            ORDER BY event_id, market, outcome, book, ts
        """, (cutoff,)).fetchall()
        
        # Group by event/market/outcome
        by_key = defaultdict(list)
        for r in rows:
            key = (r["event_id"], r["market"], r["outcome"])
            by_key[key].append(LineSnapshot(
                book=r["book"],
                market=r["market"],
                outcome=r["outcome"],
                price=r["price"],
                point=r["point"],
                ts=r["ts"]
            ))
        
        # Analyze each market
        for (event_id, market, outcome), snaps in by_key.items():
            if len(snaps) < 2:
                continue
            
            sport = self._get_sport(event_id, db)
            
            # Check sharp divergence
            div = self._detect_sharp_divergence(event_id, sport, market, outcome, snaps)
            if div:
                self._divergences.append(div)
                await self._emit_divergence(div)
            
            # Check steam moves
            steam = self._detect_steam(event_id, sport, market, outcome, snaps)
            if steam:
                self._steam_moves.append(steam)
                await self._emit_steam(steam)
        
        db.close()
    
    def _get_sport(self, event_id: str, db) -> str:
        """Get sport for event."""
        row = db.execute("SELECT sport FROM events WHERE id = ?", (event_id,)).fetchone()
        return row["sport"] if row else ""
    
    def _detect_sharp_divergence(self, event_id: str, sport: str, market: str, outcome: str, 
                                  snaps: List[LineSnapshot]) -> Optional[SharpDivergence]:
        """Detect sharp vs public book divergence."""
        sharp_lines = []
        public_lines = []
        
        for snap in snaps:
            line_val = snap.point if snap.point is not None else snap.price
            if snap.book in SHARP_BOOKS:
                sharp_lines.append((snap.book, line_val, snap.ts))
            elif snap.book in PUBLIC_BOOKS:
                public_lines.append((snap.book, line_val, snap.ts))
        
        if not sharp_lines or not public_lines:
            return None
        
        # Get latest from each by timestamp
        sharp_latest = max(sharp_lines, key=lambda x: x[2])[1]
        public_latest = max(public_lines, key=lambda x: x[2])[1]
        
        # Calculate divergence in percentage points
        if market in ("spreads", "spread"):
            div = abs(sharp_latest - public_latest)
            div_pp = div / 10.0  # Rough conversion
        elif market in ("totals", "total"):
            div = abs(sharp_latest - public_latest)
            div_pp = div / 50.0
        else:  # h2h/moneyline
            sharp_imp = om.breakeven_pct(sharp_latest)
            public_imp = om.breakeven_pct(public_latest)
            div_pp = abs(sharp_imp - public_imp)
        
        if div_pp >= SHARP_DIVERGENCE_THRESHOLD:
            return SharpDivergence(
                event_id=event_id,
                sport=sport,
                market=market,
                outcome=outcome,
                sharp_books=[b for b, _ in sharp_lines],
                public_books=[b for b, _ in public_lines],
                sharp_line=sharp_latest,
                public_line=public_latest,
                divergence_pp=div_pp,
                ts=time.time(),
                direction="sharp_favorite" if sharp_latest < public_latest else "sharp_underdog"
            )
        return None
    
    def _detect_steam(self, event_id: str, sport: str, market: str, outcome: str,
                      snaps: List[LineSnapshot]) -> Optional[SteamMove]:
        """Detect authenticated steam move across sharp books."""
        # Group by book
        by_book = defaultdict(list)
        for snap in snaps:
            by_book[snap.book].append(snap)
        
        sharp_moves = []
        for book, snaps_b in by_book.items():
            if book not in SHARP_BOOKS:
                continue
            if len(snaps_b) < 2:
                continue
            
            # Check for move in last 5 minutes
            snaps_b.sort(key=lambda x: x.ts)
            for i in range(1, len(snaps_b)):
                dt = snaps_b[i].ts - snaps_b[i-1].ts
                if dt <= STEAM_WINDOW_MIN * 60:
                    old_line = snaps_b[i-1].point if snaps_b[i-1].point is not None else snaps_b[i-1].price
                    new_line = snaps_b[i].point if snaps_b[i].point is not None else snaps_b[i].price
                    move = abs(new_line - old_line)
                    if move >= MIN_LINE_MOVE:
                        sharp_moves.append((book, old_line, new_line, move, snaps_b[i].ts))
        
        if len(sharp_moves) >= MIN_BOOKS_FOR_STEAM:
            # Verify same direction
            directions = [1 if m[2] > m[1] else -1 for m in sharp_moves]
            if all(d == directions[0] for d in directions):
                avg_old = sum(m[1] for m in sharp_moves) / len(sharp_moves)
                avg_new = sum(m[2] for m in sharp_moves) / len(sharp_moves)
                return SteamMove(
                    event_id=event_id,
                    sport=sport,
                    market=market,
                    outcome=outcome,
                    books=[m[0] for m in sharp_moves],
                    old_line=avg_old,
                    new_line=avg_new,
                    move_size=abs(avg_new - avg_old),
                    ts=time.time(),
                    is_sharp=True
                )
        return None

def _calculate_sharp_consensus_fair_value(event_id: str, market: str, snaps: List[LineSnapshot]) -> Optional[Dict]:
    """Calculate consensus fair value from sharp book devigged probabilities.
    
    For each two-way market, computes devigged probability per sharp book,
    then averages across books weighted by reliability. Returns consensus fair probability per outcome.
    
    Uses engine.odds_math devig helpers for correct two-way devig.
    """
    # Filter to sharp books
    sharp_snaps = [s for s in snaps if s.book in EXCHANGE_BOOKS]
    if not sharp_snaps:
        return None
    
    # Group snaps by outcome
    by_outcome = {}
    for snap in sharp_snaps:
        by_outcome.setdefault(snap.outcome, []).append(snap)
    
    if len(by_outcome) != 2:
        return None  # Only handle two-way markets
    
    outcome_a, outcome_b = list(by_outcome.keys())[0], list(by_outcome.keys())[1]
    snaps_a = by_outcome[outcome_a]
    snaps_b = by_outcome[outcome_b]
    
    # Build price maps by book for each outcome
    prices_a = {s.book: s.price for s in snaps_a}
    prices_b = {s.book: s.price for s in snaps_b}
    
    # Find common books that have both outcomes with valid prices
    common_books = set(prices_a.keys()) & set(prices_b.keys())
    common_books = {b for b in common_books if prices_a[b] is not None and prices_b[b] is not None}
    if len(common_books) < 2:
        return None
    
    # For each common book, devig the two-way market
    book_fair_probs = {outcome_a: {}, outcome_b: {}}
    for book in common_books:
        p_a = prices_a[book]
        p_b = prices_b[book]
        
        # Devig this book's two-way market
        imp_a = om.american_to_implied(p_a)
        imp_b = om.american_to_implied(p_b)
        fair_a, fair_b = om.devig_two_way(imp_a, imp_b)
        
        book_fair_probs[outcome_a][book] = fair_a
        book_fair_probs[outcome_b][book] = fair_b
    
    if not book_fair_probs[outcome_a]:
        return None
    
    # Average fair probabilities across books (weighted by book reliability)
    weights = {"pinnacle": 1.0, "circa": 0.9, "betonline": 0.8, "bookmaker": 0.7, "lowvig": 0.6}
    
    consensus_probs = {}
    for outcome in (outcome_a, outcome_b):
        probs = []
        wts = []
        for book, prob in book_fair_probs[outcome].items():
            probs.append(prob)
            wts.append(weights.get(book, 0.5))
        
        if not probs:
            return None
        
        # Weighted average
        weighted_sum = sum(p * w for p, w in zip(probs, wts))
        total_weight = sum(wts)
        consensus_probs[outcome] = weighted_sum / total_weight
    
    # Verify they sum to ~1, renormalize if needed
    total = sum(consensus_probs.values())
    if total > 0:
        for k in consensus_probs:
            consensus_probs[k] /= total
    
    # Also compute consensus line for spreads/totals
    consensus_line = None
    if market in ("spreads", "spread", "totals", "total"):
        # We have the point data, compute consensus
        pass  # We'll compute it separately
    
    # Also compute consensus line for spreads/totals
    consensus_line = None
    if market in ("spreads", "spread", "totals", "total"):
        consensus_line = _calculate_sharp_consensus_line(event_id, market, snaps)
    
    return {
        "event_id": event_id,
        "market": market,
        "fair_probs": consensus_probs,  # {outcome: fair_probability}
        "consensus_line": consensus_line,
        "sharp_books_used": list(common_books),
        "ts": time.time()
    }


def _calculate_sharp_consensus_line(event_id: str, market: str, snaps: List[LineSnapshot]) -> Optional[Dict]:
    """Calculate consensus line (spread/total) from sharp books.
    
    For spreads/totals: returns consensus point (line) and fair moneyline if available.
    For moneylines: returns consensus American odds per outcome.
    
    Uses engine.odds_math for correct line aggregation.
    """
    # Filter to sharp books
    sharp_snaps = [s for s in snaps if s.book in EXCHANGE_BOOKS]
    if not sharp_snaps:
        return None
    
    # Group snaps by outcome
    by_outcome = {}
    for snap in sharp_snaps:
        by_outcome.setdefault(snap.outcome, []).append(snap)
    
    if len(by_outcome) != 2:
        return None  # Only handle two-way markets
    
    outcome_a, outcome_b = list(by_outcome.keys())[0], list(by_outcome.keys())[1]
    snaps_a = by_outcome[outcome_a]
    snaps_b = by_outcome[outcome_b]
    
    # Build price/point maps by book
    prices_a = {s.book: s.price for s in snaps_a}
    prices_b = {s.book: s.price for s in snaps_b}
    points_a = {s.book: s.point for s in snaps_a if s.point is not None}
    points_b = {s.book: s.point for s in snaps_b if s.point is not None}
    
    # Find common books
    common_books = set(prices_a.keys()) & set(prices_b.keys())
    common_books = {b for b in common_books if prices_a[b] is not None and prices_b[b] is not None}
    if len(common_books) < 2:
        return None
    
    # Check if this is a spread/total market (has points)
    has_points = bool(points_a or points_b)
    
    if has_points:
        # Spread/total market: consensus on point (line)
        # Weight points by book reliability
        weights = {"pinnacle": 1.0, "circa": 0.9, "betonline": 0.8, "bookmaker": 0.7, "lowvig": 0.6}
        
        all_points = []
        all_weights = []
        for book in common_books:
            pt_a = points_a.get(book)
            pt_b = points_b.get(book)
            if pt_a is not None and pt_b is not None:
                # For spreads: points should be opposite (e.g., -3.5 / +3.5)
                # For totals: both should have same point
                if market in ("spreads", "spread"):
                    # Average the absolute values, preserve sign convention
                    avg_point = (abs(pt_a) + abs(pt_b)) / 2.0
                    all_points.append(avg_point)
                else:  # totals
                    all_points.append(pt_a)  # Should be same for both
                all_weights.append(weights.get(book, 0.5))
        
        if not all_points:
            return None
        
        consensus_point = sum(p * w for p, w in zip(all_points, all_weights)) / sum(all_weights)
        
        # Also get consensus moneyline for the line
        moneyline_probs = []
        moneyline_weights = []
        for book in common_books:
            if book in prices_a and book in prices_b:
                p_a = prices_a[book]
                p_b = prices_b[book]
                imp_a = om.american_to_implied(p_a)
                imp_b = om.american_to_implied(p_b)
                fair_a, fair_b = om.devig_two_way(imp_a, imp_b)
                moneyline_probs.append(fair_a)
                moneyline_weights.append(weights.get(book, 0.5))
        
        consensus_ml = None
        if moneyline_probs:
            weighted_sum = sum(p * w for p, w in zip(moneyline_probs, moneyline_weights))
            total_weight = sum(moneyline_weights)
            consensus_fair = weighted_sum / total_weight
            # Convert back to American odds
            if consensus_fair >= 0.5:
                consensus_ml = round(-100 * consensus_fair / (1 - consensus_fair) / 5) * 5
            else:
                consensus_ml = round(100 * (1 - consensus_fair) / consensus_fair / 5) * 5
        
        return {
            "event_id": event_id,
            "market": market,
            "consensus_point": consensus_point,
            "consensus_moneyline": consensus_ml,
            "sharp_books_used": list(common_books),
            "ts": time.time()
        }
    else:
        # Moneyline market: consensus odds per outcome
        weights = {"pinnacle": 1.0, "circa": 0.9, "betonline": 0.8, "bookmaker": 0.7, "lowvig": 0.6}
        
        consensus_odds = {}
        for outcome in (list(by_outcome.keys())[0], list(by_outcome.keys())[1]):
            prices = {}
            for snap in by_outcome[outcome]:
                if snap.price is not None:
                    prices[snap.book] = snap.price
            
            # Find common books with valid prices
            common_for_outcome = {b for b in common_books if b in prices}
            if not common_for_outcome:
                continue
            
            # Weighted average of American odds
            weighted_sum = 0.0
            total_weight = 0.0
            for book in common_for_outcome:
                if book in prices:
                    w = weights.get(book, 0.5)
                    weighted_sum += prices[book] * w
                    total_weight += w
            
            if total_weight > 0:
                consensus_odds[outcome] = round(weighted_sum / total_weight / 5) * 5
        
        return {
            "event_id": event_id,
            "market": market,
            "consensus_odds": consensus_odds,  # {outcome: consensus_american_odds}
            "sharp_books_used": list(common_books),
            "ts": time.time()
        }


def _calculate_sharp_consensus_line(event_id: str, market: str, snaps: List[LineSnapshot]) -> Optional[Dict]:
    """Calculate consensus line (spread/total) from sharp books.
    
    For spreads/totals: returns consensus point (line) and fair moneyline if available.
    For moneylines: returns consensus American odds per outcome.
    
    Uses engine.odds_math for correct line aggregation.
    """
    # Filter to sharp books
    sharp_snaps = [s for s in snaps if s.book in EXCHANGE_BOOKS]
    if not sharp_snaps:
        return None
    
    # Group snaps by outcome
    by_outcome = {}
    for snap in sharp_snaps:
        by_outcome.setdefault(snap.outcome, []).append(snap)
    
    if len(by_outcome) != 2:
        return None  # Only handle two-way markets
    
    outcome_a, outcome_b = list(by_outcome.keys())[0], list(by_outcome.keys())[1]
    snaps_a = by_outcome[outcome_a]
    snaps_b = by_outcome[outcome_b]
    
    # Build price/point maps by book
    prices_a = {s.book: s.price for s in snaps_a}
    prices_b = {s.book: s.price for s in snaps_b}
    points_a = {s.book: s.point for s in snaps_a if s.point is not None}
    points_b = {s.book: s.point for s in snaps_b if s.point is not None}
    
    # Find common books
    common_books = set(prices_a.keys()) & set(prices_b.keys())
    common_books = {b for b in common_books if prices_a[b] is not None and prices_b[b] is not None}
    if len(common_books) < 2:
        return None
    
    # Check if this is a spread/total market (has points)
    has_points = bool(points_a or points_b)
    
    if has_points:
        # Spread/total market: consensus on point (line)
        # Weight points by book reliability
        weights = {"pinnacle": 1.0, "circa": 0.9, "betonline": 0.8, "bookmaker": 0.7, "lowvig": 0.6}
        
        all_points = []
        all_weights = []
        for book in common_books:
            pt_a = points_a.get(book)
            pt_b = points_b.get(book)
            if pt_a is not None and pt_b is not None:
                # For spreads: points should be opposite (e.g., -3.5 / +3.5)
                # For totals: both should have same point
                if market in ("spreads", "spread"):
                    # Average the absolute values, preserve sign convention
                    avg_point = (abs(pt_a) + abs(pt_b)) / 2.0
                    all_points.append(avg_point)
                else:  # totals
                    all_points.append(pt_a)  # Should be same for both
                all_weights.append(weights.get(book, 0.5))
        
        if not all_points:
            return None
        
        consensus_point = sum(p * w for p, w in zip(all_points, all_weights)) / sum(all_weights)
        
        # Also get consensus moneyline for the line
        moneyline_probs = []
        moneyline_weights = []
        for book in common_books:
            if book in prices_a and book in prices_b:
                p_a = prices_a[book]
                p_b = prices_b[book]
                imp_a = om.american_to_implied(p_a)
                imp_b = om.american_to_implied(p_b)
                fair_a, fair_b = om.devig_two_way(imp_a, imp_b)
                moneyline_probs.append(fair_a)
                moneyline_weights.append(weights.get(book, 0.5))
        
        consensus_ml = None
        if moneyline_probs:
            weighted_sum = sum(p * w for p, w in zip(moneyline_probs, moneyline_weights))
            total_weight = sum(moneyline_weights)
            consensus_fair = weighted_sum / total_weight
            # Convert back to American odds
            if consensus_fair >= 0.5:
                consensus_ml = round(-100 * consensus_fair / (1 - consensus_fair) / 5) * 5
            else:
                consensus_ml = round(100 * (1 - consensus_fair) / consensus_fair / 5) * 5
        
        return {
            "event_id": event_id,
            "market": market,
            "consensus_point": consensus_point,
            "consensus_moneyline": consensus_ml,
            "sharp_books_used": list(common_books),
            "ts": time.time()
        }
    else:
        # Moneyline market: consensus odds per outcome
        weights = {"pinnacle": 1.0, "circa": 0.9, "betonline": 0.8, "bookmaker": 0.7, "lowvig": 0.6}
        
        consensus_odds = {}
        for outcome in (list(by_outcome.keys())[0], list(by_outcome.keys())[1]):
            prices = {}
            for snap in by_outcome[outcome]:
                if snap.price is not None:
                    prices[snap.book] = snap.price
            
            # Find common books with valid prices
            common_for_outcome = {b for b in common_books if b in prices}
            if not common_for_outcome:
                continue
            
            # Weighted average of American odds
            weighted_sum = 0.0
            total_weight = 0.0
            for book in common_for_outcome:
                if book in prices:
                    w = weights.get(book, 0.5)
                    weighted_sum += prices[book] * w
                    total_weight += w
            
            if total_weight > 0:
                consensus_odds[outcome] = round(weighted_sum / total_weight / 5) * 5
        
        return {
            "event_id": event_id,
            "market": market,
            "consensus_odds": consensus_odds,  # {outcome: consensus_american_odds}
            "sharp_books_used": list(common_books),
            "ts": time.time()
        }

    async def _emit_divergence(self, div: SharpDivergence) -> None:
        """Emit sharp divergence event."""
        if self.event_bus:
            await self.event_bus.publish("sharp.divergence_detected", {
                "event_id": div.event_id,
                "sport": div.sport,
                "market": div.market,
                "outcome": div.outcome,
                "sharp_books": div.sharp_books,
                "public_books": div.public_books,
                "divergence_pp": div.divergence_pp,
                "direction": div.direction,
                "ts": div.ts
            })
    
    async def _emit_steam(self, steam: SteamMove) -> None:
        """Emit steam move event."""
        if self.event_bus:
            await self.event_bus.publish("sharp.steam_move", {
                "event_id": steam.event_id,
                "sport": steam.sport,
                "market": steam.market,
                "outcome": steam.outcome,
                "books": steam.books,
                "old_line": steam.old_line,
                "new_line": steam.new_line,
                "move_size": steam.move_size,
                "ts": steam.ts
            })
    
    def get_recent_divergences(self, hours: float = 24) -> List[SharpDivergence]:
        """Get recent sharp divergences."""
        cutoff = time.time() - hours * 3600
        return [d for d in self._divergences if d.ts >= cutoff]
    
    def get_recent_steam(self, hours: float = 24) -> List[SteamMove]:
        """Get recent steam moves."""
        cutoff = time.time() - hours * 3600
        return [s for s in self._steam_moves if s.ts >= cutoff]


async def create_sharp_book_tracker(config: AgentConfig = None, event_bus: EventBus = None) -> SharpBookTrackerAgent:
    """Factory function to create SharpBookTrackerAgent."""
    if config is None:
        config = AgentConfig(
            name="sharp_book_tracker",
            enabled=True,
            interval_seconds=60,  # Check every minute
            config={}
        )
    agent = SharpBookTrackerAgent(config, event_bus)
    return agent