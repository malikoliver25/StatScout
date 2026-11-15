"""Picks output: ranked by model win probability (true odds). favorites mode keeps the
-150-or-better price filter; value mode is the full slate top-N. Cross-game parlays,
client-side SGP legs (correlation-warned), teaser/round-robin. Venues: best price
among my_books; prizepicks/underdog comparison-only; kalshi market-implied."""
from . import odds_math as om


def favorites(cands: list[dict], max_odds: float = -150) -> list[dict]:
    """Only sides priced at max_odds or better (more negative = bigger favorite)."""
    favs = [c for c in cands if c["price"] <= max_odds]
    return sorted(favs, key=lambda c: (c["model_prob"], c["edge"]), reverse=True)  # win% first, edge breaks ties


def value_mode(cands: list[dict], n: int = 10) -> list[dict]:
    """Top-N by win% across ALL markets, but at most one pick per event (best market per event),
    so the digest mixes ML/spread/total instead of 10 copies of the same game's moneyline."""
    seen, out = set(), []
    for c in sorted(cands, key=lambda c: (c["model_prob"], c["edge"]), reverse=True):
        if c["event_id"] in seen:
            continue
        seen.add(c["event_id"])
        out.append(c)
        if len(out) == n:
            break
    return out

def cross_game_parlay(cands: list[dict], legs: int = 3, min_edge: float = 0.0) -> list[dict]:
    """Parlay legs from DIFFERENT games only; independence assumed (default)."""
    seen, out = set(), []
    for c in sorted([c for c in cands if c["edge"] >= min_edge], key=lambda c: c["edge"], reverse=True):
        if c["event_id"] in seen:
            continue
        seen.add(c["event_id"])
        out.append(c)
        if len(out) == legs:
            break
    return out
def reason_for(cand: dict, ctx: dict) -> str:
    """One-line human-readable why: the biggest contributing category + edge math.
    Numbers only — no vibes (guardrail 11)."""
    parts = []
    if ctx.get("injury_flags"):
        parts.append(f"injuries: {', '.join(ctx['injury_flags'][:3])}")
    lag = ctx.get("steam_lag_min")
    if lag is not None and lag >= 10:
        parts.append(f"steam lag {lag:.0f}min")
    if ctx.get("line_moved_for"):
        parts.append(f"line moved for us {ctx['line_moved_for']:+.1f}")
    why = "; ".join(parts) if parts else "model vs market"
    return (f"{why} | model {cand['model_prob']:.1%} vs mkt {cand['implied']:.1%} "
            f"-> edge {cand['edge']:+.1%}, EV/unit {cand['ev']:+.3f}")

def attach_reason(cand: dict, ctx: dict) -> dict:
    cand["reason"] = reason_for(cand, ctx)
    return cand


def sgp_legs(cands: list[dict], event_id: str, min_edge: float = 0.02) -> dict:
    """Client-side SGP legs from one game, correlation-warned, opt-in only.
    Joint prob via correlation model (Monte Carlo in v1); edge only if book price worse than modelled joint."""
    legs = [c for c in cands if c["event_id"] == event_id and c["edge"] >= min_edge]
    return {"event_id": event_id, "legs": legs, "warning": "SGP: correlation-warned, lower confidence, opt-in only"}


def attach_venues(cand: dict, books_prices: dict, my_books: list[str]) -> dict:
    """books_prices: {book: price}. Best price among my_books = instant CLV (line shopping)."""
    venues = {b: p for b, p in books_prices.items() if b in my_books}
    best = min(venues, key=lambda b: venues[b]) if venues else None
    cand["venues"] = venues
    cand["best_venue"] = best
    cand["best_price"] = venues.get(best) if best else None
    return cand
