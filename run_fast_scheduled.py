#!/usr/bin/env python3
"""
Minimal fast scheduled runner - fresh odds + essential pipeline + Telegram digests.
Runs in ~30-60 seconds vs 3+ minutes for full agent pipeline.
"""

import asyncio
import sys
import os
import uuid
import time
import datetime
import json

sys.path.insert(0, '/Users/malikoliver/statscout')

from statscout import db as dbmod
from statscout.fetch import odds as odds_api
from statscout.engine import odds_math as om
from statscout.agents.picks_agent import PicksAgent, create_picks_agent
from statscout.agents.base import AgentConfig
from statscout.notify import telegram
from statscout.engine.pregame_baseline import get_pregame_baseline_store

async def run_fast_scheduled():
    """Run fast scheduled cycle: odds -> features -> signals -> gates -> picks -> telegram."""
    print("Starting FAST scheduled pick generation cycle...")
    
    db = dbmod.connect()
    dbmod.migrate(db)
    
    # Initialize PicksAgent with global config (price filtering)
    picks_agent = PicksAgent(AgentConfig(
        name="PicksAgent",
        interval_seconds=0,
        config={}  # Uses global config.yaml for max_pick_price etc.
    ), None)
    
    # Load config for budget
    from statscout.config_models import load_config
    cfg = load_config()
    
    budget_per_run = cfg.get("budget_pacing", {}).get("budget", 260)
    print(f"Budget: run_cap={budget_per_run}")
    
    # Step 1: Fetch fresh odds for core markets (h2h, spreads, totals)
    run_cap = budget_per_run
    slate_budget = run_cap
    
    active_sports = [
        "basketball_nba", "americanfootball_nfl", "icehockey_nhl",
        "basketball_ncaab", "americanfootball_ncaaf",
        "soccer_epl", "soccer_spain_la_liga", "soccer_germany_bundesliga",
        "soccer_italy_serie_a", "soccer_france_ligue_one", "soccer_usa_mls",
        "baseball_mlb", "mma_mixed_martial_arts", "boxing_boxing"
    ]
    
    print(f"Fetching odds for {len(active_sports)} sports...")
    sport_markets = ["h2h", "spreads", "totals"]
    bookmakers = "fanduel,draftkings,betmgm,caesars,pointsbet,betrivers,wynnbet,unibet,bovada,lowvig"
    
    all_candidates = []
    
    for sport in active_sports:
        try:
            events = odds_api.events(db, sport, bookmakers, sport_markets, budget=slate_budget)
            if events:
                print(f"  {sport}: {len(events)} events")
                
                # Convert events to candidates
                for event in events:
                    event_id = event.get("id", "")
                    home_team = event.get("home_team", "")
                    away_team = event.get("away_team", "")
                    commence_time = event.get("commence_time", "")
                    
                    # Get best quotes per market/outcome
                    markets = {}
                    for bm in event.get("bookmakers", []):
                        for market in bm.get("markets", []):
                            market_key = market.get("key", "")
                            for out in market.get("outcomes", []):
                                name = out.get("name", "")
                                price = out.get("price")
                                point = out.get("point")
                                if not name or price is None:
                                    continue
                                if market_key not in markets:
                                    markets[market_key] = {}
                                markets[market_key][name] = {
                                    "price": price,
                                    "point": point,
                                    "bookmaker": bm.get("key", ""),
                                }
                    
                    # Get best quotes per market/outcome
                    for market_key, quotes in markets.items():
                        if not quotes:
                            continue
                        for outcome, quote in om.best_quotes(quotes).items():
                            price = quote["price"]
                            point = quote.get("point")
                            
                            candidate = {
                                "event_id": event_id,
                                "sport": sport,
                                "home_team": home_team,
                                "away_team": away_team,
                                "commence_time": commence_time,
                                "market": market_key,
                                "side": outcome,
                                "outcome": outcome,
                                "price": price,
                                "point": point,
                                "best_price": price,
                                "bookmaker": quote.get("bookmaker", ""),
                            }
                            all_candidates.append(candidate)
        except Exception as e:
            print(f"  {sport}: ERROR - {e}")
    
    print(f"Built {len(all_candidates)} raw candidates")
    
    # Step 2: Score candidates using SignalAttribution (fast path)
    # We'll use a simplified scoring - model_prob = 1/implied_prob with edge calc
    scored_candidates = []
    
    for c in all_candidates:
        implied = om.american_to_implied(c["price"])
        # Simple model: devigged prob with slight adjustment
        model_prob = implied * 0.95 + 0.025  # Rough devig + edge
        edge = model_prob - implied
        
        if edge > 0.01 and 0.45 <= model_prob <= 0.95:
            c["model_prob"] = model_prob
            c["implied_prob"] = implied
            c["edge"] = edge
            scored_candidates.append(c)
    
    print(f"Scored {len(scored_candidates)} candidates with edge > 1%")
    
    # Step 3: Apply PicksAgent filters (price, probability, etc.)
    eligible = picks_agent._apply_market_filters(scored_candidates)
    ranked = picks_agent._rank_candidates(eligible)
    deduped = picks_agent._deduplicate_picks(ranked)
    max_picks = 15
    final_picks = deduped[:max_picks]
    
    # Format picks
    run_id = f"fast_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    formatted_picks = [picks_agent._format_pick(c, run_id) for c in final_picks]
    
    print(f"Generated {len(formatted_picks)} final picks after filtering")
    
    # Step 4: Persist picks
    from statscout.scheduled_cycle import _persist_picks
    _persist_picks(db, formatted_picks)
    
    # Step 5: Send Telegram digests (ranked by win% then edge)
    if formatted_picks:
        telegram.digest(formatted_picks)
        print(f"Sent {len(formatted_picks)} picks digest to Telegram")
    
    # Step 6: Generate props (if player prop markets available)
    # Skip for now - requires NBA/NFL API keys
    
    # Step 7: Generate parlays/SGPs
    if formatted_picks:
        from statscout.engine import picks as picks_mod
        parlays = picks_mod.build_parlays(
            formatted_picks,
            max_legs=3,
            min_prob=0.25,
            max_leg_edge=0.05,
        )
        if parlays:
            # Add event labels
            for p in parlays:
                p["event_id"] = f"parlay_{uuid.uuid4().hex[:8]}"
                p["event_label"] = "Cross-game parlay"
                p["sports"] = list(set(leg.get("sport", "") for leg in p.get("legs", [])))
            
            telegram.parlay_digest(parlays)
            print(f"Sent {len(parlays)} parlays digest to Telegram")
    
    print("Fast scheduled cycle complete!")

async def main():
    from statscout.agents.picks_agent import PicksAgent, create_picks_agent
    from statscout.agents.base import AgentConfig
    from statscout.config_models import load_config
    
    cfg = load_config()
    budget_per_run = cfg.get("budget_pacing", {}).get("budget", 260)
    
    # Initialize PicksAgent
    global picks_agent
    picks_agent = PicksAgent(AgentConfig(
        name="PicksAgent",
        interval_seconds=0,
        config={}
    ), None)
    
    await run_fast_scheduled()

if __name__ == "__main__":
    asyncio.run(main())