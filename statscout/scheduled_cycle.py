"""
Scheduled pick generation cycle for StatScout.
Complete pipeline: Budget -> Features -> SignalAttribution -> Picks -> Notification
"""
import asyncio
import datetime
import json
import os
import time
import uuid

from . import db as dbmod
from .engine import odds_math as om


def _normalize_market_quotes(game):
    markets = {}

    for bookmaker in game.get("bookmakers", []) or []:
        if not isinstance(bookmaker, dict):
            continue
        bookmaker_key = bookmaker.get("key", "")
        for market in bookmaker.get("markets", []) or []:
            if not isinstance(market, dict):
                continue
            market_key = market.get("key")
            if not market_key:
                continue
            for outcome in market.get("outcomes", []) or []:
                if not isinstance(outcome, dict):
                    continue
                name = outcome.get("name")
                price = outcome.get("price")
                if not name or price is None:
                    continue
                try:
                    price = float(price)
                except (TypeError, ValueError):
                    continue
                markets.setdefault(market_key, []).append({
                    "name": name,
                    "price": price,
                    "point": outcome.get("point"),
                    "bookmaker": bookmaker_key,
                })

    if markets:
        return markets

    raw_markets = game.get("markets", {})
    if isinstance(raw_markets, dict):
        for market_key, entries in raw_markets.items():
            if not isinstance(entries, (list, tuple)):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name") or entry.get("outcome") or entry.get("side")
                price = entry.get("price")
                if price is None:
                    price = entry.get("best_price")
                if not name or price is None:
                    continue
                try:
                    price = float(price)
                except (TypeError, ValueError):
                    continue
                markets.setdefault(market_key, []).append({
                    "name": name,
                    "price": price,
                    "point": entry.get("point"),
                    "bookmaker": entry.get("bookmaker", ""),
                })

    return markets


def _best_quotes(quotes):
    best = {}
    for quote in quotes:
        name = quote.get("name")
        price = quote.get("price")
        if not name or price is None:
            continue
        current = best.get(name)
        if current is None or price > current["price"]:
            best[name] = quote
    return best


def _persist_picks(db, picks):
    saved = 0
    for pick in picks:
        record = dict(pick)
        record["ts"] = pick.get("ts") or time.time()
        record["entry_price"] = pick.get("entry_price") or pick.get("best_price")
        record["entry_point"] = pick.get("entry_point", pick.get("point"))
        record["outcome"] = pick.get("outcome") or pick.get("side") or ""
        record["book"] = pick.get("book") or pick.get("bookmaker") or ""
        record["stake"] = pick.get("stake") or 0
        record["units"] = pick.get("units") or 0
        record["category_scores"] = json.dumps(pick.get("category_scores") or {})
        try:
            dbmod.log_pick(db, record)
            saved += 1
        except Exception as e:
            print(f"[Orchestrator] Pick persist skipped: {e}")
    print(f"[Orchestrator] Persisted {saved}/{len(picks)} picks")


async def run_scheduled_cycle(orchestrator) -> None:
    """
    Run the full pick generation cycle (called 3x/day).
    Complete pipeline: Budget -> Features -> SignalAttribution -> Picks -> Notification
    """
    run_id = f"scheduled_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    
    print(f"[Orchestrator] Starting scheduled pick generation cycle: {run_id}")
    
    # Step 1: Compute budget for this run
    budget_request_id = str(uuid.uuid4())
    budget_future = asyncio.Future()
    
    async def on_budget_computed(event):
        if event.data.get("request_id") == budget_request_id:
            budget_future.set_result(event.data)
    
    orchestrator.event_bus.subscribe("budget.computed", on_budget_computed)
    
    await orchestrator.event_bus.publish("budget.compute", {
        "request_id": budget_request_id,
        "budget_per_run": orchestrator.config.agent_configs.get("budget_pacing", {}).get("budget", 260),
        "pace_override": False,
        "dry_run": os.environ.get("STATSCOUT_DRY_RUN") == "1"
    })
    
    try:
        budget_data = await asyncio.wait_for(budget_future, timeout=10.0)
        run_cap = budget_data.get("state", {}).get("run_cap", 100)
        slate_budget = budget_data.get("state", {}).get("slate_budget", 100)
        active_leagues = budget_data.get("state", {}).get("active_leagues_today", [])
    except asyncio.TimeoutError:
        print(f"[Orchestrator] Budget computation timeout")
        run_cap, slate_budget, active_leagues = 100, 100, []
    
    print(f"[Orchestrator] Budget: run_cap={run_cap}, slate_budget={slate_budget}, active_leagues={active_leagues}")
    
    # Step 2: Fetch pre-game features (odds, stats, context)
    features_request_id = str(uuid.uuid4())
    features_future = asyncio.Future()
    
    async def on_features(event):
        if event.data.get("request_id") == features_request_id:
            features_future.set_result(event.data)
    
    orchestrator.event_bus.subscribe("features.pre_game_response", on_features)
    
    await orchestrator.event_bus.publish("features.pre_game_request", {
        "request_id": features_request_id,
        "sports": active_leagues if active_leagues else [
            "americanfootball_nfl", "basketball_nba", "baseball_mlb", 
            "icehockey_nhl", "americanfootball_ncaaf", "basketball_ncaab"
        ],
        "budget": slate_budget
    })
    
    try:
        features_data = await asyncio.wait_for(features_future, timeout=30.0)
        features_results = features_data.get("results", {})
    except asyncio.TimeoutError:
        print(f"[Orchestrator] Features fetch timeout")
        features_results = {}
    
    print(f"[Orchestrator] Features fetched: {list(features_results.keys())}")
    
    # Step 3: Build raw candidates from odds data
    raw_candidates = []
    try:
        odds_data = features_results.get("odds", {})
        if isinstance(odds_data, dict):
            odds_events = sum(len(v) for v in odds_data.values() if isinstance(v, (list, tuple)))
            print(f"[Orchestrator] Odds data: {len(odds_data)} sports, {odds_events} events")
        else:
            print(f"[Orchestrator] Odds data type: {type(odds_data).__name__}")
        odds_errors = features_results.get("odds_errors") or {}
        if odds_errors:
            print(f"[Orchestrator] Odds errors: {list(odds_errors.items())[:3]}")
        for sport, games in odds_data.items():
            if not isinstance(games, (list, tuple)):
                if isinstance(games, dict):
                    games = games.get("events", [])
                else:
                    games = []
            for game in games:
                if not isinstance(game, dict) or not game.get("id"):
                    continue
                raw_candidates.append({
                    "event_id": game.get("id"),
                    "sport": sport,
                    "home_team": game.get("home_team", ""),
                    "away_team": game.get("away_team", ""),
                    "commence_time": game.get("commence_time", ""),
                    "markets": _normalize_market_quotes(game),
                    "game_context": {
                        "odds": game,
                        "features": features_results.get("league_specific", {}).get(sport, {}),
                        "player_stats": features_results.get("player_stats", {}).get(sport, {}),
                        "context": features_results.get("context", {}).get(sport, {}),
                    }
                })
    except Exception as e:
        print(f"[Orchestrator] Error building raw candidates: {e}")
    
    print(f"[Orchestrator] Built {len(raw_candidates)} raw candidates")
    
    # Step 4: Score each candidate via SignalAttributionAgent (score.game.request/response)
    scored_candidates = []
    
    for raw in raw_candidates:
        markets = raw.get("markets", {})
        for market_key, quotes in markets.items():
            if not quotes:
                continue
            try:
                for outcome, quote in _best_quotes(quotes).items():
                    price = quote["price"]
                    point = quote.get("point")
                    score_request_id = str(uuid.uuid4())
                    score_future = asyncio.Future()

                    async def on_score_response(event, request_id=score_request_id, future=score_future):
                        if event.data.get("request_id") == request_id and not future.done():
                            future.set_result(event.data)

                    unsubscribe = orchestrator.event_bus.subscribe("score.game.response", on_score_response)

                    game_ctx = {
                        "sport": raw["sport"],
                        "home_team": raw.get("home_team", ""),
                        "away_team": raw.get("away_team", ""),
                        "commence_time": raw.get("commence_time", ""),
                        "market": market_key,
                        "side": outcome,
                        "outcome": outcome,
                        "price": price,
                        "point": point,
                        "best_price": price,
                        "bookmaker": quote.get("bookmaker", ""),
                        "game_context": raw["game_context"],
                    }

                    try:
                        await orchestrator.event_bus.publish("score.game.request", {
                            "request_id": score_request_id,
                            "game": game_ctx,
                            "ctx": raw["game_context"],
                        })

                        try:
                            score_response = await asyncio.wait_for(score_future, timeout=10.0)
                            model_prob = score_response.get("model_prob", 0.5)
                            category_scores = score_response.get("category_scores", {})
                            implied_prob = om.american_to_implied(price)
                            edge = model_prob - implied_prob

                            if edge > 0.01 and 0.45 <= model_prob <= 0.95:
                                scored_candidates.append({
                                    "event_id": raw["event_id"],
                                    "sport": raw["sport"],
                                    "home_team": raw.get("home_team", ""),
                                    "away_team": raw.get("away_team", ""),
                                    "commence_time": raw.get("commence_time", ""),
                                    "market": market_key,
                                    "side": outcome,
                                    "outcome": outcome,
                                    "model_prob": model_prob,
                                    "implied_prob": implied_prob,
                                    "edge": edge,
                                    "price": price,
                                    "point": point,
                                    "best_price": price,
                                    "bookmaker": quote.get("bookmaker", ""),
                                    "category_scores": category_scores,
                                    "game_context": raw["game_context"],
                                })
                            else:
                                print(f"[Orchestrator] Filtered: {raw['sport']} {market_key} {outcome} edge={edge:.3f} prob={model_prob:.2f}")
                        except asyncio.TimeoutError:
                            print(f"[Orchestrator] Score timeout for {raw['sport']} {market_key} {outcome}")
                    finally:
                        unsubscribe()
            except Exception as e:
                print(f"[Orchestrator] Error scoring market {market_key}: {e}")
    
    print(f"[Orchestrator] Scored {len(scored_candidates)} candidates")
    
    # Step 5: Generate picks via PicksAgent
    candidates = scored_candidates
    if candidates:
        picks_request_id = str(uuid.uuid4())
        picks_future = asyncio.Future()
        
        async def on_picks(event):
            if event.data.get("request_id") == picks_request_id:
                picks_future.set_result(event.data)
        
        orchestrator.event_bus.subscribe("picks.generated", on_picks)
        
        await orchestrator.event_bus.publish("picks.generate_request", {
            "request_id": picks_request_id,
            "candidates": candidates,
            "run_id": run_id
        })
        
        try:
            picks_data = await asyncio.wait_for(picks_future, timeout=30.0)
            picks = picks_data.get("picks", [])
            print(f"[Orchestrator] Generated {len(picks)} picks for run {run_id}")
        except asyncio.TimeoutError:
            print(f"[Orchestrator] Picks generation timeout")
            picks = []
        except Exception as e:
            print(f"[Orchestrator] Picks generation error: {e}")
            picks = []
    else:
        picks = []
    
    if picks:
        db = getattr(orchestrator, "_db", None)
        owns_db = db is None
        if owns_db:
            db = dbmod.connect()
        try:
            _persist_picks(db, picks)
        finally:
            if owns_db:
                db.close()

    # Step 6: NotificationAgent will automatically send picks via picks.generated subscription
    # Flush pending picks for daily summary
    await orchestrator._flush_pending_picks()
    
    print(f"[Orchestrator] Scheduled pick generation cycle complete: {run_id}")