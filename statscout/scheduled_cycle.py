"""
Scheduled pick generation cycle for StatScout.
Complete pipeline: Budget -> Features -> SignalAttribution -> Picks -> Notification
"""
import asyncio
import datetime
import os
import uuid
from typing import List, Dict, Any

from ..engine import odds_math as om


async def run_scheduled_cycle(orchestrator) -> None:
    """
    Run the full pick generation cycle (called 3x/day).
    Complete pipeline: Budget -> Features -> SignalAttribution -> Picks -> Notification
    """
    import uuid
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
    
    # Step 3: Build raw candidates from odds data
    raw_candidates = []
    try:
        odds_data = features_results.get("odds", {})
        for sport, games in odds_data.items():
            for game in games:
                raw_candidates.append({
                    "event_id": game.get("id"),
                    "sport": sport,
                    "home_team": game.get("home_team", ""),
                    "away_team": game.get("away_team", ""),
                    "commence_time": game.get("commence_time", ""),
                    "markets": game.get("markets", {}),
                    "game_context": {
                        "odds": game,
                        "features": features_results.get("league_specific", {}).get(sport, {}),
                        "player_stats": features_results.get("player_stats", {}).get(sport, {}),
                        "context": features_results.get("context", {}).get(sport, {}),
                    }
                })
    except Exception as e:
        print(f"[Orchestrator] Error building raw candidates: {e}")
    
    # Step 4: Score each candidate via SignalAttributionAgent (score.game.request/response)
    scored_candidates = []
    for raw in raw_candidates:
        try:
            # For each market in the game, create a scored candidate
            markets = raw.get("markets", {})
            for market_key, books in markets.items():
                if not books:
                    continue
                # Best price across books
                best_book = max(books, key=lambda b: b["price"])
                price = best_book["price"]
                point = best_book.get("point", 0)
                # Market side: we'll score both sides
                for outcome, book_data in books.items():
                    try:
                        # Score each side
                        score_request_id = str(uuid.uuid4())
                        score_future = asyncio.Future()
                        
                        async def on_score_response(event):
                            if event.data.get("request_id") == score_request_id:
                                score_future.set_result(event.data)
                        
                        orchestrator.event_bus.subscribe("score.game.response", on_score_response)
                        
                        # Build game context for scoring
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
                            "game_context": raw["game_context"],
                        }
                        
                        await orchestrator.event_bus.publish("score.game.request", {
                            "request_id": score_request_id,
                            "game": game_ctx,
                            "ctx": raw["game_context"],
                        })
                        
                        try:
                            score_response = await asyncio.wait_for(score_future, timeout=10.0)
                            model_prob = score_response.get("model_prob", 0.5)
                            category_scores = score_response.get("category_scores", {})
                            
                            # Calculate edge: model_prob - implied_prob
                            from ..engine import odds_math as om
                            implied_prob = om.implied_prob(price)
                            edge = model_prob - implied_prob
                            
                            # Only keep if positive edge and reasonable probability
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
                                    "implied_prob": om.implied_prob(price),
                                    "edge": edge,
                                    "price": price,
                                    "point": point,
                                    "best_price": price,
                                    "category_scores": category_scores,
                                    "game_context": raw["game_context"],
                                })
                            else:
                                print(f"[Orchestrator] Filtered: {raw['sport']} {market_key} {outcome} edge={edge:.3f} prob={model_prob:.2f}")
                        except asyncio.TimeoutError:
                            print(f"[Orchestrator] Score timeout for {raw['sport']} {market_key} {outcome}")
                        except Exception as e:
                            print(f"[Orchestrator] Error scoring outcome {outcome}: {e}")
                        except Exception as e:
                            print(f"[Orchestrator] Error scoring market {market_key}: {e}")
                    except Exception as e:
                        print(f"[Orchestrator] Error processing raw candidate: {e}")
                except Exception as e:
                    print(f"[Orchestrator] Error in scoring loop: {e}")
        
        # Step 4: Generate picks via PicksAgent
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
        else:
            picks = []
        
        # Step 5: NotificationAgent will automatically send picks via picks.generated subscription
        # Flush pending picks for daily summary
        await orchestrator._flush_pending_picks()
        
        print(f"[Orchestrator] Scheduled pick generation cycle complete: {run_id}")