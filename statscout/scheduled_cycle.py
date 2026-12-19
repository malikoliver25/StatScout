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



def _remap_public_betting_keys(public_betting: dict, home_team: str, away_team: str) -> dict:
    """
    Remap public betting keys from "home vs away:market" format to bare market keys.
    
    action_public_betting returns keys like "Team A vs Team B:spread" 
    but the rest of the pipeline expects bare market keys like "spread", "total", "moneyline"
    
    Both team names and Action Network's team names are normalized using _normalize_team
    for consistent matching.
    """
    if not public_betting:
        return {}
    
    from statscout.engine.calibrate import _normalize_team
    
    # Normalize team names for consistent matching
    # Action Network uses full team names, we normalize both sides
    home_norm = _normalize_team(home_team)
    away_norm = _normalize_team(away_team)
    label = f"{home_norm} vs {away_norm}"
    
    # Also need to normalize the keys in the public_betting dict
    # Action Network uses full team names in their keys
    remapped = {}
    for key, value in public_betting.items():
        # Try to match the key against our normalized label
        # Action Network format: "Team A vs Team B:market"
        if ":" in key:
            parts = key.split(":", 1)
            if len(parts) == 2:
                an_label, market = parts
                # Split AN label on " vs " and normalize each half separately
                if " vs " in an_label:
                    an_parts = an_label.split(" vs ")
                    if len(an_parts) == 2:
                        an_home = _normalize_team(an_parts[0])
                        an_away = _normalize_team(an_parts[1])
                        an_label_norm = f"{an_home} vs {an_away}"
                        if an_label_norm == label:
                            remapped[market] = value
    
    return remapped

# Market name mapping for score.py consumption
# Odds API: h2h, spreads, totals
# Action Network: moneyline, spread, total
# We'll handle this mapping at the lookup site in scheduled_cycle.py:405-407
MARKET_NAME_MAP = {
    "h2h": "moneyline",
    "spreads": "spread", 
    "totals": "total",
    "moneyline": "moneyline",
    "spread": "spread",
    "total": "total",
}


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
            db.execute("""
                INSERT OR REPLACE INTO picks (
                    ts, event_id, event_label, side_role, market, outcome, book,
                    entry_price, entry_point, model_prob, implied_prob, edge,
                    ev_per_unit, venues, confidence, kelly_frac, stake, units,
                    pinnacle_close_price, pinnacle_close_ts, model_version,
                    category_scores, sport, clv_delta, result, result_graded_ts,
                    clv_excluded, paper, commence_time, live, win_prob,
                    fallback_no_edge, espn_event_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.get("ts"),
                record.get("event_id", ""),
                record.get("event_label", ""),
                record.get("side_role", ""),
                record.get("market", ""),
                record.get("outcome", ""),
                record.get("book", ""),
                record.get("entry_price", 0),
                record.get("entry_point", 0),
                record.get("model_prob", 0),
                record.get("implied_prob", 0),
                record.get("edge", 0),
                record.get("ev_per_unit", 0),
                record.get("venues", ""),
                record.get("confidence", ""),
                record.get("kelly_frac", 0),
                record.get("stake", 0),
                record.get("units", 0),
                record.get("pinnacle_close_price"),
                record.get("pinnacle_close_ts"),
                record.get("model_version", ""),
                record.get("category_scores", "{}"),
                record.get("sport", ""),
                record.get("clv_delta"),
                record.get("result"),
                record.get("result_graded_ts"),
                record.get("clv_excluded", 0),
                record.get("paper", 0),
                record.get("commence_time", 0),
                record.get("live", 0),
                record.get("win_prob", 0),
                record.get("fallback_no_edge", 0),
                record.get("espn_event_id", ""),
            ))
            dbmod.commit(db)
            saved += 1
        except Exception as e:
            print(f"[Orchestrator] Pick persist skipped: {e}")
    print(f"[Orchestrator] Persisted {saved}/{len(picks)} picks")


def _persist_props(db, props):
    """Persist prop picks to prop_picks table."""
    saved = 0
    for prop in props:
        record = dict(prop)
        record["ts"] = prop.get("ts") or time.time()
        record["entry_price"] = prop.get("entry_price") or prop.get("best_price") or prop.get("price")
        record["entry_point"] = prop.get("entry_point", prop.get("point"))
        record["side"] = prop.get("side") or prop.get("outcome") or ""
        record["market"] = prop.get("market") or ""
        record["model_prob"] = prop.get("model_prob", 0)
        record["implied_prob"] = prop.get("implied_prob", 0)
        record["edge"] = prop.get("edge", 0)
        record["ev_per_unit"] = prop.get("ev_per_unit", 0)
        record["category_scores"] = json.dumps(prop.get("category_scores") or {})
        record["stake"] = prop.get("stake") or 0
        record["units"] = prop.get("units") or 0
        record["confidence"] = prop.get("confidence", "")
        record["paper"] = 0
        # Player and ESPN event ID for grading/CLV joins
        record["player"] = prop.get("player", prop.get("player_id", prop.get("player_name", "")))
        # Leave espn_event_id empty so calibrate.py does the ESPN match (odds-API event_id != ESPN event_id)
        record["espn_event_id"] = prop.get("espn_event_id", prop.get("_espn_event_id", ""))
        try:
            db.execute("""
                INSERT INTO prop_picks (
                    ts, event_id, sport, side, market, price, point,
                    confidence, model_prob, implied_prob, edge, ev_per_unit,
                    category_scores, stake, units, paper,
                    player, espn_event_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record["ts"],
                record.get("event_id", ""),
                record.get("sport", ""),
                record["side"],
                record["market"],
                record.get("entry_price", 0),
                record.get("entry_point", 0),
                record["confidence"],
                record["model_prob"],
                record["implied_prob"],
                record["edge"],
                record["ev_per_unit"],
                record["category_scores"],
                record["stake"],
                record["units"],
                record["paper"],
                record["player"],
                record["espn_event_id"],
            ))
            dbmod.commit(db)
            saved += 1
        except Exception as e:
            print(f"[Orchestrator] Prop persist skipped: {e}")


def _persist_parlays(db, parlays):
    """Persist parlay picks to parlay_picks table."""
    saved = 0
    for parlay in parlays:
        record = dict(parlay)
        record["ts"] = parlay.get("ts") or time.time()
        record["entry_price"] = parlay.get("entry_price") or parlay.get("price")
        record["payout"] = parlay.get("payout", 0)
        record["legs"] = json.dumps(parlay.get("legs") or [])
        record["sport"] = parlay.get("sport", "")
        record["stake"] = parlay.get("stake") or 0
        record["units"] = parlay.get("units") or 0
        record["category_scores"] = json.dumps(parlay.get("category_scores") or {})
        record["is_sgp"] = 1 if parlay.get("is_sgp") else 0
        try:
            db.execute("""
                INSERT INTO parlay_picks (
                    ts, sport, entry_price, payout, legs, stake, units,
                    category_scores, is_sgp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record["ts"],
                record["sport"],
                record.get("entry_price", 0),
                record.get("payout", 0),
                record["legs"],
                record.get("stake", 0),
                record.get("units", 0),
                record["category_scores"],
                record["is_sgp"],
            ))
            dbmod.commit(db)
            saved += 1
        except Exception as e:
            print(f"[Orchestrator] Parlay persist skipped: {e}")
    print(f"[Orchestrator] Persisted {saved}/{len(parlays)} parlays")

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
    
    # Load live_odds config
    from statscout.config_models import load_config
    live_odds_cfg = load_config().get("live_odds", {})
    live_enabled = live_odds_cfg.get("enabled", True)
    live_max_credits = live_odds_cfg.get("max_credits_per_run", 25)
    live_priority_sports = live_odds_cfg.get("priority_sports", [
        "basketball_nba", "americanfootball_nfl", "icehockey_nhl",
        "basketball_ncaab", "baseball_mlb", "basketball_wnba"
    ])
    live_bookmakers = live_odds_cfg.get("bookmakers", [
        "fanduel", "draftkings", "betmgm", "betrivers", "lowvig"
    ])
    
    # Step 2a: Fetch LIVE odds (inPlay) - ONLY if enabled and budget allows
    # Sports = intersection of active_leagues_today + priority_sports
    live_sports = [s for s in live_priority_sports if s in active_leagues]
    live_odds_results = {}
    
    if live_enabled and live_sports and slate_budget >= live_max_credits:
        live_budget = min(live_max_credits, slate_budget // 2)  # Cap at half slate
        print(f"[Orchestrator] Live odds enabled: {len(live_sports)} sports, budget={live_budget} credits")
        
        try:
            from statscout.fetch import odds as odds_api
            import concurrent.futures
            
            # Get DB connection for live odds (use orchestrator's or create new)
            live_db = orchestrator._db if hasattr(orchestrator, '_db') else dbmod.connect()
            
            loop = asyncio.get_event_loop()
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
            
            def poll_one_sport(sport, db_conn):
                try:
                    return sport, odds_api.live_odds(
                        db_conn,
                        sport, 
                        bookmakers=live_bookmakers,
                        markets=("h2h", "spreads", "totals"),
                        budget=live_budget,
                        credits=3
                    )
                except Exception as e:
                    print(f"[Orchestrator] Error polling live odds for {sport}: {e}")
                    return sport, None
            
            tasks = [loop.run_in_executor(executor, poll_one_sport, sport, live_db) for sport in live_sports]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for result in results:
                if isinstance(result, tuple):
                    sport, data = result
                    if data:
                        live_odds_results[sport] = data
            
            executor.shutdown(wait=False)
            
            # Count live events
            live_events = sum(len(d.get("events", [])) if isinstance(d, dict) and d.get("events") else len(d) if isinstance(d, list) else 0 for d in live_odds_results.values())
            print(f"[Orchestrator] Live odds: {live_events} events across {len(live_odds_results)} sports")
            
        except Exception as e:
            # Avoid closure issues with dbmod
            err_msg = str(e)
            print(f"[Orchestrator] Live odds fetch error: {err_msg}")
    else:
        reason = "disabled" if not live_enabled else "no active priority sports" if not live_sports else f"budget={slate_budget} < {live_max_credits}"
        print(f"[Orchestrator] Skipping live odds ({reason})")
    
    # Step 2b: Fetch pre-game features (odds, stats, context)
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
    
    # Step 3: Build raw candidates from odds data (pre-game + live)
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
                # Check if game is live (inPlay flag from odds API)
                is_live = game.get("inPlay", False)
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
                        # Use action_public_betting (via public_betting key) - remap keymap
                        "public_betting": _remap_public_betting_keys(
                            features_results.get("public_betting", {}).get(sport, {}),
                            game.get("home_team", ""),
                            game.get("away_team", "")
                        ),
                        # Also provide public_betting_pct keyed by event_id for score.py
                        "public_betting_pct": {
                            game.get("id", ""): _remap_public_betting_keys(
                                features_results.get("public_betting", {}).get(sport, {}),
                                game.get("home_team", ""),
                                game.get("away_team", "")
                            )
                        },
                    },
                    "live": is_live  # Mark based on inPlay flag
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
                        # Public betting data for signals
                        "public_pct": (raw["game_context"].get("public_betting") or {}).get(market_key, {}).get("home", 0.5),
                        "money_pct": (raw["game_context"].get("public_betting") or {}).get(market_key, {}).get("home_money", 0.5),
                        "ticket_pct": (raw["game_context"].get("public_betting") or {}).get(market_key, {}).get("home", 0.5),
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
                                candidate = {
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
                                }
                                scored_candidates.append(candidate)
                            else:
                                print(f"[Orchestrator] Filtered: {raw['sport']} {market_key} {outcome} edge={edge:.3f} prob={model_prob:.2f}")
                        except asyncio.TimeoutError:
                            print(f"[Orchestrator] Score timeout for {raw['sport']} {market_key} {outcome}")
                    finally:
                        unsubscribe()
            except Exception as e:
                print(f"[Orchestrator] Error scoring market {market_key}: {e}")
    
    print(f"[Orchestrator] Scored {len(scored_candidates)} candidates")
    
    # Run ALL candidates through GateCouncil (same gates for pre-game and live)
    filtered_candidates = []
    for candidate in scored_candidates:
        eval_request_id = str(uuid.uuid4())
        eval_future = asyncio.Future()
        
        async def on_gate_result(event):
            if event.data.get("request_id") == eval_request_id:
                eval_future.set_result(event.data)
        
        orchestrator.event_bus.subscribe("gates.single_result", on_gate_result)
        
        await orchestrator.event_bus.publish("gates.evaluate_single", {
            "request_id": eval_request_id,
            "candidate": candidate,
            "context": {
                "portfolio": {},
                "run_id": run_id,
            }
        })
        
        try:
            gate_result = await asyncio.wait_for(eval_future, timeout=10.0)
            decision = gate_result.get("decision", {})
            if decision.get("final_decision", False):
                filtered_candidates.append(candidate)
        except asyncio.TimeoutError:
            print(f"[Orchestrator] Gate evaluation timeout for {candidate.get('event_id')}")
        finally:
            # Unsubscribe handler
            pass
    
    candidates = filtered_candidates
    print(f"[Orchestrator] {len(candidates)} candidates after gating")
    
    # Step 5: Generate picks via PicksAgent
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
    
    # Step 7: Generate props via PlayerPropTransformerAgent
    if raw_candidates:
        props_request_id = str(uuid.uuid4())
        props_future = asyncio.Future()
        
        async def on_props_batch(event):
            if event.data.get("request_id") == props_request_id:
                props_future.set_result(event.data)
        
        orchestrator.event_bus.subscribe("props.batch_response", on_props_batch)
        
        # Get player stats from features for enrichment
        player_stats = features_results.get("player_stats", {})
        
        # Build props request from scored candidates that are player props
        prop_requests = []
        for raw in raw_candidates:
            sport = raw.get("sport", "")
            event_id = raw.get("event_id", "")
            markets = raw.get("markets", {})
            home_team = raw.get("home_team", "")
            away_team = raw.get("away_team", "")
            
            # Get season stats for this sport
            sport_player_stats = player_stats.get(sport, {})
            
            # Check for player prop markets
            for market_key, quotes in markets.items():
                if "player_" in market_key:
                    for outcome, quote in _best_quotes(quotes).items():
                        price = quote["price"]
                        point = quote.get("point")
                        implied_prob = om.american_to_implied(price)
                        
                        # Parse player name and side from outcome (format: "Player Name Over/Under")
                        outcome_name = outcome.strip()
                        player_name = ""
                        side = "over"
                        if " Over" in outcome_name:
                            player_name = outcome_name.replace(" Over", "").strip()
                            side = "over"
                        elif " Under" in outcome_name:
                            player_name = outcome_name.replace(" Under", "").strip()
                            side = "under"
                        
                        # Look up player season stats
                        player_key = player_name.lower()
                        season_data = sport_player_stats.get(player_key, {})
                        
                        # Extract prop_type from market_key (e.g., "player_points" -> "points")
                        prop_type = market_key.replace("player_", "")
                        
                        # Map ESPN stat keys to prop types
                        stat_map = {
                            "points": "PTS",
                            "rebounds": "REB",
                            "assists": "AST",
                            "threes": "3PM",
                            "steals": "STL",
                            "blocks": "BLK",
                            "turnovers": "TOV",
                            "points_rebounds": "PTS_REB",
                            "points_rebounds_assists": "PRA",
                            "pass_attempts": "PASS_ATT",
                            "rush_attempts": "RUSH_ATT",
                            "passing_yards": "PASS_YDS",
                            "rushing_yards": "RUSH_YDS",
                            "receiving_yards": "REC_YDS",
                            "receptions": "REC",
                            "anytime_td": "TD",
                            "shots_on_goal": "SHOTS",
                            "goals": "GOALS",
                            "saves": "SAVES",
                        }
                        stat_key = stat_map.get(prop_type, "PTS")
                        season_avg = season_data.get(stat_key, 0)
                        
                        # Build request with available data + sensible defaults
                        prop_requests.append({
                            "player_id": player_key,
                            "player_name": player_name,
                            "team": home_team if "home" in event_id.lower() else away_team,  # best guess
                            "opponent": away_team if "home" in event_id.lower() else home_team,
                            "is_home": "home" in event_id.lower(),
                            "prop_type": prop_type,
                            "line": point or 0,
                            "odds_over": price if side == "over" else -110,
                            "odds_under": price if side == "under" else -110,
                            "recent_form": [season_avg] * 5,  # fallback to season avg
                            "season_avg": season_avg,
                            "season_std": season_avg * 0.2 if season_avg else 0,  # rough estimate
                            "usage_rate": 0.2,
                            "minutes_avg": season_data.get("MIN", 30),
                            "pace_projection": 100,
                            "opponent_defense_rank": 15,
                            "opponent_pace": 100,
                            "rest_days": 1,
                            "is_back_to_back": False,
                            "injury_status": "healthy",
                            "market_implied_prob": implied_prob,
                            "sharp_money_side": "none",
                            "regime": "normal",
                            # Keep original fields for response mapping
                            "_event_id": event_id,
                            "_sport": sport,
                            "_market": market_key,
                            "_outcome": outcome,
                            "_side": side,
                            "_price": price,
                        })
        
        if prop_requests:
            # Deduplicate by event+market+outcome
            seen = set()
            unique_props = []
            for p in prop_requests:
                key = (p["_event_id"], p["_market"], p["_outcome"])
                if key not in seen:
                    seen.add(key)
                    unique_props.append(p)
            
            # Limit to reasonable number for transformer
            max_props = 100
            if len(unique_props) > max_props:
                unique_props.sort(key=lambda p: abs(p["market_implied_prob"] - 0.5))
                unique_props = unique_props[:max_props]
            
            print(f"[Orchestrator] Requesting props predictions for {len(unique_props)} prop candidates")
            
            await orchestrator.event_bus.publish("props.batch_request", {
                "request_id": props_request_id,
                "props": unique_props,
            })
            
            try:
                props_data = await asyncio.wait_for(props_future, timeout=30.0)
                props_predictions = props_data.get("predictions", [])
                print(f"[Orchestrator] Received {len(props_predictions)} props predictions")
                
                # Convert predictions to pick format and send to picks pipeline
                prop_picks = []
                for pred in props_predictions:
                    edge_over = pred.get("edge_over", 0)
                    edge_under = pred.get("edge_under", 0)
                    over_prob = pred.get("over_probability", 0.5)
                    under_prob = pred.get("under_probability", 0.5)
                    confidence = pred.get("confidence", 0.5)
                    
                    # Pick the side with positive edge
                    # Use echoed metadata (_event_id, _sport, _market, _side, _price) for accurate mapping
                    event_id = pred.get("_event_id", pred.get("player_id", ""))
                    sport = pred.get("_sport", "")
                    market = pred.get("_market", pred.get("prop_type", ""))
                    orig_side = pred.get("_side", "over")
                    orig_price = pred.get("_price", -110)
                    
                    if edge_over > 0.02 and over_prob > 0.52:
                        prop_picks.append({
                            "event_id": event_id,
                            "sport": sport,
                            "market": market,
                            "side": "over",
                            "outcome": "over",
                            "model_prob": over_prob,
                            "edge": edge_over,
                            "price": pred.get("odds_over", orig_price if orig_side == "over" else -110),
                            "point": pred.get("line", 0),
                            "best_price": pred.get("odds_over", orig_price if orig_side == "over" else -110),
                            "category_scores": {},
                            "model_name": "player_prop_transformer",
                            "confidence": confidence,
                        })
                    elif edge_under > 0.02 and under_prob > 0.52:
                        prop_picks.append({
                            "event_id": event_id,
                            "sport": sport,
                            "market": market,
                            "side": "under",
                            "outcome": "under",
                            "model_prob": under_prob,
                            "edge": edge_under,
                            "price": pred.get("odds_under", orig_price if orig_side == "under" else -110),
                            "point": pred.get("line", 0),
                            "best_price": pred.get("odds_under", orig_price if orig_side == "under" else -110),
                            "category_scores": {},
                            "model_name": "player_prop_transformer",
                            "confidence": confidence,
                        })
                
                if prop_picks:
                    print(f"[Orchestrator] Generated {len(prop_picks)} prop picks with edge")
                    # Add to pending props for notification
                    for pp in prop_picks:
                        orchestrator._pending_props.append(pp)
                    
                    # Persist prop picks to database
                    db = getattr(orchestrator, "_db", None)
                    owns_db = db is None
                    if owns_db:
                        db = dbmod.connect()
                    try:
                        _persist_props(db, prop_picks)
                    finally:
                        if owns_db:
                            db.close()
                    
                    # Flush pending props for daily summary (includes props now)
                    await orchestrator._flush_pending_picks()
                    
                    # Publish props batch response for NotificationAgent
                    await orchestrator.event_bus.publish("props.batch_response", {
                        "request_id": props_request_id,
                        "props": prop_picks,
                        "run_id": run_id,
                    })
                    
                    # Build parlays and SGPs from picks + props
                    try:
                        from ..engine import picks as picks_mod
                        # Get all picks for parlay building
                        all_legs = list(picks) + list(prop_picks)
                        if all_legs and cfg.get("ship_parlays", True):
                            # Build cross-game parlays
                            parlays = picks_mod.build_parlays(
                                all_legs,
                                max_legs=cfg.get("max_parlay_legs", 3),
                                min_prob=cfg.get("min_parlay_prob", 0.25),
                                max_leg_edge=cfg.get("max_parlay_leg_edge", cfg.get("max_edge_to_pick")),
                                max_parlay_edge=cfg.get("max_parlay_edge"),
                                min_leg_prob=cfg.get("min_parlay_leg_prob"),
                                max_leg_prob=cfg.get("max_parlay_leg_prob")
                            )
                            
                            if parlays:
                                # Add metadata to parlays
                                for p in parlays:
                                    p["event_id"] = f"parlay_{uuid.uuid4().hex[:8]}"
                                    p["event_label"] = "Cross-game parlay"
                                    p["sports"] = list(set(leg.get("sport", "") for leg in p.get("legs", [])))
                                
                                # Add to pending parlays
                                for p in parlays:
                                    orchestrator._pending_parlays.append(p)
                                
                                # Persist parlays
                                db = getattr(orchestrator, "_db", None)
                                owns_db = db is None
                                if owns_db:
                                    db = dbmod.connect()
                                try:
                                    _persist_parlays(db, parlays)
                                finally:
                                    if owns_db:
                                        db.close()
                                
                                # Publish parlays event
                                await orchestrator.event_bus.publish("parlays.generated", {
                                    "request_id": str(uuid.uuid4()),
                                    "parlays": parlays,
                                    "run_id": run_id,
                                })
                            
                            # Build SGPs (same-game correlated parlays)
                            try:
                                from ..engine.sgp_engine import SGPEngine
                                from collections import defaultdict
                                by_event = defaultdict(list)
                                for c in all_legs:
                                    if c.get("live"):
                                        continue
                                    by_event[c["event_id"]].append(c)
                                
                                sgps = []
                                for _eid, legs in by_event.items():
                                    if len(legs) >= 2:
                                        _sgp_eng = SGPEngine(
                                            db=db if 'db' in locals() else None,
                                            min_legs=2,
                                            max_legs=cfg.get("max_parlay_legs", 3)
                                        )
                                        _event_sgps = _sgp_eng.build_sgps_for_event(
                                            _eid, 
                                            legs[0].get("sport", ""), 
                                            legs, 
                                            max_sgps=5
                                        )
                                        for s in _event_sgps:
                                            s["event_id"] = _eid
                                            s["event_label"] = legs[0].get("event_label", "")
                                            s["same_game"] = True
                                            sgps.append(s)
                                
                                if sgps:
                                    # Add to pending SGPs
                                    for s in sgps:
                                        orchestrator._pending_parlays.append(s)
                                    
                                    # Persist SGPs
                                    db = getattr(orchestrator, "_db", None)
                                    owns_db = db is None
                                    if owns_db:
                                        db = dbmod.connect()
                                    try:
                                        _persist_parlays(db, sgps)
                                    finally:
                                        if owns_db:
                                            db.close()
                                    
                                    # Publish SGPs event
                                    await orchestrator.event_bus.publish("sgps.generated", {
                                        "request_id": str(uuid.uuid4()),
                                        "sgps": sgps,
                                        "run_id": run_id,
                                    })
                            except Exception as e:
                                print(f"[Orchestrator] SGP build error: {e}")
                    except Exception as e:
                        print(f"[Orchestrator] Parlay/SGP build error: {e}")
                    
                    # Flush pending for daily summary (includes parlays/SGPs now)
                    await orchestrator._flush_pending_picks()
                
            except asyncio.TimeoutError:
                print(f"[Orchestrator] Props batch prediction timeout")
            except Exception as e:
                print(f"[Orchestrator] Props batch prediction error: {e}")
    
    # Export metrics for observability (GH Actions can parse JSON)
    try:
        from .. import db as dbmod
        db = dbmod.connect()
        
        # Query recent picks for metrics
        picks_1h = db.execute("""
            SELECT COUNT(*) as cnt, 
                   AVG(edge) as avg_edge,
                   AVG(model_prob) as avg_model_prob,
                   AVG(clv_delta) as avg_clv,
                   SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) as wins,
                   SUM(CASE WHEN result='loss' THEN 1 ELSE 0 END) as losses
            FROM picks 
            WHERE ts > ? AND result IS NOT NULL
        """, (time.time() - 3600,)).fetchone()
        
        props_1h = db.execute("""
            SELECT COUNT(*) as cnt,
                   AVG(edge) as avg_edge,
                   AVG(model_prob) as avg_model_prob
            FROM prop_picks 
            WHERE ts > ? AND result IS NOT NULL
        """, (time.time() - 3600,)).fetchone()
        
        metrics = {
            "run_id": run_id,
            "timestamp": time.time(),
            "picks_last_hour": {
                "count": picks_1h["cnt"] if picks_1h else 0,
                "avg_edge": picks_1h["avg_edge"] if picks_1h else 0,
                "avg_model_prob": picks_1h["avg_model_prob"] if picks_1h else 0,
                "avg_clv": picks_1h["avg_clv"] if picks_1h else 0,
                "wins": picks_1h["wins"] if picks_1h else 0,
                "losses": picks_1h["losses"] if picks_1h else 0,
            },
            "props_last_hour": {
                "count": props_1h["cnt"] if props_1h else 0,
                "avg_edge": props_1h["avg_edge"] if props_1h else 0,
                "avg_model_prob": props_1h["avg_model_prob"] if props_1h else 0,
            },
            "budget": {
                "run_cap": run_cap if 'run_cap' in locals() else 0,
                "slate_budget": slate_budget if 'slate_budget' in locals() else 0,
            }
        }
        
        # Print as JSON for GH Actions parsing
        import json
        print(f"[METRICS] {json.dumps(metrics)}")
        
        db.close()
    except Exception as e:
        print(f"[Orchestrator] Metrics export error: {e}")
    
    print(f"[Orchestrator] Scheduled pick generation cycle complete: {run_id}")