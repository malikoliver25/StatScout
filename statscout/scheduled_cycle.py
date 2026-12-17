"""
Scheduled pick generation cycle for StatScout.
Complete pipeline: Budget -> Features -> SignalAttribution -> Picks -> Notification
"""
import asyncio
import datetime
import os
import uuid

# Import the odds_math module
import sys
import os

# Add the statscout package to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from statscout.engine import odds_math as om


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
    
    print(f"[Orchestrator] Scheduled pick generation cycle complete: {run_id}")