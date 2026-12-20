#!/usr/bin/env python3
"""
Optimized full agent pipeline - all essential agents/signals, fresh odds, completes in ~60s.
Uses the orchestrator's scheduled cycle which includes all signals/gates/filters.
"""

import asyncio
import sys
import os
import signal

sys.path.insert(0, '/Users/malikoliver/statscout')

async def run_full_pipeline():
    """Run the full agent pipeline with timeout handling."""
    from statscout.agents.cli import UnifiedOrchestrator
    
    # Create args for scheduled mode with ALL essential agents
    class Args:
        mode = "scheduled"
        config = None
        dry_run = False
        budget_per_run = 260.0
        pace_override = False
        # Essential agents for pre-game analysis (excludes live/microstructure that hang)
        enabled_agents = (
            "feature_store,"
            "feature_computation,"
            "signal_attribution,"
            "risk_engine,"
            "config_integration,"
            "regime_detection,"
            "prop_correlation,"
            "player_prop_transformer,"
            "model_selector,"
            "online_calibration,"
            "portfolio_construction,"
            "void_rules,"
            "late_swap,"
            "schedule,"
            "injury_impact,"
            "clv_attribution,"
            "alternative_data,"
            "news_sentiment,"  # May hang on Bluesky - keep but handle
            "budget_pacing,"
            "picks_agent,"
            "notification_agent,"
            "retention_agent"
        )
    
    args = Args()
    orchestrator = UnifiedOrchestrator(args)
    
    # Set a hard timeout
    try:
        result = await asyncio.wait_for(orchestrator.run_scheduled(), timeout=120.0)
        return result
    except asyncio.TimeoutError:
        print("Pipeline timed out after 120s - attempting graceful shutdown")
        if orchestrator.orchestrator:
            await orchestrator.orchestrator.stop()
        return 1
    except Exception as e:
        print(f"Pipeline error: {e}")
        if orchestrator.orchestrator:
            await orchestrator.orchestrator.stop()
        return 1

if __name__ == "__main__":
    result = asyncio.run(run_full_pipeline())
    sys.exit(result)