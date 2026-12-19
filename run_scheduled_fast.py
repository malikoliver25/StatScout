#!/usr/bin/env python3
"""
Fast scheduled runner using streamlined agent pipeline.
Only essential agents for pre-game analysis with fresh odds.
"""

import asyncio
import sys
import os

# Add the statscout package to path
sys.path.insert(0, '/Users/malikoliver/statscout')

async def run_scheduled_fast():
    """Run one scheduled pick generation cycle using streamlined agent pipeline."""
    from statscout.agents.cli import UnifiedOrchestrator
    
    # Create args for scheduled mode with MINIMAL agents
    class Args:
        mode = "scheduled"
        config = None
        dry_run = False
        budget_per_run = 260.0
        pace_override = False
        enabled_agents = "feature_store,feature_computation,signal_attribution,risk_engine,config_integration,regime_detection,prop_correlation,player_prop_transformer,model_selector,online_calibration,portfolio_construction,void_rules,late_swap,schedule,injury_impact,clv_attribution,alternative_data,news_sentiment,microstructure,budget_pacing,picks_agent,notification_agent,retention_agent"
    
    args = Args()
    orchestrator = UnifiedOrchestrator(args)
    return await orchestrator.run_scheduled()

if __name__ == "__main__":
    result = asyncio.run(run_scheduled_fast())
    sys.exit(result)
