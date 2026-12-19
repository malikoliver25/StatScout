#!/usr/bin/env python3
"""
Fast scheduled runner using the full agent pipeline (CLI scheduled mode).
This runs the complete agent ecosystem with all signals/gates/filters.
"""

import asyncio
import sys
import os

# Add the statscout package to path
sys.path.insert(0, '/Users/malikoliver/statscout')

async def run_scheduled():
    """Run one scheduled pick generation cycle using the full agent pipeline."""
    from statscout.agents.cli import UnifiedOrchestrator
    import argparse
    
    # Create args for scheduled mode
    class Args:
        mode = "scheduled"
        config = None
        dry_run = False
        budget_per_run = 260.0
        pace_override = False
        enabled_agents = None
    
    args = Args()
    orchestrator = UnifiedOrchestrator(args)
    return await orchestrator.run_scheduled()

if __name__ == "__main__":
    result = asyncio.run(run_scheduled())
    sys.exit(result)