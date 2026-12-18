#!/usr/bin/env python3
"""
Automated Model Promotion via Backtest Lift
Runs after backtest, promotes models that beat champion by threshold.
"""
import asyncio
import sys
from datetime import date, timedelta
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from statscout.backtest.runner import BacktestRunner, BacktestConfig
from statscout.model_registry import ModelRegistry, ModelStage


PROMOTION_THRESHOLD = 0.02  # 2% ROI lift required
MIN_PICKS = 50  # Minimum picks for statistical significance
MIN_CLIFT = 0.01  # 1% CLV lift


async def promote_models(
    start_date: date = None,
    end_date: date = None,
    threshold: float = PROMOTION_THRESHOLD,
    min_picks: int = MIN_PICKS,
) -> dict:
    """Run backtests for challenger models and promote if they beat champion."""
    
    if start_date is None:
        start_date = date.today() - timedelta(days=60)
    if end_date is None:
        end_date = date.today() - timedelta(days=1)
    
    registry = ModelRegistry()
    
    # Get all challenger models (STAGING stage)
    challengers = await registry.list_models(stage=ModelStage.STAGING)
    
    if not challengers:
        return {"promoted": [], "message": "No challenger models in STAGING"}
    
    promoted = []
    
    for model_meta in challengers:
        model_name = model_meta.name
        version = model_meta.version
        
        print(f"\n{'='*60}")
        print(f"Evaluating challenger: {model_name} v{version}")
        print(f"{'='*60}")
        
        # Run backtest for this model
        config = BacktestConfig(
            model_version=f"{model_name}:{version}",
            start_date=start_date,
            end_date=end_date,
            initial_bankroll=100.0,
            kelly_fraction=0.125,
            min_edge=0.05,
            max_edge=0.15,
            enable_agent_pipeline=False,
        )
        
        runner = BacktestRunner(config, registry._db if hasattr(registry, '_db') else None)
        try:
            result = await runner.run()
        except Exception as e:
            print(f"Backtest failed for {model_name}: {e}")
            continue
        
        # Check if we have enough picks
        if result.total_picks < min_picks:
            print(f"  SKIP: Only {result.total_picks} picks (min {min_picks})")
            continue
        
        # Get champion model for comparison
        champion_name = model_name.replace("_challenger", "_champion")
        champion_version_str = await registry.get_latest_version(champion_name)
        
        champion_roi = 0.0
        champion_clv = 0.0
        
        if champion_version_str:
            # Run backtest for champion (or use cached)
            champ_config = BacktestConfig(
                model_version=f"{champion_name}:{champion_version_str}",
                start_date=start_date,
                end_date=end_date,
                initial_bankroll=100.0,
                kelly_fraction=0.125,
                min_edge=0.05,
                max_edge=0.15,
                enable_agent_pipeline=False,
            )
            champ_runner = BacktestRunner(champ_config, registry._db if hasattr(registry, '_db') else None)
            try:
                champ_result = await champ_runner.run()
                champion_roi = champ_result.roi
                champion_clv = champ_result.clv_pct
            except Exception as e:
                print(f"  Champion backtest failed: {e}")
        
        # Compare
        roi_lift = result.roi - champion_roi
        clv_lift = result.clv_pct - champion_clv
        
        print(f"  Challenger: ROI={result.roi:.2%}, CLV={result.clv_pct:.2%}, picks={result.total_picks}")
        print(f"  Champion:   ROI={champion_roi:.2%}, CLV={champion_clv:.2%}")
        print(f"  Lift:       ROI={roi_lift:+.2%}, CLV={clv_lift:+.2%}")
        
        # Check promotion criteria
        if roi_lift >= threshold and clv_lift >= MIN_CLIFT:
            print(f"  ✅ PROMOTING: Lift exceeds threshold (ROI {roi_lift:+.2%} >= {threshold:.2%})")
            
            # Promote challenger to champion
            success = await registry.promote_to_production(
                name=model_name.replace("_challenger", "_champion"),
                version=version,
                deployed_by="auto_promote"
            )
            
            if success:
                # Archive old champion
                old_champ_version = await registry.get_latest_version(champion_name)
                if old_champ_version and old_champ_version != version:
                    await registry.transition_stage(
                        champion_name, 
                        old_champ_version, 
                        ModelStage.ARCHIVED
                    )
                
                promoted.append({
                    "model": model_name,
                    "version": version,
                    "roi_lift": roi_lift,
                    "clv_lift": clv_lift,
                    "picks": result.total_picks,
                })
            else:
                print(f"  ❌ Promotion failed")
        else:
            print(f"  ❌ Not promoting: ROI lift {roi_lift:+.2%} < {threshold:.2%} or CLV lift {clv_lift:+.2%} < {MIN_CLIFT:.2%}")
    
    return {"promoted": promoted, "count": len(promoted)}


async def main():
    import argparse
    parser = argparse.ArgumentParser(description="Auto-promote models via backtest lift")
    parser.add_argument("--days", type=int, default=60, help="Backtest window (days)")
    parser.add_argument("--threshold", type=float, default=0.02, help="ROI lift threshold")
    parser.add_argument("--min-picks", type=int, default=50, help="Minimum picks for significance")
    args = parser.parse_args()
    
    end_date = date.today() - timedelta(days=1)
    start_date = end_date - timedelta(days=args.days)
    
    result = await promote_models(
        start_date=start_date,
        end_date=end_date,
        threshold=args.threshold,
        min_picks=args.min_picks,
    )
    
    print(f"\n{'='*60}")
    print(f"PROMOTION SUMMARY")
    print(f"{'='*60}")
    print(f"Models promoted: {result['count']}")
    for p in result["promoted"]:
        print(f"  - {p['model']} v{p['version']}: ROI lift {p['roi_lift']:+.2%}, CLV lift {p['clv_lift']:+.2%}")
    
    return 0 if result["promoted"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
