#!/usr/bin/env python3
"""
StatScout CSV Cache Warmer & Research Agent Tester
Run this locally where you have internet access to:
1. Download nflverse CSVs (depth_charts, injuries, schedules, pbp, snap_counts)
2. Test research agent against a real NFL game
"""

import os
import sys
import asyncio
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

# Enable dry-run mode (no paid API calls)
os.environ["STATSCOUT_DRY_RUN"] = "1"

# Optional: Use custom cache location
# os.environ["STATSCOUT_CSV_CACHE"] = "/path/to/your/cache"

# Enable cache warming
os.environ["STATSCOUT_WARM_CSV_CACHE"] = "1"


async def warm_caches(season: int = 2024):
    """Download all nflverse CSVs for a season."""
    print(f"\n{'='*60}")
    print(f"Warming CSV cache for {season} season")
    print(f"{'='*60}")
    
    from statscout.fetch.csv_cache import download_csv, CSV_CACHE_DIR
    
    csv_sources = ["depth_charts", "injuries", "schedules", "pbp", "snap_counts"]
    
    for name in csv_sources:
        print(f"\nDownloading {name}...")
        cache_path = CSV_CACHE_DIR / f"{name}_{season}.csv"
        if cache_path.exists():
            size_mb = cache_path.stat().st_size / (1024 * 1024)
            print(f"  Already exists ({size_mb:.1f} MB)")
            continue
            
        success = download_csv(name, season, force=True)
        if success:
            size_mb = cache_path.stat().st_size / (1024 * 1024)
            print(f"  ✓ Downloaded ({size_mb:.1f} MB)")
        else:
            print(f"  ✗ Failed")
    
    print(f"\nCache location: {CSV_CACHE_DIR}")
    print(f"Files: {list(CSV_CACHE_DIR.glob('*.csv'))}")


async def verify_cache(season: int = 2024):
    """Verify cached data loads correctly."""
    print(f"\n{'='*60}")
    print(f"Verifying cache for {season} season")
    print(f"{'='*60}")
    
    from statscout.fetch.csv_cache import (
        get_depth_chart, get_injuries, get_schedule, 
        get_team_injuries, get_game_weather
    )
    
    # Test depth chart
    depth = get_depth_chart(season)
    print(f"\nDepth chart: {len(depth)} teams")
    for team, qbs in list(depth.items())[:5]:
        print(f"  {team}: starter={qbs.get('starter', 'N/A')}, backup={qbs.get('backup', 'N/A')}")
    
    # Test injuries
    injuries = get_injuries(season)
    print(f"\nInjuries: {len(injuries)} rows")
    if injuries:
        print(f"  Columns: {list(injuries[0].keys())}")
        # Show sample
        for inj in injuries[:3]:
            print(f"  {inj.get('team', 'N/A')}: {inj.get('full_name', inj.get('player', 'N/A'))} - {inj.get('report_status', inj.get('status', 'N/A'))}")
    
    # Test schedule
    schedule = get_schedule(season)
    print(f"\nSchedule: {len(schedule)} games")
    if schedule:
        print(f"  Columns: {list(schedule[0].keys())}")
        # Show week 1 games
        week1 = [g for g in schedule if str(g.get('week', '')).strip() == '1']
        print(f"  Week 1 games: {len(week1)}")
        for g in week1[:5]:
            print(f"  {g.get('away_team', 'N/A')} @ {g.get('home_team', 'N/A')} - {g.get('game_date', 'N/A')}")
    
    # Test team injuries
    kc_inj = get_team_injuries("KC", season)
    print(f"\nKC Injuries: {len(kc_inj)}")
    for inj in kc_inj[:5]:
        print(f"  {inj.get('full_name', inj.get('player', 'N/A'))} - {inj.get('report_status', inj.get('status', 'N/A'))}: {inj.get('injury', 'N/A')}")
    
    # Test game weather (if any game has weather data)
    if schedule:
        game_id = schedule[0].get('game_id')
        if game_id:
            weather = get_game_weather(game_id, season)
            print(f"\nGame weather for {game_id}: {weather}")


async def test_research_agent(
    sport: str = "americanfootball_nfl",
    market: str = "spreads",
    home_team: str = "Kansas City Chiefs",
    away_team: str = "Buffalo Bills",
    game_date: str = "2024-12-15",
    iterations: int = 2
):
    """Run research agent against a real game."""
    print(f"\n{'='*60}")
    print(f"Running Research Agent")
    print(f"{'='*60}")
    print(f"Target: {sport}:{market}")
    print(f"Game: {away_team} @ {home_team} on {game_date}")
    print(f"Iterations: {iterations}")
    
    from statscout.research.agent import ResearchAgent, ResearchSession
    from statscout.config_models import load_config
    
    # Load config
    config = load_config()
    
    # Create session
    session = ResearchSession(
        target_market=f"{sport}:{market}",
        home_team=home_team,
        away_team=away_team,
        game_date=game_date,
    )
    
    # Create agent
    agent = ResearchAgent(config.model_dump())
    
    # Run full research
    print("\nStarting research...")
    result = await agent.run_full_research(session)
    
    print(f"\n{'='*60}")
    print(f"Research Complete!")
    print(f"{'='*60}")
    print(f"Session ID: {result.get('session_id', 'N/A')}")
    print(f"Phase: {result.get('phase', 'N/A')}")
    print(f"Findings: {result.get('findings_count', 0)}")
    print(f"Adjustments: {result.get('adjustments_count', 0)}")
    print(f"Iterations: {result.get('iterations', 0)}")
    print(f"Success: {result.get('success', False)}")
    
    print("\nFindings:")
    for f in result.get('findings', []):
        print(f"  - {f.get('type', 'N/A')}: {f.get('description', 'N/A')[:100]}...")
    
    print("\nAdjustments:")
    for a in result.get('adjustments', [])[:10]:
        print(f"  - {a.get('type', 'N/A')}: {a.get('market', 'N/A')} delta={a.get('delta', 0):.4f} priority={a.get('priority', 'N/A')}")
    
    if len(result.get('adjustments', [])) > 10:
        print(f"  ... and {len(result['adjustments']) - 10} more")
    
    return result


async def find_real_game(season: int = 2024):
    """Find a real NFL game with interesting context."""
    print(f"\n{'='*60}")
    print(f"Finding real game for {season} season")
    print(f"{'='*60}")
    
    from statscout.fetch.csv_cache import get_schedule
    
    schedule = get_schedule(season)
    
    if not schedule:
        print("No schedule data available")
        return None
    
    # Find games with interesting matchups
    interesting = []
    for game in schedule:
        home = game.get('home_team', '')
        away = game.get('away_team', '')
        
        # Look for divisional games, prime-time, etc.
        is_divisional = (
            (home in ['KC', 'BUF'] and away in ['KC', 'BUF']) or
            (home in ['DAL', 'PHI', 'NYG', 'WAS'] and away in ['DAL', 'PHI', 'NYG', 'WAS']) or
            (home in ['BAL', 'CIN', 'CLE', 'PIT'] and away in ['BAL', 'CIN', 'CLE', 'PIT']) or
            (home in ['SF', 'SEA', 'LAR', 'ARI'] and away in ['SF', 'SEA', 'LAR', 'ARI'])
        )
        
        is_primetime = game.get('game_type', '') in ['SNF', 'MNF', 'TNF']
        
        if is_divisional or is_primetime:
            interesting.append({
                'game': game,
                'divisional': is_divisional,
                'primetime': is_primetime
            })
    
    if interesting:
        print(f"\nFound {len(interesting)} interesting games:")
        for i, item in enumerate(interesting[:10]):
            g = item['game']
            tags = []
            if item['divisional']: tags.append('DIV')
            if item['primetime']: tags.append('PRIME')
            print(f"  {g.get('away_team')} @ {g.get('home_team')} - Week {g.get('week')} - {g.get('game_date')} [{','.join(tags)}]")
        
        # Return first interesting game
        return interesting[0]['game']
    
    # Fallback to first game
    return schedule[0] if schedule else None


async def main():
    """Main entry point."""
    print("StatScout CSV Cache Warmer & Research Agent Tester")
    print("=" * 60)
    
    season = 2024  # Use 2024 season (full data available)
    
    # Step 1: Warm caches
    await warm_caches(season)
    
    # Step 2: Verify caches
    await verify_cache(season)
    
    # Step 3: Find a real game
    game = await find_real_game(season)
    
    if game:
        home_team = game.get('home_team')
        away_team = game.get('away_team')
        game_date = game.get('game_date', '').split('T')[0] if 'T' in str(game.get('game_date', '')) else game.get('game_date')
        
        print(f"\nSelected game: {away_team} @ {home_team} on {game_date}")
        
        # Step 4: Run research agent
        await test_research_agent(
            sport="americanfootball_nfl",
            market="spreads",
            home_team=home_team,
            away_team=away_team,
            game_date=game_date,
            iterations=2
        )
    else:
        print("No suitable game found. Testing with known matchup...")
        await test_research_agent(
            sport="americanfootball_nfl",
            market="spreads",
            home_team="Kansas City Chiefs",
            away_team="Buffalo Bills",
            game_date="2024-12-15",
            iterations=2
        )


if __name__ == "__main__":
    asyncio.run(main())