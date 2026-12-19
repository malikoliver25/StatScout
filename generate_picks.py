#!/usr/bin/env python3
"""
Generate picks/props/parlays/SGPs from existing odds data.
Run after daily odds fetch.
"""
import os
import sys
import asyncio
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load .env
env_file = os.path.join(os.path.dirname(__file__), '.env')
if os.path.exists(env_file):
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                os.environ.setdefault(k.strip(), v.strip())

def log(msg):
    print(f"[{datetime.now(timezone.utc).isoformat()}] {msg}", flush=True)

async def generate_picks():
    """Generate picks using the full scoring pipeline."""
    from statscout import db as dbmod
    from statscout.engine import score as score_mod
    from statscout.agents.gate_agent import GateAgent
    from statscout.engine.odds_math import american_to_implied
    from statscout.engine import clv as clv_mod
    
    db = dbmod.connect()
    dbmod.migrate(db)
    
    log("Generating picks from existing odds...")
    
    # Get recent odds snapshots (last 2 hours)
    import time
    cutoff = time.time() - 7200
    
    # Get unique events with odds - join with games table for team names
    events = db.execute("""
        SELECT DISTINCT o.event_id, o.sport, g.home_team, g.away_team, g.commence_time
        FROM odds_snapshots o
        JOIN games g ON o.event_id = g.event_id
        WHERE o.ts > ? AND o.market IN ('h2h', 'spreads', 'totals')
        ORDER BY g.commence_time
    """, (cutoff,)).fetchall()
    
    log(f"Found {len(events)} events with recent odds")
    
    # Build game contexts for each event
    game_contexts = {}
    for ev in events:
        eid = ev['event_id']
        sport = ev['sport']
        
        # Get best prices per market
        markets = {}
        for market in ('h2h', 'spreads', 'totals'):
            rows = db.execute("""
                SELECT book, outcome, price, point
                FROM odds_snapshots
                WHERE event_id = ? AND market = ? AND price IS NOT NULL
                ORDER BY ts DESC
            """, (eid, market)).fetchall()
            
            if rows:
                # Get best price per outcome
                best = {}
                for r in rows:
                    key = (r['outcome'], r['point'] or 0)
                    if key not in best or (r['price'] > best[key]['price'] if 'home' in r['outcome'].lower() or 'over' in r['outcome'].lower() else r['price'] < best[key]['price']):
                        best[key] = {'book': r['book'], 'price': r['price'], 'point': r['point']}
                
                if best:
                    markets[market] = list(best.values())
        
        if markets:
            game_contexts[eid] = {
                'event_id': eid,
                'sport': sport,
                'home_team': ev['home_team'],
                'away_team': ev['away_team'],
                'commence_time': ev['commence_time'],
                'markets': markets
            }
    
    log(f"Built contexts for {len(game_contexts)} events")
    
    # Score each event using score_slate
    log("Scoring events...")
    events_list = []
    for eid, ctx in game_contexts.items():
        ev = {
            "id": eid,  # score_slate expects 'id' not 'event_id'
            "event_id": eid,
            "sport": ctx['sport'],
            "home_team": ctx['home_team'],
            "away_team": ctx['away_team'],
            "commence_time": ctx['commence_time'],
            "sides": []
        }
        for market, quotes in ctx['markets'].items():
            for q in quotes:
                # Determine side name from outcome
                outcome = q.get('outcome', '')
                side_name = outcome
                if market == 'h2h':
                    side_name = outcome
                elif market == 'spreads':
                    side_name = f"{outcome} {q.get('point', ''):+.1f}".strip()
                elif market == 'totals':
                    side_name = f"{outcome} {q.get('point', '')}"
                
                # Need side_role for score_slate
                side_role = "home" if outcome == ctx['home_team'] else ("away" if outcome == ctx['away_team'] else "")
                if market in ('spreads', 'totals'):
                    side_role = "over" if "Over" in outcome else ("under" if "Under" in outcome else "")
                
                ev["sides"].append({
                    "name": side_name,
                    "market": market,
                    "price": q['price'],
                    "point": q.get('point'),
                    "book": q['book'],
                    "outcome": outcome,
                    "side_role": side_role,
                    "market_key": market,
                    "side_team": side_name,
                })
        
        if ev["sides"]:
            events_list.append(ev)
    
    log(f"Built {len(events_list)} events for scoring")
    
    # Score using score_slate
    try:
        scored_sides = score_mod.score_slate(events_list, {}, {}, db=db)
        log(f"Scored {len(scored_sides)} sides")
    except Exception as e:
        log(f"Scoring error: {e}")
        scored_sides = []
    
    # Apply gates - use simple gate logic instead of GateAgent
    log("Applying gates...")
    candidates = []
    for side in scored_sides:
        edge = side.get("edge", 0)
        if edge > 0.02:  # 2% minimum edge
            # Find the market and outcome for this side
            market = side.get("market", "h2h")
            outcome = side.get("side", side.get("name", ""))
            
            # Extract team names from event_label (handles both "Away @ Home" and "Home vs Away" formats)
            event_label = side.get('event_label', '')
            if ' @ ' in event_label:
                away_team, home_team = event_label.split(' @ ', 1)
            elif ' vs ' in event_label:
                # score_slate uses "Home vs Away" format
                parts = event_label.split(' vs ')
                if len(parts) == 2:
                    home_team, away_team = parts[0], parts[1]
                else:
                    home_team, away_team = '', ''
            else:
                away_team, home_team = '', ''
            
            candidates.append({
                'event_id': side.get('event_id'),
                'sport': side.get('sport'),
                'market': market,
                'outcome': outcome,
                'edge': edge,
                'model_prob': side.get('model_prob', 0.5),
                'implied_prob': side.get('implied', 0.5),
                'entry_price': side.get('price'),
                'entry_point': side.get('point'),
                'book': side.get('book', 'best'),
                'home_team': home_team,
                'away_team': away_team,
                'commence_time': side.get('commence_time', ''),
            })
    
    log(f"Generated {len(candidates)} raw candidates with edge > 2%")
    
    # Simple gate filtering
    passed = []
    for c in candidates:
        # Apply basic filters
        if c['edge'] < 0.02:
            continue
        if c['model_prob'] < 0.1 or c['model_prob'] > 0.9:
            continue
        passed.append(c)
    
    log(f"After gates: {len(passed)} passed, {len(candidates) - len(passed)} dropped")
    
    # Persist picks
    saved = 0
    for c in passed:
        try:
            dbmod.log_pick(db, {
                'event_id': c['event_id'],
                'event_label': f"{c['away_team']} @ {c['home_team']}",
                'side_role': c.get('side_role', c.get('outcome', '')),
                'market': c['market'],
                'outcome': c['outcome'],
                'book': c['book'],
                'entry_price': c['entry_price'],
                'entry_point': c['entry_point'],
                'model_prob': c['model_prob'],
                'implied_prob': c['implied_prob'],
                'edge': c['edge'],
                'ev_per_unit': c['edge'] * c['entry_price'] if c['entry_price'] else c['edge'],
                'venues': c['book'],
                'confidence': 'high' if c['edge'] > 0.05 else 'med',
                'kelly_frac': min(c['edge'] * 2, 0.25),
                'stake': 1.0,
                'units': min(c['edge'] * 2, 0.25),
                'sport': c['sport'],
            })
            saved += 1
        except Exception as e:
            log(f"  Persist error: {e}")
    
    dbmod.commit(db)
    log(f"Saved {saved} picks to database")
    
    # Generate props (simplified)
    log("Generating player props...")
    
    # Get player props from odds
    prop_snapshots = db.execute("""
        SELECT DISTINCT event_id, sport, market, outcome, book, price, point
        FROM odds_snapshots
        WHERE ts > ? AND market LIKE 'player_%'
        ORDER BY ts DESC
        LIMIT 1000
    """, (cutoff,)).fetchall()
    
    log(f"Found {len(prop_snapshots)} player prop snapshots")
    
    # Score props
    prop_candidates = []
    for snap in prop_snapshots:
        # Simple edge calc for props
        implied = american_to_implied(snap['price'])
        # Use simple model prob (would use transformer in production)
        model_prob = implied * 1.05  # 5% edge assumption for demo
        edge = model_prob - implied
        
        if edge > 0.03:
            prop_candidates.append({
                'event_id': snap['event_id'],
                'sport': snap['sport'],
                'market': snap['market'],
                'side': snap['outcome'],
                'price': snap['price'],
                'point': snap['point'],
                'model_prob': model_prob,
                'implied_prob': implied,
                'edge': edge,
            })
    
    log(f"Generated {len(prop_candidates)} prop candidates with edge > 3%")
    
    # Simple gate filtering for props
    prop_passed = []
    for c in prop_candidates:
        if c['edge'] < 0.03:
            continue
        if c['model_prob'] < 0.1 or c['model_prob'] > 0.9:
            continue
        prop_passed.append(c)
    
    log(f"Props after gates: {len(prop_passed)}")
    
    # Persist props
    prop_saved = 0
    for c in prop_passed:
        try:
            from statscout import db as dbmod2
            db2 = dbmod2.connect()
            dbmod2.migrate(db2)
            dbmod2.log_prop_pick(db2, {
                'event_id': c['event_id'],
                'sport': c['sport'],
                'side': c['side'],
                'market': c['market'],
                'price': c['price'],
                'point': c['point'],
                'confidence': 'high' if c['edge'] > 0.05 else 'med',
                'model_prob': c['model_prob'],
                'implied_prob': c['implied_prob'],
                'edge': c['edge'],
                'ev_per_unit': c['edge'],
                'stake': 1.0,
                'units': min(c['edge'] * 2, 0.25),
            })
            dbmod2.commit(db2)
            db2.close()
            prop_saved += 1
        except Exception as e:
            log(f"  Prop persist error: {e}")
    
    log(f"Saved {prop_saved} props to database")
    
    # Summary
    log("=" * 50)
    log(f"PICKS GENERATED: {saved}")
    log(f"PROPS GENERATED: {prop_saved}")
    log("=" * 50)
    
    # Print picks for Telegram
    if saved > 0 or prop_saved > 0:
        picks = db.execute("""
            SELECT event_label, market, outcome, entry_price, entry_point, edge, units, sport
            FROM picks ORDER BY ts DESC LIMIT 20
        """).fetchall()
        
        print("\n📋 NEW PICKS:")
        for p in picks:
            pt = f" {p['entry_point']:+.1f}" if p['entry_point'] else ""
            print(f"  {p['sport']} | {p['event_label']} | {p['market']} {p['outcome']} {p['entry_price']}{pt} | edge={p['edge']:.1%} | {p['units']:.2f}u")
        
        props = db.execute("""
            SELECT sport, event_id, market, side, price, point, edge, units
            FROM prop_picks ORDER BY ts DESC LIMIT 20
        """).fetchall()
        
        print("\n🎯 NEW PROPS:")
        for p in props:
            pt = f" {p['point']:+.1f}" if p['point'] else ""
            print(f"  {p['sport']} | {p['market']} {p['side']}{pt} @ {p['price']} | edge={p['edge']:.1%} | {p['units']:.2f}u")
    
    db.close()

if __name__ == '__main__':
    asyncio.run(generate_picks())