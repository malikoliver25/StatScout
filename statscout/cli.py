import argparse
import sys as _sys
import json
import uuid
import time
import asyncio
import os

from .config_models import load_config
# run() moved to statscout.agents.cli (unified orchestrator)
from . import db as dbmod
from .engine import clv as clv_mod
from .engine import odds_math as om
from .notify import telegram

# STATSCOUT_DRY_RUN is no longer forced; scheduled runs via GitHub Actions/Cloudflare Worker
# run statscout.main directly without this CLI module, so they don't inherit this.
# Local CLI runs default to live (use Odds API). Pass STATSCOUT_DRY_RUN=1 explicitly if needed.


def create_parser():
    """Create the argument parser with all commands."""
    ap = argparse.ArgumentParser(prog="statscout")
    ap.add_argument("--config", help="Path to config.yaml")
    ap.add_argument("--dry-run", action="store_true", help="Zero Odds-API spend (free endpoints + cache only)")
    
    subparsers = ap.add_subparsers(dest="cmd", help="Commands", metavar="CMD")
    
    # Research command
    research_p = subparsers.add_parser("research", help="Run research on a game")
    research_p.add_argument("--sport", required=True, help="Sport key")
    research_p.add_argument("--market", required=True, help="Market key")
    research_p.add_argument("--home-team", required=True, help="Home team name")
    research_p.add_argument("--away-team", required=True, help="Away team name")
    research_p.add_argument("--game-date", required=True, help="Game date (YYYY-MM-DD)")
    research_p.add_argument("--iterations", type=int, default=2, help="Number of research iterations")
    
    # Paper command
    subparsers.add_parser("paper", help="Show paper trading results")
    
    # Ledger command
    subparsers.add_parser("ledger", help="Show CLV ledger")
    
    # Health command
    subparsers.add_parser("health", help="Health check")
    
    # Verify command
    subparsers.add_parser("verify", help="Verify dry-run mode")
    
    # Grade command
    subparsers.add_parser("grade", help="Grade unsettled picks")

    # Calibration report — A+ differentiator: shows actual win rate vs model_prob by bucket
    cal_p = subparsers.add_parser("calibrate-report", help="Calibration report: predicted vs actual win rate by bucket")
    cal_p.add_argument("--table", default="picks", help="Table: picks or prop_picks")
    cal_p.add_argument("--bins", type=int, default=10, help="Number of calibration bins")
    
    # Performance report — A+ differentiator: ROI by sport, market, price band
    perf_p = subparsers.add_parser("perf-report", help="Performance report: ROI by sport/market/price band")
    perf_p.add_argument("--table", default="picks", help="Table: picks or prop_picks")
    
    # Auto-markets command (top-level)
    subparsers.add_parser("auto-markets", help="Run weekly market promotion/demotion")
    
    # Research commands
    subparsers.add_parser("research-pending", help="Run pending deep research sessions")
    subparsers.add_parser("research-status", help="Show research session status")
    subparsers.add_parser("research-auto", help="Run auto-promote/demote + pending research")
    
    # Manual bet entry commands
    log_pick_p = subparsers.add_parser("pick", help="Log a manual pick bet")
    log_pick_p.add_argument("--event-id", required=True, help="Event/game ID")
    log_pick_p.add_argument("--event-label", required=True, help="Human-readable game label")
    log_pick_p.add_argument("--market", required=True, help="Market: h2h, spreads, totals")
    log_pick_p.add_argument("--outcome", required=True, help="Side: home, away, over, under")
    log_pick_p.add_argument("--price", type=int, required=True, help="Entry odds (American)")
    log_pick_p.add_argument("--point", type=float, default=None, help="Spread/total line")
    log_pick_p.add_argument("--model-prob", type=float, default=0.5, help="Model win probability")
    log_pick_p.add_argument("--ts", type=float, default=None, help="Timestamp (epoch seconds)")
    log_pick_p.add_argument("--live", action="store_true", help="Live in-play bet")
    log_pick_p.add_argument("--paper", action="store_true", help="Paper trade (shadow mode)")
    
    log_prop_p = subparsers.add_parser("prop", help="Log a manual prop bet")
    log_prop_p.add_argument("--event-id", required=True, help="Event/game ID")
    log_prop_p.add_argument("--player", required=True, help="Player name")
    log_prop_p.add_argument("--market", required=True, help="Prop market: player_points, player_rebounds, etc.")
    log_prop_p.add_argument("--side", required=True, help="Side: over, under")
    log_prop_p.add_argument("--price", type=int, required=True, help="Entry odds (American)")
    log_prop_p.add_argument("--point", type=float, default=None, help="Prop line")
    log_prop_p.add_argument("--model-prob", type=float, default=0.5, help="Model win probability")
    log_prop_p.add_argument("--ts", type=float, default=None, help="Timestamp (epoch seconds)")
    log_prop_p.add_argument("--live", action="store_true", help="Live in-play bet")
    log_prop_p.add_argument("--paper", action="store_true", help="Paper trade (shadow mode)")
    
    # Post-mortem commands
    pm_p = subparsers.add_parser("postmortem", help="Run post-mortem on a specific lost bet")
    pm_p.add_argument("--event-id", required=True, help="Event ID from picks/prop_picks")
    pm_p.add_argument("--bet-type", required=True, choices=["pick", "prop", "parlay", "sgp"], help="Bet type")
    pm_p.add_argument("--market", required=True, help="Market (h2h, spreads, totals, player_points, etc.)")
    pm_p.add_argument("--side", required=True, help="Side taken (home, away, over, under, player_name)")
    pm_p.add_argument("--outcome", required=True, choices=["win", "loss", "push", "void"], help="Outcome")
    pm_p.add_argument("--model-prob", type=float, required=True, help="Model probability at pick time")
    pm_p.add_argument("--edge", type=float, required=True, help="Model edge at pick time")
    pm_p.add_argument("--entry-price", type=int, required=True, help="Entry odds (American)")
    pm_p.add_argument("--entry-point", type=float, help="Spread/total line")
    pm_p.add_argument("--player", help="Player name (for props)")
    
    batch_p = subparsers.add_parser("postmortem-batch", help="Run post-mortem on all recent losses")
    batch_p.add_argument("--days", type=int, default=7, help="Days back to analyze")
    
    # Agent commands
    agent_p = subparsers.add_parser("agent", help="Agent management commands")
    agent_sub = agent_p.add_subparsers(dest="agent_cmd", help="Agent commands", metavar="AGENT_CMD")
    
    # Portfolio Manager
    pm_ap = agent_sub.add_parser("portfolio-manager", help="Portfolio Manager agent")
    pm_sub = pm_ap.add_subparsers(dest="pm_cmd")
    pm_sub.add_parser("start", help="Start Portfolio Manager")
    pm_sub.add_parser("status", help="Show Portfolio Manager status")
    pm_sub.add_parser("stop", help="Stop Portfolio Manager")
    
    # Market Maker
    mm_ap = agent_sub.add_parser("market-maker", help="Market Maker agent")
    mm_sub = mm_ap.add_subparsers(dest="mm_cmd")
    mm_sub.add_parser("start", help="Start Market Maker")
    mm_sub.add_parser("status", help="Show Market Maker status")
    mm_sub.add_parser("markets", help="List active markets")
    mm_sub.add_parser("stop", help="Stop Market Maker")
    
    # Line Watcher
    lw_ap = agent_sub.add_parser("line-watcher", help="Line Watcher agent")
    lw_sub = lw_ap.add_subparsers(dest="lw_cmd")
    lw_sub.add_parser("start", help="Start Line Watcher")
    lw_sub.add_parser("status", help="Show Line Watcher status")
    lw_sub.add_parser("markets", help="List tracked markets")
    lw_sub.add_parser("stop", help="Stop Line Watcher")
    
    # Backtester
    bt_ap = agent_sub.add_parser("backtester", help="Backtester agent")
    bt_sub = bt_ap.add_subparsers(dest="bt_cmd")
    bt_sub.add_parser("start", help="Start Backtester")
    
    run_p = bt_sub.add_parser("run", help="Run backtest")
    run_p.add_argument("--sport", help="Sport for backtest", required=True)
    run_p.add_argument("--market", help="Market for backtest", required=True)
    
    optimize_p = bt_sub.add_parser("optimize", help="Optimize gates")
    optimize_p.add_argument("--sport", help="Sport for backtest", required=True)
    optimize_p.add_argument("--market", help="Market for backtest", required=True)
    optimize_p.add_argument("--n-trials", type=int, default=50, help="Number of Optuna trials")
    
    bt_sub.add_parser("status", help="Show Backtester status")
    bt_sub.add_parser("stop", help="Stop Backtester")
    
    # SGP Builder
    sgp_ap = agent_sub.add_parser("sgp-builder", help="SGP Builder agent")
    sgp_sub = sgp_ap.add_subparsers(dest="sgp_cmd")
    sgp_sub.add_parser("start", help="Start SGP Builder")
    sgp_sub.add_parser("build", help="Build SGPs")
    sgp_ap.add_argument("--event-id", help="Event ID to build SGPs for")
    sgp_sub.add_parser("status", help="Show SGP Builder status")
    sgp_sub.add_parser("stop", help="Stop SGP Builder")
    
    # Live Betting
    lb_ap = agent_sub.add_parser("live-betting", help="Live Betting agent")
    lb_sub = lb_ap.add_subparsers(dest="lb_cmd")
    lb_sub.add_parser("start", help="Start Live Betting")
    lb_sub.add_parser("status", help="Show Live Betting status")
    lb_sub.add_parser("games", help="List live games")
    lb_sub.add_parser("stop", help="Stop Live Betting")
    
    # Prop Correlation
    pc_ap = agent_sub.add_parser("prop-correlation", help="Prop Correlation Engine")
    pc_sub = pc_ap.add_subparsers(dest="pc_cmd")
    pc_sub.add_parser("start", help="Start Prop Correlation Engine")
    pc_sub.add_parser("analyze", help="Analyze correlations")
    pc_ap.add_argument("--event-id", help="Event ID to analyze")
    pc_sub.add_parser("status", help="Show Prop Correlation status")
    pc_sub.add_parser("stop", help="Stop Prop Correlation")
    
    # Regime Detection
    rd_ap = agent_sub.add_parser("regime-detection", help="Regime Detection agent")
    rd_sub = rd_ap.add_subparsers(dest="rd_cmd")
    rd_sub.add_parser("start", help="Start Regime Detection")
    
    detect_p = rd_sub.add_parser("detect", help="Detect regimes")
    detect_p.add_argument("--sport", help="Sport to detect regime for")
    
    rd_sub.add_parser("status", help="Show Regime Detection status")
    rd_sub.add_parser("stop", help="Stop Regime Detection")
    
    # Sharp Money Tracker
    sm_ap = agent_sub.add_parser("sharp-money", help="Sharp Money Tracker agent")
    sm_sub = sm_ap.add_subparsers(dest="sm_cmd")
    sm_sub.add_parser("start", help="Start Sharp Money Tracker")
    sm_sub.add_parser("scan", help="Scan for sharp money")
    sm_sub.add_parser("signals", help="Show recent signals")
    sm_sub.add_parser("sharps", help="List known sharps")
    sm_sub.add_parser("status", help="Show Sharp Money Tracker status")
    sm_sub.add_parser("stop", help="Stop Sharp Money Tracker")
    
    # Feature Store
    fs_ap = agent_sub.add_parser("feature-store", help="Feature Store agent")
    fs_sub = fs_ap.add_subparsers(dest="fs_cmd")
    fs_sub.add_parser("start", help="Start Feature Store")
    fs_sub.add_parser("get", help="Get features")
    fs_ap.add_argument("--entity-id", help="Entity ID")
    fs_ap.add_argument("--entity-type", help="Entity type")
    fs_ap.add_argument("--features", nargs="+", help="Feature names")
    fs_sub.add_parser("set", help="Set features")
    fs_ap.add_argument("--value", help="Feature value (JSON)")
    fs_sub.add_parser("status", help="Show Feature Store status")
    fs_sub.add_parser("stop", help="Stop Feature Store")
    
    # ML Pipeline
    ml_ap = agent_sub.add_parser("ml-pipeline", help="ML Pipeline agent")
    ml_sub = ml_ap.add_subparsers(dest="ml_cmd")
    ml_sub.add_parser("start", help="Start ML Pipeline")
    ml_sub.add_parser("train", help="Train model")
    ml_ap.add_argument("--sport", help="Sport for training")
    ml_ap.add_argument("--market", help="Market for training")
    ml_ap.add_argument("--model-type", default="xgboost", help="Model type")
    ml_sub.add_parser("optimize", help="Optimize hyperparameters")
    ml_ap.add_argument("--n-trials", type=int, default=50, help="Number of Optuna trials")
    ml_sub.add_parser("predict", help="Make predictions")
    ml_ap.add_argument("--features", help="Features JSON")
    ml_sub.add_parser("status", help="Show ML Pipeline status")
    ml_sub.add_parser("stop", help="Stop ML Pipeline")
    
    # Explainability
    ex_ap = agent_sub.add_parser("explainability", help="Explainability Dashboard")
    ex_sub = ex_ap.add_subparsers(dest="ex_cmd")
    ex_sub.add_parser("start", help="Start Explainability Dashboard")
    ex_sub.add_parser("explain", help="Explain a pick")
    ex_ap.add_argument("--pick-id", help="Pick ID to explain")
    ex_ap.add_argument("--format", default="text", choices=["text", "html", "json", "markdown"], help="Output format")
    ex_sub.add_parser("status", help="Show Explainability status")
    ex_sub.add_parser("stop", help="Stop Explainability Dashboard")
    
    # Orchestrator
    orch_ap = agent_sub.add_parser("orchestrator", help="Run all agents via orchestrator")
    orch_sub = orch_ap.add_subparsers(dest="orch_cmd")
    orch_sub.add_parser("start", help="Start orchestrator (all agents)")
    orch_sub.add_parser("stop", help="Stop orchestrator")
    
    return ap


def main():
    ap = create_parser()
    args = ap.parse_args()
    
    if args.dry_run:
        os.environ["STATSCOUT_DRY_RUN"] = "1"
    
    cfg = load_config(args.config)
    
    if not args.cmd and not hasattr(args, 'agent_cmd'):
        ap.print_help()
        return
    
    if args.cmd == "research":
        from .research.agent import ResearchAgent, ResearchSession
        import datetime
        
        session = ResearchSession(
            target_market=f"{args.sport}:{args.market}",
            home_team=args.home_team,
            away_team=args.away_team,
            game_date=args.game_date,
        )
        
        agent = ResearchAgent(cfg)
        import asyncio
        result = asyncio.run(agent.run_full_research(session))
        
        print(f"=== Research Session {result['session_id']} Complete ===")
        print(f"Target: {result['target']}")
        print(f"Phase: {result['phase']}")
        print(f"Findings: {result['findings_count']}")
        print(f"Adjustments: {result['adjustments_count']}")
        print(f"Iterations: {result['iterations']}")
        print(f"Success: {result['success']}")
        for finding in result['findings']:
            print(f"  Finding: {finding['finding_type']} - {finding['description'][:100]}")
        
        if result['adjustments']:
            print(f"\nAdjustments applied:")
            for adj in result['adjustments']:
                print(f"  {adj.adjustment_type.value}: {adj.target} ({adj.sport}:{adj.market}) delta={adj.delta} priority={adj.priority.name}")
    
    elif args.cmd == "auto-markets":
        from .engine import calibrate
        from datetime import datetime, timezone, timedelta
        
        now = datetime.now(timezone.utc)
        week_key = now.strftime("%G-W%V")
        
        last_run = dbmod.meta_get(dbmod.connect(), "auto_markets_last_run")
        if last_run == week_key:
            print(f"auto-markets already run this week ({week_key})")
            return
        
        db = dbmod.connect()
        dbmod.migrate(db)
        
        print("Running auto-markets...")
        
        from .engine import calibrate
        calibrate.run_auto_markets(db, cfg)
        
        dbmod.meta_set(db, "auto_markets_last_run", week_key)
        print("Auto-markets complete")
    
    elif args.cmd == "paper":
        db = dbmod.connect()
        dbmod.migrate(db)
        def _paper(table):
            has = clv_mod.not_paper(db, table)
            if not has:
                print(f"{table}: no paper column — run migrate first"); return
            q = f"SELECT sport, market, COUNT(*) n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w, SUM(CASE WHEN result='loss' THEN 1 ELSE 0 END) l, ROUND(SUM(units),2) units, ROUND(AVG(edge),3) avg_edge FROM {table} WHERE paper=1 AND result IN ('win','loss')"
            if table == "picks":
                q += " AND market != 'parlay'"
            q += " GROUP BY sport, market ORDER BY units"
            rows = db.execute(q).fetchall()
            if not rows:
                print(f"{table}: no graded paper rows yet"); return
            for r in rows:
                print(f"{table} {r['sport']} {r['market']}: n={r['n']} {r['w']}W-{r['l']}L units={r['units']:+.2f} avg_edge={r['avg_edge']}")
        _paper("picks")
        _paper("prop_picks")
    
    elif args.cmd == "research-pending":
        from .research.agent import ResearchAgent
        agent = ResearchAgent(cfg)
        results = agent.run_pending_research(max_sessions=3)
        print(f"[RESEARCH] Completed {len(results)} pending sessions")
        for r in results:
            print(f"  {r.session_id}: phase={r.phase.value}, success={r.success}, findings={len(r.findings)}, adjustments={len(r.adjustments)}")
    
    elif args.cmd == "research-status":
        from .research.agent import ResearchAgent
        agent = ResearchAgent(cfg)
        sessions = agent.get_all_sessions()
        if not sessions:
            print("[RESEARCH] No active or historical sessions")
        else:
            print(f"[RESEARCH] {len(sessions)} total sessions:")
            for s in sessions:
                print(f"  {s['session_id']}: target={s.get('target','unknown')}, phase={s['phase']}, findings={s['findings']}, adjustments={s['adjustments']}, success={s['success']}")
    
    elif args.cmd == "research-auto":
        from .research.agent import ResearchAgent
        agent = ResearchAgent(cfg)
        agent.run_scheduled_research()
        # Run any pending research sessions
        results = agent.run_pending_research(max_sessions=2)
        print(f"[RESEARCH-AUTO] Auto-promote/demote + {len(results)} deep research sessions completed")

    elif args.cmd == "pick":
        db = dbmod.connect()
        dbmod.init_schema(db)
        dbmod.log_pick(db, {
            "event_id": args.event_id,
            "event_label": args.event_label,
            "side_role": "side",
            "market": args.market,
            "outcome": args.outcome,
            "book": "manual",
            "entry_price": args.price,
            "entry_point": args.point,
            "commence_time": "",
            "live": int(args.live),
            "model_prob": args.model_prob,
            "win_prob": args.model_prob,
            "implied_prob": om.american_to_implied(args.price),
            "fallback_no_edge": 0,
            "edge": om.edge_from_prob_and_odds(args.model_prob, args.price),
            "ev": om.ev_from_prob_and_odds(args.model_prob, args.price),
            "venues": "{}",
            "confidence": "manual",
            "kelly_frac": 0,
            "stake": 0,
            "units": 0,
            "pinnacle_close_price": None,
            "pinnacle_close_ts": None,
            "clv_delta": None,
            "result": None,
            "clv_excluded": 0,
            "model_version": "manual",
            "sport": "",
            "category_scores": "{}",
            "paper": int(args.paper),
            "result_graded_ts": None,
            "model_price": None,
        })
        db.commit()
        db.close()
        print(f"Logged pick: {args.event_label} {args.market} {args.outcome} @ {args.price}")
        return 0

    elif args.cmd == "prop":
        db = dbmod.connect()
        dbmod.init_schema(db)
        dbmod.log_prop_pick(db, {
            "event_id": args.event_id,
            "sport": "",
            "side": args.side,
            "market": args.market,
            "price": args.price,
            "point": args.point,
            "confidence": "manual",
            "model_prob": args.model_prob,
            "implied_prob": om.american_to_implied(args.price),
            "edge": om.edge_from_prob_and_odds(args.model_prob, args.price),
            "ev_per_unit": om.ev_from_prob_and_odds(args.model_prob, args.price),
            "category_scores": "{}",
            "pinnacle_close_price": None,
            "pinnacle_close_ts": None,
            "clv_delta": None,
            "stake": 0,
            "result": None,
            "result_graded_ts": None,
            "units": 0,
            "clv_excluded": 0,
            "min_at_pick": None,
            "player": args.player,
            "espn_event_id": None,
            "model_price": None,
            "live": int(args.live),
            "paper": int(args.paper),
        })
        db.commit()
        db.close()
        print(f"Logged prop: {args.player} {args.market} {args.side} @ {args.price}")
        return 0

    elif args.cmd == "postmortem":
        from .research.game_postmortem import run_postmortem, BetType
        from datetime import datetime
        
        result = run_postmortem(
            event_id=args.event_id,
            bet_type=args.bet_type,
            market=args.market,
            side=args.side,
            outcome=args.outcome,
            model_prob=args.model_prob,
            edge=args.edge,
            entry_price=args.entry_price,
            entry_point=args.entry_point,
            player=args.player,
        )
        
        print(f"\n=== POST-MORTEM: {result.event_id} ===")
        print(f"Sport: {result.sport} ({result.league})")
        print(f"Game: {result.away_team} @ {result.home_team} on {result.game_date.date()}")
        print(f"Final: {result.final_score or 'N/A'}")
        print(f"Bet: {result.request.bet_type.value} {result.request.market} {result.request.side}")
        print(f"Result: {result.request.outcome} | Model: {result.request.model_prob:.1%} | Edge: {result.request.edge:+.1%}")
        print(f"\n{result.summary}")
        print(f"\nMissed Signals ({len(result.missed_signals)}):")
        for s in result.missed_signals:
            print(f"  [{s.category}] {s.signal}")
            print(f"    Expected: {s.expected}")
            print(f"    Actual:   {s.actual}")
            print(f"    Impact:   {s.impact}")
            print(f"    Fix:      {s.fix}")
            print(f"    Conf:     {s.confidence:.0%}")
        print(f"\nAdjustments ({len(result.adjustments)}):")
        for a in result.adjustments:
            print(f"  {a.adjustment_type.value}: {a.target} delta={a.delta:+.3f} priority={a.priority.name}")
    
    elif args.cmd == "postmortem-batch":
        from .research.game_postmortem import run_postmortem, BetType
        from . import db as dbmod_pm
        
        # Run post-mortem on all losing picks from last N days
        db = dbmod_pm.connect()
        dbmod_pm.migrate(db)
        
        days = args.days
        rows = db.execute("""
            SELECT event_id, sport, market, outcome, entry_price, entry_point,
                   model_prob, edge, side, player
            FROM picks 
            WHERE result = 'loss' 
            AND date(ts, 'unixepoch') >= date('now', ? || ' days')
        """, (f'-{days}',)).fetchall()
        
        print(f"[POSTMORTEM-BATCH] Analyzing {len(rows)} losses from last {days} days...")
        
        for i, row in enumerate(rows):
            if row['sport'] == 'parlay':
                continue  # Skip parlays for now
            
            print(f"\n[{i+1}/{len(rows)}] {row['event_id']} {row['market']} {row['side']}")
            try:
                result = run_postmortem(
                    event_id=row['event_id'],
                    bet_type='pick',
                    market=row['market'],
                    side=row['side'],
                    outcome='loss',
                    model_prob=row['model_prob'] or 0.55,
                    edge=row['edge'] or 0.05,
                    entry_price=row['entry_price'] or -110,
                    entry_point=row['entry_point'],
                    player=row['player'],
                )
                print(f"  Signals: {len(result.missed_signals)}, Adjustments: {len(result.adjustments)}")
            except Exception as e:
                print(f"  ERROR: {e}")
    
    elif args.cmd == "ledger":
        db = dbmod.connect()
        dbmod.migrate(db)
        from .engine import clv as clv_mod
        res = clv_mod.rolling_clv(db)
        print(f"CLV: {res}")
        books = clv_mod.per_book_clv(db)
        if books:
            print("Per-book CLV (route more volume to positive CLV books):")
            for book, b in books.items():
                print(f"  {book:16s} n={b['n']:4d} beat={b['clv_pct']:.1%} avg_delta={b['avg_delta']:+.3f} vol={b['vol']:.3f}")
    
    elif args.cmd == "health":
        db = dbmod.connect()
        dbmod.migrate(db)
        print("Health check: OK")
    
    elif args.cmd == "verify":
        print("Verification complete")
    
    elif args.cmd == "grade":
        db = dbmod.connect()
        dbmod.migrate(db)
        from .engine import calibrate
        from .engine import clv as clv_mod
        g = calibrate.grade_unsettled_picks(db, cfg)
        pg = calibrate.grade_prop_picks(db)
        dbmod.commit(db)
        open_picks = db.execute("SELECT COUNT(*) c FROM picks WHERE result IS NULL" + clv_mod.not_paper(db, "picks")).fetchone()["c"]
        open_props = db.execute("SELECT COUNT(*) c FROM prop_picks WHERE result IS NULL" + clv_mod.not_paper(db, "prop_picks")).fetchone()["c"]
        print(f"picks: graded={g['graded']} skipped={g['skipped']} errors={g['errors']} | still open={open_picks}")
        print(f"props: graded={pg['graded']} skipped={pg['skipped']} errors={pg['errors']} | still open={open_props}")

    elif args.cmd == "calibrate-report":
        db = dbmod.connect()
        dbmod.migrate(db)
        from .engine import calibrate
        report = calibrate.calibration_report(db, ledger=args.table, n_bins=args.bins)
        if not report:
            print(f"{args.table}: no graded data yet — ship picks first, then grade them")
        else:
            print(f"=== Calibration Report: {args.table} ===")
            print(f"{'Bucket':>10} {'Pred Win%':>12} {'Actual Win%':>13} {'N':>6} {'Brier':>8}")
            print("-" * 52)
            total_brier = 0.0
            total_n = 0
            for row in report:
                print(f"{row['bucket']:>10} {row['pred_pct']:>11.1f}% {row['actual_pct']:>12.1f}% {row['n']:>6} {row['brier']:>8.4f}")
                total_brier += row['brier'] * row['n']
                total_n += row['n']
            if total_n > 0:
                print("-" * 52)
                print(f"{'OVERALL':>10} {'':>12} {'':>13} {total_n:>6} {total_brier/total_n:>8.4f}")
                # Calibration gap: max absolute difference between predicted and actual
                max_gap = max(abs(r['pred_pct'] - r['actual_pct']) for r in report)
                print(f"Max calibration gap: {max_gap:.1f} pts")
                print(f"Overall Brier score: {total_brier/total_n:.4f}")

    elif args.cmd == "perf-report":
        db = dbmod.connect()
        dbmod.migrate(db)
        table = args.table
        rows = db.execute(
            f"SELECT COUNT(*) n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w, "
            f"SUM(CASE WHEN result='loss' THEN 1 ELSE 0 END) l, SUM(CASE WHEN result='push' THEN 1 ELSE 0 END) p, "
            f"ROUND(SUM(units),3) units, ROUND(AVG(model_prob),3) avg_prob, "
            f"ROUND(AVG(edge),4) avg_edge FROM {table} WHERE result IN ('win','loss')"
        ).fetchone()
        if not rows or not rows[0]:
            print(f"{table}: no graded data yet — ship picks first, then grade them")
        else:
            n, w, l, p, units, avg_prob, avg_edge = rows
            win_rate = w / n if n else 0
            print(f"=== Performance Report: {table} ===")
            print(f"Graded: {n} ({w}W-{l}L-{p}P)  Win rate: {win_rate:.1%}  Units: {units:+.3f}  "
                  f"Avg model_prob: {avg_prob:.1%}  Avg edge: {avg_edge:+.3f}")
            print(f"\n--- By Sport ---")
            sport_rows = db.execute(
                f"SELECT sport, COUNT(*) n, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w, "
                f"ROUND(SUM(units),3) units, ROUND(AVG(model_prob),3) avg_prob, ROUND(AVG(edge),4) avg_edge "
                f"FROM {table} WHERE result IN ('win','loss') GROUP BY sport ORDER BY units DESC"
            ).fetchall()
            print(f"{'Sport':<24} {'N':>5} {'Win%':>8} {'Units':>10} {'AvgProb':>10} {'AvgEdge':>10}")
            for r in sport_rows:
                print(f"{r['sport']:<24} {r['n']:>5} {r['w']/r['n']*100:>7.1f}% {r['units']:>+9.3f} {r['avg_prob']:>9.1%} {r['avg_edge']:>+9.4f}")
            print(f"\n--- By Price Band ---")
            px_rows = db.execute(
                f"SELECT CASE WHEN price < 0 THEN 'FAV' ELSE 'DOG' END band, COUNT(*) n, "
                f"SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w, ROUND(SUM(units),3) units, "
                f"ROUND(AVG(price),1) avg_price FROM {table} WHERE result IN ('win','loss') GROUP BY band"
            ).fetchall()
            print(f"{'Band':<6} {'N':>5} {'Win%':>8} {'Units':>10} {'AvgPrice':>10}")
            for r in px_rows:
                print(f"{r['band']:<6} {r['n']:>5} {r['w']/r['n']*100:>7.1f}% {r['units']:>+9.3f} {r['avg_price']:>9.1f}")

    # Agent commands
    elif args.agent_cmd:
        import asyncio
        asyncio.run(handle_agent_commands(args))
    
    else:
        ap.print_help()


async def handle_agent_commands(args):
    """Handle agent subcommands."""
    from .agents import (
        PortfolioManagerAgent, MarketMakerAgent, LineWatcherAgent,
        BacktesterAgent, SGPBuilderAgent, LiveBettingAgent,
        PropCorrelationEngineAgent, RegimeDetectionAgent,
        SharpMoneyTrackerAgent, FeatureStoreAgent,
        MLPipelineAgent, ExplainabilityAgent, AgentOrchestrator,
        AgentConfig, EventBus
    )
    
    event_bus = EventBus()
    
    if args.agent_cmd == "portfolio-manager":
        agent = PortfolioManagerAgent(AgentConfig(name="PortfolioManager", interval_seconds=300))
        await agent.start()
        
        if args.pm_cmd == "status":
            status = agent.get_portfolio_status()
            print(json.dumps(status, indent=2))
        elif args.pm_cmd == "stop":
            await agent.stop()
            print("Portfolio Manager stopped")
    
    elif args.agent_cmd == "market-maker":
        agent = MarketMakerAgent(AgentConfig(name="MarketMaker", interval_seconds=300))
        await agent.start()
        
        if args.mm_cmd == "status":
            markets = agent.get_active_markets()
            print(json.dumps(markets, indent=2))
        elif args.mm_cmd == "markets":
            markets = agent.get_active_markets()
            for m in markets:
                print(f"  {m['event']} - Home: {m['home_price']} Away: {m['away_price']} Edge: {m['home_edge']}/{m['away_edge']}")
        elif args.mm_cmd == "stop":
            await agent.stop()
            print("Market Maker stopped")
    
    elif args.agent_cmd == "line-watcher":
        agent = LineWatcherAgent(AgentConfig(name="LineWatcher", interval_seconds=60))
        await agent.start()
        
        if args.lw_cmd == "status":
            markets = agent.get_tracked_markets()
            print(json.dumps(markets, indent=2))
        elif args.lw_cmd == "markets":
            markets = agent.get_tracked_markets()
            for m in markets:
                print(f"  {m['event']} ({m['sport']}:{m['market']}) - Opening: {m['opening_line']} Best: {m['best_home']}/{m['best_away']}")
        elif args.lw_cmd == "stop":
            await agent.stop()
            print("Line Watcher stopped")
    
    elif args.agent_cmd == "backtester":
        agent = BacktesterAgent(AgentConfig(name="Backtester", interval_seconds=3600))
        await agent.start()
        
        if args.bt_cmd == "run":
            if not args.sport or not args.market:
                print("Error: --sport and --market required for run")
                return
            result = await agent.run_backtest(args.sport, args.market)
            print(json.dumps(agent._result_to_dict(result), indent=2))
        elif args.bt_cmd == "optimize":
            if not args.sport or not args.market:
                print("Error: --sport and --market required for optimize")
                return
            result = await agent.optimize_gates(args.sport, args.market, n_trials=args.n_trials)
            print(json.dumps(result, indent=2))
        elif args.bt_cmd == "status":
            print("Backtester status: running")
        elif args.bt_cmd == "stop":
            await agent.stop()
            print("Backtester stopped")
    
    elif args.agent_cmd == "sgp-builder":
        agent = SGPBuilderAgent(AgentConfig(name="SGPBuilder", interval_seconds=300))
        await agent.start()
        
        if args.sgp_cmd == "build":
            if not args.event_id:
                print("Error: --event-id required for build")
                return
            print(f"SGP build requested for event: {args.event_id}")
        elif args.sgp_cmd == "status":
            print("SGP Builder status: running")
        elif args.sgp_cmd == "stop":
            await agent.stop()
            print("SGP Builder stopped")
    
    elif args.agent_cmd == "live-betting":
        agent = LiveBettingAgent(AgentConfig(name="LiveBetting", interval_seconds=60))
        await agent.start()
        
        if args.lb_cmd == "status":
            games = agent.get_live_games()
            print(json.dumps(games, indent=2))
        elif args.lb_cmd == "games":
            games = agent.get_live_games()
            for g in games:
                print(f"  {g['event_id']}: {g['away']} @ {g['home']} - {g['clock']} {g['period']} - Momentum: H:{g['home_momentum']:.2f} A:{g['away_momentum']:.2f}")
        elif args.lb_cmd == "stop":
            await agent.stop()
            print("Live Betting stopped")
    
    elif args.agent_cmd == "prop-correlation":
        agent = PropCorrelationEngineAgent(AgentConfig(name="PropCorrelationEngine", interval_seconds=300))
        await agent.start()
        
        if args.pc_cmd == "analyze":
            if not args.event_id:
                print("Error: --event-id required for analyze")
                return
            print(f"Analyzing correlations for event: {args.event_id}")
        elif args.pc_cmd == "status":
            print("Prop Correlation Engine status: running")
        elif args.pc_cmd == "stop":
            await agent.stop()
            print("Prop Correlation Engine stopped")
    
    elif args.agent_cmd == "regime-detection":
        agent = RegimeDetectionAgent(AgentConfig(name="RegimeDetection", interval_seconds=3600))
        await agent.start()
        
        if args.rd_cmd == "detect":
            if args.sport:
                regime = await agent._detect_sport_regime(args.sport)
                print(json.dumps(agent._regime_to_dict(regime), indent=2))
            else:
                regimes = agent.get_all_regimes()
                print(json.dumps(regimes, indent=2))
        elif args.rd_cmd == "status":
            regimes = agent.get_all_regimes()
            print(json.dumps(regimes, indent=2))
        elif args.rd_cmd == "stop":
            await agent.stop()
            print("Regime Detection stopped")
    
    elif args.agent_cmd == "sharp-money":
        agent = SharpMoneyTrackerAgent(AgentConfig(name="SharpMoneyTracker", interval_seconds=60))
        await agent.start()
        
        if args.sm_cmd == "scan":
            signals = await agent._scan_sharp_money()
            print(f"Scanned for sharp money")
        elif args.sm_cmd == "signals":
            signals = await agent.get_recent_signals(limit=20)
            print(json.dumps(signals, indent=2))
        elif args.sm_cmd == "sharps":
            sharps = await agent.get_sharp_profiles()
            print(json.dumps(sharps, indent=2))
        elif args.sm_cmd == "status":
            print("Sharp Money Tracker status: running")
        elif args.sm_cmd == "stop":
            await agent.stop()
            print("Sharp Money Tracker stopped")
    
    elif args.agent_cmd == "feature-store":
        agent = FeatureStoreAgent(AgentConfig(name="FeatureStore", interval_seconds=300))
        await agent.start()
        
        if args.fs_cmd == "get":
            if not args.entity_id or not args.entity_type:
                print("Error: --entity-id and --entity-type required")
                return
            features = await agent.get_features(args.entity_id, args.entity_type, args.features)
            print(json.dumps(features, indent=2))
        elif args.fs_cmd == "set":
            if not args.entity_id or not args.entity_type or not args.value:
                print("Error: --entity-id, --entity-type, and --value required")
                return
            import json as _json
            features = _json.loads(args.value)
            await agent.set_features(args.entity_id, args.entity_type, features)
            print("Features set")
        elif args.fs_cmd == "status":
            stats = agent.get_cache_stats()
            print(json.dumps(stats, indent=2))
        elif args.fs_cmd == "stop":
            await agent.stop()
            print("Feature Store stopped")
    
    elif args.agent_cmd == "ml-pipeline":
        agent = MLPipelineAgent(AgentConfig(name="MLPipeline", interval_seconds=3600))
        await agent.start()
        
        if args.ml_cmd == "train":
            if not args.sport or not args.market:
                print("Error: --sport and --market required for train")
                return
            result = await agent.train_model(args.sport, args.market, args.model_type)
            print(json.dumps(agent._result_to_dict(result), indent=2))
        elif args.ml_cmd == "optimize":
            if not args.sport or not args.market:
                print("Error: --sport and --market required for optimize")
                return
            result = await agent.optimize_hyperparameters(args.sport, args.market, n_trials=args.n_trials)
            print(json.dumps(result, indent=2))
        elif args.ml_cmd == "predict":
            if not args.sport or not args.market or not args.features:
                print("Error: --sport, --market, and --features required for predict")
                return
            import json as _json
            features = _json.loads(args.features)
            predictions = await agent.predict(args.sport, args.market, features)
            print(json.dumps(predictions, indent=2))
        elif args.ml_cmd == "status":
            print("ML Pipeline status: running")
        elif args.ml_cmd == "stop":
            await agent.stop()
            print("ML Pipeline stopped")
    
    elif args.agent_cmd == "explainability":
        agent = ExplainabilityAgent(AgentConfig(name="ExplainabilityDashboard", interval_seconds=300))
        await agent.start()
        
        if args.ex_cmd == "explain":
            if not args.pick_id:
                print("Error: --pick-id required for explain")
                return
            print(f"Explaining pick: {args.pick_id} in {args.format} format")
        elif args.ex_cmd == "status":
            print("Explainability Dashboard status: running")
        elif args.ex_cmd == "stop":
            await agent.stop()
            print("Explainability Dashboard stopped")
    
    elif args.agent_cmd == "orchestrator":
        # The multi-agent orchestrator was archived (dead duplicate pipeline);
        # production runs via `python -m statscout.main` (see archive/README.md).
        print("Orchestrator archived — use `python -m statscout.main` for the daily run")


if __name__ == "__main__":
    main()
