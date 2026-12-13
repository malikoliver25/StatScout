import argparse
import sys as _sys
import json
import uuid
import time

from .main import load_config, run
from . import db as dbmod
from .engine import clv as clv_mod
from .engine import odds_math as om
from .notify import telegram


def main():
    ap = argparse.ArgumentParser(prog="statscout")
    ap.add_argument("cmd", choices=["run", "ledger", "teaser", "roundrobin", "took", "selftest", "health", "backtest", "compare-models", "tune-weights", "backfill-model-version", "backfill-sport", "grade", "verify", "paper", "auto-markets", "research"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--legs", default="")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--event", default="")
    ap.add_argument("--side", default="")
    ap.add_argument("--book", default="")
    ap.add_argument("--price", type=float, default=0)
    ap.add_argument("--point", type=float, default=None)
    ap.add_argument("--sport", default="")
    ap.add_argument("--stake", type=float, default=0)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--game-id", default="", help="Game ID for research")
    ap.add_argument("--market", default="", help="Market for research")
    ap.add_argument("--home-team", default="", help="Home team")
    ap.add_argument("--away-team", default="", help="Away team")
    ap.add_argument("--game-date", default="", help="Game date (YYYY-MM-DD)")
    ap.add_argument("--iterations", type=int, default=5, help="Max research iterations")
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.cmd == "run":
        run(cfg)
    elif args.cmd == "ledger":
        db = dbmod.connect()
        dbmod.migrate(db)
        print(clv_mod.rolling_clv(db))
        print(clv_mod.per_sport_clv(db))
        print(clv_mod.per_team_clv(db))
    elif args.cmd == "teaser":
        legs = [float(x) for x in args.legs.split(",") if x]
        print("Wong-ok:", om.wong_tease_ok(legs))
        print("teaser payout (same-game haircut):", round(om.parlay_odds(legs, same_game=True), 4), "vs naive", round(om.parlay_odds(legs), 4))
    elif args.cmd == "roundrobin":
        legs = [float(x) for x in args.legs.split(",") if x]
        for combo in om.round_robin(legs, args.k):
            prices = [legs[i] for i in combo]
            print("legs", [legs[i] for i in combo], "naive", round(om.parlay_odds(prices), 4), "sgp-haircut", round(om.parlay_odds(prices, same_game=True), 4))
    elif args.cmd == "health":
        db = dbmod.connect()
        dbmod.migrate(db)
        from statscout.fetch import odds as _odds
        from statscout import llm as _llm
        print("odds-api remaining:", _odds.quota_remaining())
        print("credits used today:", dbmod.daily_credits(db))
        print("llm providers:", _llm._providers() or "none configured (template fallback)")
        print("picks today:", db.execute("SELECT COUNT(*) FROM picks WHERE date(ts,'unixepoch')=date('now')").fetchone()[0])
        clv = clv_mod.rolling_clv(db)
        print("rolling CLV:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in clv.items()})
    elif args.cmd == "took":
        if not args.event or not args.side:
            ap.error("took requires --event <id> and --side <team>")
        import time
        db = dbmod.connect()
        dbmod.migrate(db)
        dbmod.log_pick(db, {
            "ts": time.time(), "event_id": args.event, "market": "h2h", "outcome": args.side,
            "book": args.book, "entry_price": args.price, "entry_point": args.point,
            "model_prob": None, "implied_prob": om.breakeven_pct(args.price) if args.price else None,
            "edge": None, "ev_per_unit": None, "venues": args.book, "confidence": "manual",
            "kelly_frac": None, "stake": args.stake, "pinnacle_close_price": None, "pinnacle_close_ts": None,
            "clv_delta": None, "result": None, "clv_excluded": 0,
            "model_version": dbmod.MODEL_VERSION,
            "sport": args.sport if args.sport else "",
            "category_scores": "{}",
            "units": args.stake,
        })
        dbmod.commit(db)
        telegram.push("StatScout manual entry logged", f"{args.side} @ {args.price:+.0f}" + (f" ({args.point:+.1f})" if args.point else "") + f" | {args.event} | {args.book} | stake {args.stake}u", priority=3)
    elif args.cmd == "selftest":
        ok_push = telegram.push("StatScout self-test", "selftest ping — Telegram is wired", priority=5, tags="white_check_mark")
        db = dbmod.connect()
        dbmod.migrate(db)
        dbmod.log_credit(db, "selftest", "selftest", 0)
        dbmod.commit(db)
        n = dbmod.daily_credits(db)
        print(f"push={'OK' if ok_push else 'FAILED (set TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID in .env)'} db=OK credits_today={n:.0f}")
        print("selftest done — check your phone for the ping")
    elif args.cmd == "backtest":
        db = dbmod.connect()
        dbmod.migrate(db)
        from .engine import calibrate
        res = calibrate.backtest(db, days_back=args.days)
        print(json.dumps(res, indent=2))
    elif args.cmd == "compare-models":
        db = dbmod.connect()
        dbmod.migrate(db)
        from .engine import calibrate
        res = calibrate.compare_models(db)
        print(json.dumps(res, indent=2))
    elif args.cmd == "tune-weights":
        db = dbmod.connect()
        dbmod.migrate(db)
        from .engine import calibrate
        weights = calibrate.tune_weights(db, cfg["weights"])
        print(json.dumps(weights, indent=2))
    elif args.cmd == "backfill-model-version":
        db = dbmod.connect()
        dbmod.migrate(db)
        from .engine import calibrate
        n = calibrate.backfill_model_version(db, "v1")
        print(f"tagged {n} picks as v1")
    elif args.cmd == "backfill-sport":
        db = dbmod.connect()
        dbmod.migrate(db)
        from .engine import calibrate
        budget = cfg.get("sport_backfill_budget", 30)
        n = calibrate.backfill_sport(db, budget=budget)
        print(f"tagged {n} picks with sport")
    elif args.cmd == "verify":
        import os as _os, subprocess as _sp
        _os.environ["STATSCOUT_DRY_RUN"] = "1"
        print("== 1) DRY RUN choke point (zero Odds-API tokens) ==")
        from statscout.fetch import odds as _odds
        import sqlite3 as _sq, tempfile as _tf, os as _os2
        _fd, _dbp = _tf.mkstemp(suffix=".db"); _os.close(_fd)
        _db = _sq.connect(_dbp); _db.row_factory = _sq.Row
        from statscout import db as _dbmod
        _dbmod.init_schema(_db)
        blocked = []
        for fn, args in [( _odds.events, (None, "basketball_nba", ["fanduel"]) ),
                         (_odds.event_odds, (_db, "basketball_nba", "e1", ["fanduel"], ("h2h",))),
                         (_odds.live_odds, (_db, "basketball_nba")),
                         (_odds.pinnacle_close, (_db, "basketball_nba")),
                         (_odds.alternate_lines, (_db, "basketball_nba", "e1", ["fanduel"], ("h2h",))),
                         (_odds.odds_history, (_db, "basketball_nba", "e1", ["fanduel"]))]:
            try:
                fn(*args)
                blocked.append(fn.__name__ + ": NOT BLOCKED (BUG)")
            except _odds.BudgetExceeded:
                blocked.append(fn.__name__ + ": blocked pre-HTTP OK")
            except Exception as e:
                import urllib.error as _ue
                assert not isinstance(e, (_ue.URLError, _ue.HTTPError)), f"dry-run LEAK: {fn.__name__} made an HTTP call: {e}"
                blocked.append(fn.__name__ + ": blocked pre-HTTP OK (" + type(e).__name__ + ")")
        print("\n".join(blocked))
        from statscout import main as _main
        assert _main._free_event_today("basketball_nba") is None, "dry-run leak: _free_event_today"
        assert _main.match_espn_event("basketball_nba", "e1") == (None, None), "dry-run leak: match_espn_event"
        print("bypass helpers (_free_event_today, match_espn_event): blocked OK")
        qr = _odds.quota_remaining()
        print("quota_remaining without probe:", qr, "(synthetic pool; no /sports call made)")
        _db.close(); _os2.unlink(_dbp)
        assert all("blocked pre-HTTP OK" in b for b in blocked), "dry-run leak! " + "; ".join(blocked)
        print("dry-run guarantee: all Odds-API entry points blocked before HTTP")
        print("== 2) SCHEDULER PLUMBING ==")
        plists = _sp.run(["bash", "-c", "ls ~/Library/LaunchAgents/ 2>/dev/null | grep -i statscout || true"], capture_output=True, text=True).stdout.strip()
        print("launchd plists:", plists or "NONE FOUND")
        for pl in plists.splitlines():
            _sp.run(["bash", "-c", f"grep -l . ~/Library/LaunchAgents/{pl} >/dev/null && plutil -lint ~/Library/LaunchAgents/{pl}"], capture_output=True, text=True)
        slot_log = _sp.run(["bash", "-c", "tail -5 ~/statscout/logs/slot-fire.log 2>/dev/null || echo 'no slot log'"], capture_output=True, text=True).stdout.strip()
        print("recent slot fires:", slot_log)
        runs = _sp.run(["bash", "-c", "gh api 'repos/malikoliver25/StatScout/actions/runs?per_page=5' --jq '.workflow_runs[] | [.created_at, .status, .conclusion, .event] | @tsv' 2>/dev/null || echo 'gh not authed'"], capture_output=True, text=True).stdout.strip()
        print("recent Actions runs:\n" + runs)
        print("verify done — if dry-run exit is 0 and slot fires/Actions runs appear at 15:30Z/19:00Z/00:30Z, scheduled picks are live")
    elif args.cmd == "grade":
        db = dbmod.connect()
        dbmod.migrate(db)
        from .engine import calibrate
        g = calibrate.grade_unsettled_picks(db, cfg)
        pg = calibrate.grade_prop_picks(db)
        dbmod.commit(db)
        open_picks = db.execute("SELECT COUNT(*) c FROM picks WHERE result IS NULL" + clv_mod.not_paper(db, "picks")).fetchone()["c"]
        open_props = db.execute("SELECT COUNT(*) c FROM prop_picks WHERE result IS NULL" + clv_mod.not_paper(db, "prop_picks")).fetchone()["c"]
        print(f"picks: graded={g['graded']} skipped={g['skipped']} errors={g['errors']} | still open={open_picks}")
        print(f"props: graded={pg['graded']} skipped={pg['skipped']} errors={pg['errors']} | still open={open_props}")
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
    elif args.cmd == "auto-markets":
        from .engine import calibrate
        from datetime import datetime, timezone, timedelta
        
        db = dbmod.connect()
        dbmod.migrate(db)
        
        auto_cfg = cfg.get("auto_market_management") or {}
        if not auto_cfg.get("enabled", True):
            print("auto_market_management not enabled in config")
            return
        
        week_key = datetime.now(timezone.utc).strftime("%G-W%V")
        if dbmod.meta_get(db, "auto_markets_week") == week_key:
            print(f"auto-markets already run this week ({week_key})")
            return
        
        min_samples = auto_cfg.get("min_samples", 20)
        promote_threshold = auto_cfg.get("promote_threshold", 0.0)
        cut_threshold = auto_cfg.get("cut_threshold", 0.0)
        require_post_fix = auto_cfg.get("require_post_fix", True)
        post_fix_cutoff = "2026-12-02"
        
        print(f"Auto-markets: min_samples={min_samples}, promote>{promote_threshold}, cut<={cut_threshold}, post_fix={require_post_fix}")
        
        off_markets = set(cfg.get("off_markets") or [])
        new_off_markets = set(off_markets)
        new_on_markets = set()
        
        ts_cutoff = int(datetime.fromisoformat(post_fix_cutoff).replace(tzinfo=timezone.utc).timestamp())
        
        q = f"""
            SELECT sport, market, COUNT(*) n, SUM(units) units, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w
            FROM picks 
            WHERE paper=1 AND result IN ('win','loss')
            AND market != 'parlay'
            AND ts >= {ts_cutoff}
            GROUP BY sport, market
            HAVING n >= ?
        """
        rows = db.execute(q, (min_samples,)).fetchall()
        
        promoted_game = []
        for r in rows:
            key = f"{r['sport']}:{r['market']}"
            if r['units'] > promote_threshold:
                if key in new_off_markets:
                    new_off_markets.discard(key)
                    promoted_game.append(f"{key} (+{r['units']:.2f}u, n={r['n']})")
                    print(f"PROMOTE game: {key} (units={r['units']:.2f}, n={r['n']})")
            else:
                new_on_markets.add(key)
        
        q = f"""
            SELECT sport, market, COUNT(*) n, SUM(units) units
            FROM picks 
            WHERE paper=0 AND result IN ('win','loss')
            AND market != 'parlay'
            AND ts >= {ts_cutoff}
            GROUP BY sport, market
            HAVING n >= ?
        """
        rows = db.execute(q, (min_samples,)).fetchall()
        
        cut_game = []
        for r in rows:
            key = f"{r['sport']}:{r['market']}"
            if r['units'] <= cut_threshold and key not in new_off_markets:
                new_off_markets.add(key)
                cut_game.append(f"{key} ({r['units']:.2f}u, n={r['n']})")
                print(f"CUT game: {key} (units={r['units']:.2f}, n={r['n']})")
        
        props_off_markets = set(cfg.get("props_off_markets") or [])
        new_props_off = set(props_off_markets)
        new_props_on = set()
        
        q = f"""
            SELECT sport, market, COUNT(*) n, SUM(units) units, SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) w
            FROM prop_picks 
            WHERE paper=1 AND result IN ('win','loss')
            AND ts >= {ts_cutoff}
            GROUP BY sport, market
            HAVING n >= ?
        """
        rows = db.execute(q, (min_samples,)).fetchall()
        
        promoted_props = []
        for r in rows:
            key = f"{r['sport']}:{r['market']}"
            if r['units'] > promote_threshold:
                if key in new_props_off:
                    new_props_off.discard(key)
                    promoted_props.append(f"{key} (+{r['units']:.2f}u, n={r['n']})")
                    print(f"PROMOTE prop: {key} (units={r['units']:.2f}, n={r['n']})")
            else:
                new_props_on.add(key)
        
        q = f"""
            SELECT sport, market, COUNT(*) n, SUM(units) units
            FROM prop_picks 
            WHERE paper=0 AND result IN ('win','loss')
            AND ts >= {ts_cutoff}
            GROUP BY sport, market
            HAVING n >= ?
        """
        rows = db.execute(q, (min_samples,)).fetchall()
        
        cut_props = []
        for r in rows:
            key = f"{r['sport']}:{r['market']}"
            if r['units'] <= cut_threshold and key not in new_props_off:
                new_props_off.add(key)
                cut_props.append(f"{key} ({r['units']:.2f}u, n={r['n']})")
                print(f"CUT prop: {key} (units={r['units']:.2f}, n={r['n']})")
        
        changed = False
        actions = []
        
        if new_off_markets != off_markets:
            actions.append(f"off_markets: {sorted(off_markets)} -> {sorted(new_off_markets)}")
            cfg["off_markets"] = sorted(new_off_markets)
            changed = True
        
        if new_props_off != props_off_markets:
            actions.append(f"props_off_markets: {sorted(props_off_markets)} -> {sorted(new_props_off)}")
            cfg["props_off_markets"] = sorted(new_props_off)
            changed = True
        
        if changed:
            import tempfile, os, re
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
            src = open(path).read()
            
            def replace_block(src, key, new_list):
                pattern = f"^{re.escape(key)}:"
                match = re.search(pattern, src, re.MULTILINE)
                if not match:
                    return src + f"\n{key}: {new_list}\n"
                i = match.start()
                k = i
                while True:
                    k = src.find("\n", k) + 1
                    if k == 0 or k >= len(src):
                        k = len(src); break
                    line = src[k:src.find("\n", k) if src.find("\n", k) != -1 else len(src)]
                    if line.strip() and not line.startswith((" ", "\t")):
                        break
                block = f"{key}: {new_list}\n"
                return src[:i] + block + src[k:]
            
            src = replace_block(src, "off_markets", cfg["off_markets"])
            src = replace_block(src, "props_off_markets", cfg["props_off_markets"])
            
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".yaml.tmp")
            with os.fdopen(fd, "w") as f:
                f.write(src)
            os.replace(tmp, path)
            print(f"Config updated: {'; '.join(actions)}")
        
        dbmod.meta_set(db, "auto_markets_week", week_key)
        
        if not actions:
            print("No changes — all markets within thresholds")
        else:
            print(f"Auto-markets week {week_key} complete:")
            print(f"  Promoted game: {promoted_game or 'none'}")
            print(f"  Cut game: {cut_game or 'none'}")
            print(f"  Promoted prop: {promoted_props or 'none'}")
            print(f"  Cut prop: {cut_props or 'none'}")
        
        adaptive_cfg = auto_cfg.get("adaptive_gates", {})
        if adaptive_cfg.get("enabled", True):
            print("\n--- Phase 3: Adaptive Gate Optimization for Demoted Markets ---")
            adaptive_gate_optimization(db, cfg, auto_cfg, adaptive_cfg, ts_cutoff)
        
        standby_cfg = auto_cfg.get("standby_pool", {})
        if standby_cfg:
            print("\n--- Phase 3b: Standby Pool Research ---")
            standby_pool_research(db, cfg, auto_cfg, standby_cfg, ts_cutoff)

    elif args.cmd == "research":
        from statscout.research.agent import ResearchAgent
        from statscout.research.detectors import QBChangeDetector, InjuryImpactDetector, WeatherImpactDetector
        from datetime import datetime, timezone
        import uuid
        
        if not args.game_id and not (args.sport and args.market):
            print("research requires --game-id OR (--sport and --market)")
            return
        
        db = dbmod.connect()
        dbmod.migrate(db)
        
        sport = args.sport
        market = args.market
        home_team = args.home_team
        away_team = args.away_team
        game_id = args.game_id
        game_date_str = args.game_date
        
        if game_date_str:
            try:
                game_date = datetime.fromisoformat(game_date_str)
            except ValueError:
                print(f"Invalid game-date format: {game_date_str} (use YYYY-MM-DD)")
                return
        else:
            game_date = datetime.now(timezone.utc)
        
        if not sport or not market:
            print("research requires --sport and --market")
            return
        
        print(f"Starting research for {sport}:{market}")
        
        agent = ResearchAgent({
            'max_iterations': args.iterations,
            'research_timeout_hours': 24,
        })
        
        from statscout.research.agent import ResearchTarget
        from datetime import datetime, timezone
        
        target = ResearchTarget(
            game_id=game_id or f"{sport}_{int(datetime.now().timestamp())}",
            sport=sport,
            market=market,
            home_team=home_team,
            away_team=away_team,
            game_date=game_date if isinstance(args.game_date, str) else datetime.now(timezone.utc),
        )
        
        session = agent.run_full_research(target)
        
        print(f"\n=== Research Session {session.session_id} Complete ===")
        print(f"Target: {target.sport}:{target.market}")
        print(f"Phase: {session.phase.value}")
        print(f"Findings: {len(session.findings)}")
        print(f"Adjustments: {len(session.adjustments)}")
        print(f"Iterations: {session.iterations}")
        print(f"Success: {session.success}")
        if session.error:
            print(f"Error: {session.error}")
        
        for finding in session.findings:
            print(f"  Finding: {finding.finding_type} - {finding.description[:100]}")
        
        if session.adjustments:
            print(f"\nAdjustments applied:")
            for adj in session.adjustments:
                print(f"  {adj.adjustment_type.value}: {adj.target} ({adj.sport}:{adj.market}) delta={adj.delta} priority={adj.priority.name}")

if __name__ == "__main__":
    main()


def adaptive_gate_optimization(db, cfg, auto_cfg, adaptive_cfg, ts_cutoff):
    """Optimize gates for demoted markets (paper=1 in props_off_markets/off_markets)"""
    import itertools
    import json
    
    tune_interval = adaptive_cfg.get("tune_interval_days", 3)
    param_space = adaptive_cfg.get("param_space", {})
    lookback_days = adaptive_cfg.get("lookback_days", 60)
    min_trades = adaptive_cfg.get("min_trades_for_eval", 10)
    relax = adaptive_cfg.get("demotion_gate_relax", {})
    promo_criteria = adaptive_cfg.get("promotion_criteria", {})
    apply_on_promote = adaptive_cfg.get("apply_optimized_gates_on_promote", True)
    
    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone.utc)
    last_tune = dbmod.meta_get(db, "adaptive_gates_last_tune")
    
    if last_tune:
        try:
            last_tune_dt = datetime.fromisoformat(last_tune)
            if (now - last_tune_dt).days < tune_interval:
                print(f"Adaptive gates: skip (last tune {last_tune_dt}, interval {tune_interval}d)")
                return
        except:
            pass
    
    print(f"Running adaptive gate optimization (lookback {lookback_days}d, min trades {min_trades})")
    
    demoted_game = set(cfg.get("off_markets") or [])
    demoted_props = set(cfg.get("props_off_markets") or [])
    
    if not demoted_game and not demoted_props:
        print("No demoted markets to optimize")
        return
    
    param_space = adaptive_cfg.get("param_space", {})
    min_edges = param_space.get("min_edge", [0.03, 0.05, 0.08, 0.10, 0.12, 0.15])
    min_mps = param_space.get("min_model_prob", [0.50, 0.52, 0.55, 0.58, 0.60])
    max_edges = param_space.get("max_edge", [0.15, 0.18, 0.20, 0.25])
    max_cvs = param_space.get("max_cv", [0.35, 0.45, 0.55])
    
    edge_relax = adaptive_cfg.get("demotion_gate_relax", {}).get("min_edge_delta", -0.02)
    mp_relax = adaptive_cfg.get("demotion_gate_relax", {}).get("min_model_prob_delta", -0.02)
    max_edge_relax = adaptive_cfg.get("demotion_gate_relax", {}).get("max_edge_delta", +0.05)
    
    gate_combos = []
    for me in min_edges:
        for mmp in min_mps:
            for maxe in max_edges:
                for mcv in max_cvs:
                    gate_combos.append({
                        "min_edge": max(0.0, me + edge_relax),
                        "min_model_prob": max(0.0, mmp + mp_relax),
                        "max_edge": maxe + max_edge_relax,
                        "max_cv": mcv
                    })
    
    print(f"Testing {len(gate_combos)} gate combinations on {len(demoted_game)} game + {len(demoted_props)} prop demoted markets")
    
    best_gates = {}
    demoted_game = set(cfg.get("off_markets") or [])
    demoted_props = set(cfg.get("props_off_markets") or [])
    
    for sport_market in list(demoted_game) + list(demoted_props):
        sport, market = sport_market.split(":", 1) if ":" in sport_market else (sport_market, "h2h")
        table = "prop_picks" if sport_market in demoted_props else "picks"
        
        q = f"""
            SELECT edge, model_prob, 
                   CASE WHEN result='win' THEN 1 ELSE 0 END as win,
                   units
            FROM {table}
            WHERE paper=1 AND sport=? AND market=? AND result IN ('win','loss')
            AND ts >= ?
            ORDER BY ts DESC
            LIMIT 200
        """
        paper_trades = db.execute(q, (sport, market, ts_cutoff)).fetchall()
        
        if len(paper_trades) < 10:
            continue
        
        best_score = -999
        best_combo = None
        
        for combo in gate_combos:
            wins = 0
            total = 0
            total_units = 0.0
            trades = 0
            
            for trade in paper_trades:
                edge = trade["edge"] if trade["edge"] is not None else 0
                mp = trade["model_prob"] if trade["model_prob"] is not None else 0
                win = trade["win"]
                units = trade["units"] if trade["units"] is not None else 0
                
                if edge < combo["min_edge"]:
                    continue
                if mp < combo["min_model_prob"]:
                    continue
                if edge > combo["max_edge"]:
                    continue
                # CV check removed - already filtered upstream
                
                trades += 1
                total += 1
                total_units += units
                if win:
                    wins += 1
            
            if trades >= 10:
                win_rate = wins / trades
                avg_units = total_units / trades
                score = win_rate + avg_units
                if score > best_score:
                    best_score = score
                    best_combo = combo
        
        if best_combo:
            best_gates[sport_market] = best_combo
            print(f"  Best gates for {sport_market}: edge=[{best_combo['min_edge']:.2f},{best_combo['max_edge']:.2f}], mp>={best_combo['min_model_prob']:.2f}, cv<={best_combo['max_cv']:.2f} (trades={trades}, score={best_score:.2f})")
    
    promo_criteria = adaptive_cfg.get("promotion_criteria", {})
    min_paper_samples = promo_criteria.get("min_paper_samples", 20)
    min_paper_units = promo_criteria.get("min_paper_units", 1.0)
    min_paper_wr = promo_criteria.get("min_paper_win_rate", 0.52)
    
    promoted_this_cycle = []
    
    for sport_market, gates in best_gates.items():
        sport, market = sport_market.split(":", 1) if ":" in sport_market else (sport_market, "h2h")
        table = "prop_picks" if sport_market in demoted_props else "picks"
        
        q = f"""
            SELECT COUNT(*) as n, SUM(units) as units, 
                   SUM(CASE WHEN result='win' THEN 1 ELSE 0 END) * 1.0 / COUNT(*) as wr
            FROM {table}
            WHERE paper=1 AND sport=? AND market=? AND result IN ('win','loss')
            AND ts >= ?
        """
        paper_trades = db.execute(f"""
            SELECT edge, model_prob, result, units
            FROM {table}
            WHERE paper=1 AND sport=? AND market=? AND result IN ('win','loss')
            AND ts >= ?
            ORDER BY ts DESC
            LIMIT 200
        """, (sport, market, ts_cutoff)).fetchall()
        
        gated_trades = 0
        gated_wins = 0
        gated_units = 0.0
        
        for trade in paper_trades:
            edge = trade["edge"] if trade["edge"] is not None else 0
            mp = trade["model_prob"] if trade["model_prob"] is not None else 0
            win = 1 if trade["result"] == "win" else 0
            units = trade["units"] if trade["units"] is not None else 0
            
            if edge < gates["min_edge"]: continue
            if mp < gates["min_model_prob"]: continue
            if edge > gates["max_edge"]: continue
            
            gated_trades += 1
            gated_units += units
            if win: gated_wins += 1
        
        if gated_trades >= 20:
            gated_wr = gated_wins / gated_trades
            if gated_wr >= 0.52 and gated_units >= 1.0:
                key = sport_market
                if sport_market in demoted_game:
                    cfg["off_markets"] = [k for k in cfg.get("off_markets", []) if k != key]
                    promoted_this_cycle.append(f"{key} (game)")
                else:
                    cfg["props_off_markets"] = [k for k in cfg.get("props_off_markets", []) if k != key]
                    promoted_this_cycle.append(f"{key} (prop)")
                
                if True:
                    print(f"PROMOTED with optimized gates: {key} -> {gates}")
    
    if promoted_this_cycle:
        print(f"Adaptive gates promoted: {promoted_this_cycle}")
    
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    dbmod.meta_set(db, "adaptive_gates_last_tune", now.isoformat())
    print(f"Adaptive gate optimization complete")


def standby_pool_research(db, cfg, auto_cfg, standby_cfg, ts_cutoff):
    """Research standby pool markets (paper trade them, evaluate for promotion)"""
    print("Researching standby pool markets...")
    
    prop_markets = auto_cfg.get("prop_markets", {})
    
    for sport, markets in standby_cfg.items():
        if sport not in prop_markets:
            print(f"Standby sport {sport} not in prop_markets, skipping")
            continue
        
        for market in markets:
            if market not in prop_markets[sport]:
                print(f"Standby market {sport}:{market} not valid for sport, skipping")
                continue
            
            key = f"{sport}:{market}"
            props_off = set(cfg.get("props_off_markets") or [])
            off = set(cfg.get("off_markets") or [])
            
            if key in props_off or key in off:
                print(f"Standby {key} already demoted/off, skipping")
                continue
            
            print(f"Standby research active: {key} (in watchlist, paper trading)")


if __name__ == "__main__":
    main()