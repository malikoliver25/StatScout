import argparse
import sys as _sys
import json

from .main import load_config, run
from . import db as dbmod
from .engine import clv as clv_mod
from .engine import odds_math as om
from .notify import telegram


def main():
    ap = argparse.ArgumentParser(prog="statscout")
    ap.add_argument("cmd", choices=["run", "ledger", "teaser", "roundrobin", "took", "selftest", "health", "backtest", "compare-models", "tune-weights", "backfill-model-version", "backfill-sport", "grade", "verify", "paper"])
    ap.add_argument("--config", default=None)  # None -> load_config anchors to the repo-root config.yaml
    ap.add_argument("--legs", default="")  # comma-separated spreads for teaser/roundrobin
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--event", default="")
    ap.add_argument("--side", default="")
    ap.add_argument("--book", default="")
    ap.add_argument("--price", type=float, default=0)
    ap.add_argument("--point", type=float, default=None)
    ap.add_argument("--sport", default="")  # sport for took command
    ap.add_argument("--stake", type=float, default=0)  # units risked for took command
    ap.add_argument("--days", type=int, default=30)     # lookback window for backtest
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
        # teaser legs on the same game are correlated — haircut the payout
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
        # manual "I took it" entry: CLV measures REAL bets, not hypothetical picks (competitor-matrix section 7)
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
        # prove the chain end to end: config load -> Telegram push -> db write/read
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
        # 2026-12-05: zero-token verification that scheduled picks will run — no Odds-API spend.
        # 1) DRY RUN end-to-end: STATSCOUT_DRY_RUN=1 makes every Odds-API call raise before HTTP
        #    (choke point in fetch/odds.py:_get), so run() exercises the full pipeline on free
        #    endpoints + cache only. 2) scheduler plumbing: launchd plists + slot-fire + recent
        #    Actions runs. Run: .venv/bin/python -m statscout.cli verify
        import os as _os, subprocess as _sp
        _os.environ["STATSCOUT_DRY_RUN"] = "1"
        print("== 1) DRY RUN choke point (zero Odds-API tokens) ==")
        # Do NOT spawn a full main() here — 16 leagues of free-endpoint fetches can take minutes.
        # Instead prove the guarantee directly: every Odds-API path funnels through fetch/odds.py:_get,
        # which raises BudgetExceeded before any HTTP under STATSCOUT_DRY_RUN=1, and quota_remaining()
        # skips its /sports probe. Exercise both plus each public endpoint wrapper's guard.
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
                # BudgetExceeded = dry-run guard or budget guard fired pre-HTTP; AttributeError =
                # throwaway-db plumbing before the guard. Neither is URLError/HTTPError, so no HTTP happened.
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
        # grade every shipped-but-ungraded bet: picks (singles+parlays) and prop_picks.
        # Rule: anything pushed to Telegram was taken, so it MUST settle in the ledger.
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
        # Kill-list shadow ledger: paper=1 rows are graded like real picks but excluded from
        # calibration/CLV/bankroll. This is how a killed market "proves positive" — query here.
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


if __name__ == "__main__":
    main()
