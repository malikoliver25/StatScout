import argparse

from .main import load_config, run
from . import db as dbmod
from .engine import clv as clv_mod
from .engine import odds_math as om


def main():
    ap = argparse.ArgumentParser(prog="statscout")
    ap.add_argument("cmd", choices=["run", "ledger", "teaser", "roundrobin", "took", "selftest", "health", "broadcast"])
    ap.add_argument("--config", default="statscout/config.yaml")
    ap.add_argument("--legs", default="")  # comma-separated spreads for teaser/roundrobin
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--event", default="")
    ap.add_argument("--side", default="")
    ap.add_argument("--book", default="")
    ap.add_argument("--price", type=float, default=0)
    ap.add_argument("--point", type=float, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.cmd == "run":
        run(cfg)
    elif args.cmd == "ledger":
        db = dbmod.connect()
        print(clv_mod.rolling_clv(db))
        print(clv_mod.per_league_clv_volatility(db))
    elif args.cmd == "teaser":
        legs = [float(x) for x in args.legs.split(",") if x]
        print("Wong-ok:", om.wong_tease_ok(legs))
    elif args.cmd == "roundrobin":
        legs = [float(x) for x in args.legs.split(",") if x]
        print(om.round_robin(legs, args.k))
    elif args.cmd == "broadcast":
        # Mass-send today's digest to every active Stripe subscriber's phone (SMS).
        # No-op with a clear message when Stripe/Twilio creds are absent (personal mode stays free).
        import os as _os
        from statscout.notify import sms as _sms
        stripe_key = _os.environ.get("STRIPE_SECRET_KEY", "")
        if not stripe_key:
            print("STRIPE_SECRET_KEY not set — broadcast skipped (personal mode). Set Stripe + SMS creds to enable paid delivery.")
        else:
            db = dbmod.connect()
            picks = db.execute("SELECT outcome, market, entry_price, entry_point, model_prob, implied_prob, edge FROM picks WHERE date(ts,'unixepoch')=date('now') ORDER BY ts DESC LIMIT 10").fetchall()
            lines = ["StatScout picks:"]
            for r in picks:
                pt = f" {r['entry_point']}" if r["entry_point"] is not None else ""
                edge = f" | edge {r['edge']:+.1%}" if r["edge"] is not None else ""
                lines.append(f"- {r['outcome']} {r['market']}{pt} @ {r['entry_price']:+.0f} | model {r['model_prob']:.0%} vs mkt {r['implied_prob']:.0%}{edge}")
            msg = "\n".join(lines)
            phones = _sms.active_subscriber_phones(stripe_key)
            print(f"active subscribers with phone: {len(phones)}")
            sent = _sms.bulk_send(phones, msg)
            print(f"bulk SMS sent: {sent}")
    elif args.cmd == "health":
        from statscout.fetch import odds as _odds
        from statscout import llm as _llm
        db = dbmod.connect()
        print("odds-api remaining:", _odds.quota_remaining())
        print("credits used today:", dbmod.daily_credits(db))
        print("llm providers:", _llm._providers() or "none configured (template fallback)")
        print("picks today:", db.execute("SELECT COUNT(*) FROM picks WHERE date(ts,'unixepoch')=date('now')").fetchone()[0])
        clv = clv_mod.rolling_clv(db)
        print("rolling CLV:", {k: (round(v,4) if isinstance(v,float) else v) for k,v in clv.items()})
    elif args.cmd == "took":
        # manual "I took it" entry: CLV measures REAL bets, not hypothetical picks (competitor-matrix section 7)
        import time
        db = dbmod.connect()
        dbmod.log_pick(db, {
            "ts": time.time(), "event_id": args.event, "market": "h2h", "outcome": args.side,
            "book": args.book, "entry_price": args.price, "entry_point": args.point,
            "model_prob": None, "implied_prob": om.breakeven_pct(args.price) if args.price else None,
            "edge": None, "ev_per_unit": None, "venues": args.book, "confidence": "manual",
            "kelly_frac": None, "stake": 0, "pinnacle_close_price": None, "pinnacle_close_ts": None,
            "clv_delta": None, "result": None, "clv_excluded": 0,
        })
        dbmod.commit(db)
    elif args.cmd == "selftest":
        # prove the chain end to end: config load -> ntfy push -> db write/read
        from .notify import telegram as ntfy
        ok_push = ntfy.push("StatScout self-test", "selftest ping — if you see this, ntfy is wired", priority=5, tags="white_check_mark")
        db = dbmod.connect()
        dbmod.log_credit(db, "selftest", "selftest", 0)
        dbmod.commit(db)
        n = dbmod.daily_credits(db)
        print(f"push={'OK' if ok_push else 'FAILED (set TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID in .env)'} db=OK credits_today={n:.0f}")
        print("selftest done — check your phone for the ping")

if __name__ == "__main__":
    main()
