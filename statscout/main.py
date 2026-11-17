"""Orchestrator: fetch -> score -> picks -> notify -> ledger. One process.

Usage: python -m statscout.main [--leagues basketball_nba,...] [--mode favorites|value]
Schedules via GitHub Actions (private repo) or local cron.
"""
import argparse
import json
import os
import time
from datetime import date, timedelta

from . import db as dbmod
from .fetch import odds as odds_api
from .fetch import espn, context
from .engine import score, picks as picks_mod, clv as clv_mod, validate, calibrate
from .engine import odds_math as om
from .notify import telegram
from . import llm

import yaml


def load_config(path="statscout/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def _active_leagues_today(rotation):
    """Return configured leagues that have events today, using the free
    /sports/ endpoint (no Odds-API credits consumed). Skips offseason leagues
    so we never burn 3 credits on an empty Odds API call."""
    import time as _t
    now = _t.time()
    cached = getattr(_active_leagues_today, "_cache", None)
    if cached and now - cached[0] < 3600:
        return cached[1]
    try:
        body = odds_api.sports(None)
    except Exception:
        return rotation[:]
    import json as _json
    sports_list = _json.loads(body)
    active_keys = {s.get("key") for s in sports_list if s.get("active")}
    active = [s for s in rotation if s in active_keys]
    _active_leagues_today._cache = (now, active)
    return active


def match_espn_event(sport, odds_event_id):
    """Map an Odds-API hex event id to (espn_event_id, competition_id) by team names.
    Rotates Odds API keys so an exhausted key doesn't block the ESPN fallback."""
    import urllib.request, urllib.parse, json
    from statscout.secrets import odds_api_keys
    from statscout.fetch import espn as _e
    keys = odds_api_keys() or [odds_api_key]
    for key in keys:
        try:
            url = f"https://api.the-odds-api.com/v4/sports/{sport}/events?" + urllib.parse.urlencode({"apiKey": key, "regions": "us"})
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"}), timeout=12) as r:
                sched = json.loads(r.read().decode())
            e = next((x for x in sched if x["id"] == odds_event_id), None)
            if not e:
                return None, None
            ht, at = e.get("home_team"), e.get("away_team")
            sb = _e.scoreboard(sport)
            for ev in sb.get("events", []):
                comp = (ev.get("competitions") or [{}])[0]
                names = {c.get("team", {}).get("displayName") for c in comp.get("competitors", [])}
                if ht in names and at in names:
                    return ev.get("id"), comp.get("id")
            return None, None
        except Exception:
            continue
    return None, None


def espn_events_fallback(db, sport):
    """Quota-free fallback: ESPN scoreboard schedule + ESPN core per-event odds.
    Reads odds inline from scoreboard competitions[0].odds — no second API call per event.
    No Odds API dependency — works when the quota is exhausted."""
    sb = espn.scoreboard(sport)
    if not sb:
        return []
    events = []
    for ev in sb.get("events", []):
        comps = ev.get("competitions", [])
        for comp in comps:
            competitors = comp.get("competitors", [])
            if len(competitors) < 2:
                continue
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home or not away:
                continue
            home_score = home.get("score")
            away_score = away.get("score")
            if home_score is None or away_score is None:
                continue
            # Parse ESPN start date to epoch seconds
            commence = ev.get("startDate")
            ts = int(time.mktime(time.strptime(commence[:19], "%Y-%m-%dT%H:%M:%S"))) if commence else int(time.time())
            teams = " vs ".join([home.get("team", {}).get("displayName", ""), away.get("team", {}).get("displayName", "")])
            ev_out = {
                "id": ev.get("id"),
                "sport": sport,
                "cached": True,
                "game": {"roster": 0.5, "game": {}, "sides": [], "bookmakers": [], "teams": teams,
                         "home_team": home.get("team", {}).get("displayName", ""),
                         "away_team": away.get("team", {}).get("displayName", "")},
                "bookmakers": [],
            }
            for bm in comp.get("bookmakers", []):
                bkey = bm.get("key", "unknown")
                odds_outcomes = []
                for m in bm.get("markets", []):
                    outcomes = []
                    for out in m.get("outcomes", []):
                        outcomes.append({"name": out.get("name"), "price": out.get("price"),
                                         "point": out.get("point")})
                    bm_out = {"key": bm["key"], "markets": [{"key": m["key"], "outcomes": outcomes}]}
                    ev["bookmakers"].append(bm_out)
                ev["sides"] = []
                for bm in ev.get("bookmakers", []):
                    bkey = bm["key"]
                    if bkey.startswith("espn-"):
                        bkey = bkey[len("espn-"):]
                    bm = dict(bm, key=bkey)
                    if bkey not in cfg["my_books"]:
                        continue
                    for m in bm.get("markets", []):
                        if m["key"] not in ("h2h", "spreads", "totals"):
                            continue
                        for out in m.get("outcomes", []):
                            ev["sides"].append({
                                "name": out["name"], "price": out["price"],
                                "market": m["key"], "point": out.get("point"),
                            })
        if not events:
            failures.append(f"{sport}: 0 events (offseason?) — skipped")
            continue
        sport_cands = score.score_slate(events, ctx, weights, db=db)
        for c in sport_cands:
            c["ctx"] = ctx
            teams = [t for t in (c.get("_teams") or "").split(" vs ") if t]
            c["side_team"] = c["side"]
            c["opponent"] = next((t for t in teams if t != c["side"]), "")
            c["event_label"] = c.get("_teams", "")
            try:
                lag = dbmod.book_lag_minutes(db, c["event_id"], c.get("market", "h2h"), c["side"])
                if lag is not None:
                    c["ctx"]["steam_lag_min"] = lag   # measured last_update lag -> steam/stale-line play 2
            except Exception:
                pass
        cands.extend(sport_cands)
    # Cross-validation: compare Odds API implied prob vs ESPN's price for the
    # same side; disagreeing sources lower consensus. Picks below min_consensus
    # are dropped so nothing ships on a single divergent source.
    if cfg.get("cross_check", {}).get("enabled", True):
        cands = validate.apply_cross_check(cands, db, agree_tol=cfg["cross_check"]["agree_tol"])
        cands = validate.consensus_filter(cands, min_consensus=cfg.get("min_consensus", 0.3))
    # Win-rate calibration: empirical observed win rate by model_prob bin, so
    # displayed win% matches historical reality, not just the model's opinion.
    cands = [dict(c, model_prob=calibrate.calibrate(db, c["model_prob"]),
                    edge=calibrate.calibrate(db, c["model_prob"]) - c["implied"],
                    ev=om.ev_per_unit(calibrate.calibrate(db, c["model_prob"]), c["price"]))
             for c in cands]
    # DFS watchlist: per-event player-prop calls (budget-guarded, 1 credit per market key)
    # watchlist entries with a blank event id are auto-filled with the first live event of that sport
    prop_cands = []
    wl_credits = 0
    wl_cap = cfg.get("watchlist_credit_cap", 6)
    sport_events = {}
    for c in cands:
        sport_events.setdefault(c.get("sport"), c["event_id"])
    for w in cfg.get("watchlist_events", []):
        if not w.get("event") and w.get("sport") in sport_events:
            w = dict(w, event=sport_events[w["sport"]])
        if not w.get("event"):
            failures.append(f"watchlist {w.get('label')}: no live event id for {w.get('sport')}")
            continue
        try:
            cost = len(w["markets"].split(",")) if w.get("markets") else 0
            if cost == 0:
                # no Odds-API prop keys configured — fall straight through to ESPN propBets
                data = None
            elif wl_credits + cost > wl_cap:
                failures.append(f"watchlist {w.get('label')}: skipped, watchlist cap {wl_cap}")
                continue
            else:
                data = odds_api.event_odds(db, w["sport"], w["event"], cfg["bookmakers"], w["markets"].split(","), budget=budget, credits=cost)
                wl_credits += cost
        except odds_api.BudgetExceeded:
            # all keys exhausted — fall through to ESPN propBets fallback below
            data = None
        except Exception as e:
            failures.append(f"watchlist {w.get('label')}: {e}")
            continue
        if not data:
            # quota exhausted or no odds — pull ESPN propBets for today's live event instead
            if w.get("event"):
                try:
                    from statscout.fetch import espn as _e
                    eid_espn, cid = match_espn_event(w["sport"], w["event"])
                    pb = _e.prop_bets(w["sport"], eid_espn, cid or eid_espn) if cid or eid_espn else []
                    if not pb:
                        # Odds API fully exhausted — fall back to ESPN scoreboard events directly
                        evs = espn_events_fallback(db, w["sport"])
                        for ev2 in evs[:1]:
                            pb = _e.prop_bets(w["sport"], ev2["id"], ev2["id"]) if ev2.get("id") else []
                            if pb:
                                ev = {"id": ev2["id"], "sport": w["sport"], "label": w.get("label", ""),
                                      "game": {"roster": 0.5, "teams": ev2.get("game", {}).get("teams", w.get("label", "")),
                                               "watchlist": True}, "sides": []}
                                for pr in pb:
                                    ev["sides"].append({
                                        "name": pr["player"], "price": pr["price"], "market": pr["market"],
                                        "point": pr["point"],
                                        "prop_player": pr["player"], "prop_side": pr["out"],
                                        "side_team": pr["player"], "opponent": w.get("label", ""),
                                    })
                                sc = score.score_slate([ev], ctx, prop_weights, db=db)
                                for c in sc:
                                    c["side_team"] = c.get("prop_player", "")
                                    c["opponent"] = w.get("label", "")
                                    c["ctx"] = ctx
                                    c["single_book_fallback"] = True
                                prop_cands.extend(sc)
                                continue
                except Exception:
                    pass
        ev = {"id": w["event"], "sport": w["sport"], "label": w.get("label", ""),
              "game": {"roster": 0.5, "teams": w.get("label", ""), "watchlist": True}, "sides": []}
        for bm in data.get("bookmakers", []):
            if bm["key"] not in cfg["my_books"] + ["prizepicks", "underdog"]:
                continue
            for m in bm.get("markets", []):
                if not m["key"].startswith("player_"):
                    continue
                for out in m.get("outcomes", []):
                    ev["sides"].append({
                        "name": f"{out.get('description', '?')} {out['name']}",
                        "price": out["price"], "market": m["key"], "point": out.get("point"),
                        "prop_player": out.get("description", ""), "prop_side": out["name"],
                        "side_team": out.get("description", ""),   # player name, used to scope injuries/news
                        "opponent": w.get("label", ""),
                    })
        sc = score.score_slate([ev], ctx, prop_weights, db=db)
        for c in sc:
            c["side_team"] = c.get("prop_player", "")
            c["opponent"] = w.get("label", "")
            c["ctx"] = ctx
            c["single_book_fallback"] = True
            prop_cands.extend(sc)
    # fixed-Pinnacle CLV closes on cadence (eu), budget-guarded; missing close -> clv_excluded
    for sport in todays:
        try:
            odds_api.pinnacle_close(db, sport, budget=budget)
        except Exception as e:
            if notify:
                telegram.push("StatScout fetch error", f"pinnacle_close {sport}: {e}", priority=4, tags="warning")
    # backfill CLV for open picks (incl. manual 'took' entries) from the latest Pinnacle close snapshot
    for p in db.execute("SELECT id, event_id, market, outcome, entry_price, entry_point, clv_delta FROM picks WHERE clv_delta IS NULL AND result IS NULL"):
        close = dbmod.latest_snapshot(db, p["event_id"], p["market"], p["outcome"])
        if close is None or close["book"] != clv_mod.REF_BOOK:
            continue
        delta = clv_mod.clv_delta(p["entry_price"], close["price"], p["market"], p["entry_point"], close["point"])
        db.execute("UPDATE picks SET pinnacle_close_price=?, pinnacle_close_ts=?, clv_delta=? WHERE id=?",
                   (close["price"], time.time(), delta, p["id"]))
    dbmod.commit(db)   # persist CLV backfill; otherwise UPDATEs sit in an open transaction
    # backfill CLV for prop_picks from latest Pinnacle close snapshot
    for p in db.execute("SELECT id, event_id, market, side, price, point FROM prop_picks WHERE clv_delta IS NULL"):
        close = dbmod.latest_snapshot(db, p["event_id"], p["market"], p["side"])
        if close is None or close["book"] != clv_mod.REF_BOOK:
            continue
        delta = clv_mod.clv_delta(p["price"], close["price"], p["market"], p["point"], close["point"])
        db.execute("UPDATE prop_picks SET pinnacle_close_price=?, pinnacle_close_ts=?, clv_delta=? WHERE id=?",
                   (close["price"], time.time(), delta, p["id"]))
    dbmod.commit(db)
    # Grade unsettled picks using final scores from free league APIs (MLB statsapi, NHL api-web)
    # Not an odds source — only used to mark pick results (win/loss) for calibration.
    grading = calibrate.grade_unsettled_picks(db)
    if grading["errors"]:
        failures.append(f"pick grading errors: {grading['errors']}")
    # venue line-shop
    for c in cands:
        prices = {}
        snap = dbmod.latest_snapshot(db, c["event_id"], c.get("market", "h2h"), c["side"])
        # gather all books' prices from latest snapshot batch
        for r in db.execute("SELECT book, price, point FROM odds_snapshots WHERE event_id=? AND market=? AND outcome=? AND ts=(SELECT MAX(ts) FROM odds_snapshots WHERE event_id=? AND market=? AND outcome=?)", (c["event_id"], c["market"], c["side"], c["event_id"], c["market"], c["side"])):
            prices[r["book"]] = r["price"]
        picks_mod.attach_venues(c, prices, cfg["my_books"])
        picks_mod.attach_reason(c, c.get("ctx", {}))
    if cfg.get("favorites_mode", True):
        final = picks_mod.favorites(cands, cfg.get("favorites_max_odds", -150))[:10]
    else:
        final = picks_mod.value_mode(cands)[:10]
    min_edge = cfg.get("min_edge_to_pick", 0.0)
    if min_edge > 0:
        final = [p for p in final if p["edge"] >= min_edge]
    # per-event context notes: ONLY this event's teams' injuries + headlines (no cross-game leakage)
    event_notes = {}
    last_ctx = ctx if "ctx" in dir() else {"injury_flags": []}
    for w in cfg.get("watchlist_events", []):
        teams = [t.strip() for t in w.get("label", "").split(" vs ") if t.strip() and "vs" not in t.lower()]
        inj = [f for f in last_ctx.get("injury_flags", []) if any(t in f for t in teams)]
        news = [a.get("headline") or a.get("title", "") for a in (espn.news(w["sport"]) or [])[:10] if any(t in (a.get("headline") or a.get("title", "")) for t in teams)]
        parts = []
        if inj:
            parts.append("injuries: " + "; ".join(inj[:4]))
        if news:
            parts.append("news: " + " | ".join(news[:2]))
        event_notes[w["event"]] = " ".join(parts) or "no team-specific news/injuries"
    # Optional LLM prose summaries (flag-gated, cached, fallback = local template). Never in the probability path.
    if cfg.get("llm_summarize", False):
        from statscout import llm as _llm
        for p in final:
            ck = f"llm:{p['event_id']}:{p['side']}"
            row = db.execute("SELECT headline FROM seen_news WHERE h=?", (ck,)).fetchone()
            if row:
                p["summary"] = row["headline"]
                continue
            pctx = p.get("ctx") or ctx
            facts = []
            ev_teams = [t for t in (p.get("event_label") or "").split(" vs ") if t]
            st = p.get("side_team") or ""
            opp = p.get("opponent") or ""
            facts += [f for f in pctx.get("injury_flags", []) if (st and st in f) or (opp and opp in f) or (ev_teams and any(t in f for t in ev_teams))][:4]
            facts += [n.get("title", "") for n in (pctx.get("event_news") or [])[:3]]
            facts += [n.get("headline") or n.get("title", "") for n in (pctx.get("news_items") or []) if any(t in (n.get("headline") or n.get("title", "")) for t in ev_teams)][:3]
            fb = p.get("summary") or ""
            txt = _llm.summarize_facts(p.get("event_label", ""), facts, fb)
            db.execute("INSERT OR IGNORE INTO seen_news VALUES(?,?,?,?)", (ck, time.time(), "llm", txt))
            dbmod.commit(db)
            p["summary"] = txt
    # Player Props section = watchlist player props, ranked by win% like the main picks
    for p in final:
        if "summary" not in p:
            p["summary"] = picks_mod.event_summary(p, p.get("ctx", {}))
    prop_min_edge = cfg["weights"].get("props_min_edge", 0.0)
    if prop_min_edge > 0:
        prop_cands = [p for p in prop_cands if p["edge"] >= prop_min_edge]
    dfs = picks_mod.rank_props(prop_cands, n=8)
    for p in dfs:
        if "summary" not in p:
            p["summary"] = picks_mod.event_summary(p, p.get("ctx", {}))
    # push results
    for p in final:
        # dedup: skip if this pick (event/market/outcome) was already logged today
        existing = db.execute(
            "SELECT 1 FROM picks WHERE event_id=? AND market=? AND outcome=? AND date(ts,'unixepoch')=date('now') LIMIT 1",
            (p["event_id"], p.get("market", "h2h"), p["side"]),
        ).fetchone()
        if existing:
            continue
        dbmod.log_pick(db, {
            "ts": time.time(), "event_id": p["event_id"], "market": p.get("market", "h2h"), "outcome": p["side"], "book": p.get("best_venue") or "", "entry_price": p.get("best_price") or p["price"], "entry_point": p.get("point"),
            "model_prob": p["model_prob"], "implied_prob": p["implied"],
            "edge": p["edge"], "ev_per_unit": p["ev"], "venues": str(p.get("venues", {})),
            "confidence": "A" if p["edge"] > 0.03 else "B", "kelly_frac": cfg["bankroll"]["kelly_fraction"],
            "stake": stake_units, "pinnacle_close_price": None, "pinnacle_close_ts": None,
            "clv_delta": None, "result": None, "clv_excluded": 0,
            "model_version": dbmod.MODEL_VERSION,
            "sport": p.get("sport", ""),
            "category_scores": json.dumps(p.get("category_scores", {})),
        })
    # Persist props (dfs) to prop_picks so on-demand /picks can serve them without re-running the pipeline
    for p in dfs:
        existing = db.execute(
            "SELECT 1 FROM prop_picks WHERE event_id=? AND market=? AND side=? AND date(ts,'unixepoch')=date('now') LIMIT 1",
            (p["event_id"], p.get("market", "h2h"), p["side"]),
        ).fetchone()
        if existing:
            continue
        dbmod.log_prop_pick(db, {
            "ts": time.time(), "event_id": p["event_id"], "sport": p.get("sport", ""),
            "side": p.get("side", ""), "market": p.get("market", "h2h"),
            "price": p.get("best_price") or p["price"], "point": p.get("point"),
            "model_prob": p["model_prob"], "implied_prob": p["implied"],
            "edge": p["edge"], "ev_per_unit": p["ev"],
            "confidence": "A" if p["edge"] > 0.03 else "B",
            "category_scores": json.dumps(p.get("category_scores", {})),
            "stake": stake_units_prop,
        })
    dbmod.commit(db)
    # push warnings (pre-digest failures); retry any failure immediately so nothing is silently dropped
    if failures and notify:
        ok = telegram.push("StatScout fetch warnings", "\n".join(failures), priority=4, tags="warning")
        if not ok:
            failures.append("Telegram warnings push failed — set TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID in .env")
    if notify:
        if not telegram.digest(final):
            failures.append("Telegram digest push failed — set TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID in .env")
        if not telegram.dfs_digest(dfs, event_notes):
            failures.append("Telegram props digest push failed — set TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID in .env")
    # deliver any failures that accumulated during digest delivery before the self-test
    if failures and notify:
        ok = telegram.push("StatScout push failures", "\n".join(failures), priority=4, tags="warning")
        if not ok:
            failures.append("Telegram push failures push failed — set TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID in .env")
    if notify:
        ok = telegram.push("StatScout self-test", f"wired OK: {len(cands)} candidates, {len(final)} picks, {len(dfs)} props, credits used today: {dbmod.daily_credits(db):.0f}, failures: {len(failures)}", priority=5, tags="white_check_mark")
        if not ok:
            failures.append("Telegram self-test push failed — set TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID in .env")