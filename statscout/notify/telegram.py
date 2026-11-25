import urllib.error
import urllib.parse
import urllib.request

from ..secrets import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

API = "https://api.telegram.org/bot{token}/sendMessage"
# Telegram message limit is 4096 chars; stay under to be safe.
MAX_LEN = 4000


def _chunk(text: str, size: int = MAX_LEN):
    for i in range(0, len(text), size):
        yield text[i:i + size]


def push(title: str, message: str, priority: int = 3, tags: str = "") -> bool:
    """Send title + message to the configured chat. Returns True on success.
    Plain text only: no parse_mode, so LLM prose, team labels, or brackets can
    never break entity parsing and drop an entire digest."""
    import time as _t
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("telegram: no token/chat configured")
        return False
    text = f"{title}\n\n{message}" if title else message
    ok = True
    for chunk in _chunk(text):
        data = urllib.parse.urlencode({
            "chat_id": TELEGRAM_CHAT_ID,
            "text": chunk,
        }).encode()
        req = urllib.request.Request(
            API.format(token=TELEGRAM_BOT_TOKEN),
            data=data,
            method="POST",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        sent = False
        for attempt in range(3):  # retry each chunk: one 429/timeout must not drop the rest of the digest
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    if r.status == 200:
                        sent = True
                        break
                    print(f"telegram: status {r.status} (attempt {attempt+1})")
            except urllib.error.HTTPError as e:
                body = e.read().decode()[:200]
                from ..main import _redact as _red
                print(f"telegram: HTTP {e.code} {_red(body)} (attempt {attempt+1})")
                if e.code == 429:
                    try:
                        import json as _j
                        _t.sleep(int(_j.loads(body).get("parameters", {}).get("retry_after", 2)) + 1)
                    except Exception:
                        _t.sleep(3)
                else:
                    break  # non-429 4xx won't fix themselves
            except Exception as e:
                from ..main import _redact as _red
                print(f"telegram: error {type(e).__name__} {_red(str(e))} (attempt {attempt+1})")
            if attempt < 2:
                _t.sleep(1.1)  # stay under Telegram ~1 msg/s per-chat rate limit
        if not sent:
            ok = False
    return ok


def fmt_pick(p: dict) -> str:
    """Minimal readable block: team/player + market(+line), win%, one-sentence why."""
    mkt = _mkt_label(p.get("market", "h2h"))
    pt = p.get("point")
    if pt is None:
        line = ""
    elif "spread" in p.get("market", ""):
        line = f" {pt:+.1f}"  # signed: +10.5 vs -10.5 are different bets
    else:
        line = f" {format(pt, '.1f').rstrip('0').rstrip('.')}"  # totals have no sign
    why = (p.get("reason") or "model vs market").split(" | ")[0]  # reason_for appends the math; line already shows it
    ev = p.get("event_label") or p.get("_teams") or ""
    evtxt = f" [{ev}]" if ev else ""
    mktpct = f"{p['implied']:.0%} (devigged)" if not p.get("implied_raw") else f"{p['implied']:.0%} (raw, single-sided)"
    from ..engine.odds_math import breakeven_pct as _be
    juice = p.get("_overround_pct")  # real two-way overround stored at scoring time (None for single-sided markets)
    juice_txt = f" | juice {juice:.1f}%" if juice is not None else ""
    # spreads: model_prob is P(cover); totals: P(over) for Over sides, P(under)=1-P(over) for Under; else P(win)
    if "total" in p.get("market", ""):
        win_label = "under" if str(p.get("side", "")).lower() == "under" else "over"
    else:
        win_label = "cover" if "spread" in p.get("market", "") else "win"
    out = f"{p['side']} — {mkt}{line}{evtxt} @ {(p.get('best_price') or p['price']):+.0f} | {win_label} {p['model_prob']:.0%} vs mkt {mktpct} | edge {p['edge']:+.1%}{juice_txt}. {why}."
    if p.get("live"):
        out += " [LIVE in-play]"
    if p.get("key_number"):
        out += " [KEY-NUMBER line]"
    if p.get("alt_lines"):
        out += " | alts: " + ", ".join(f"{a['book']} {a.get('point'):+.1f} @ {a['price']:+.0f}" for a in p["alt_lines"][:2])
    if p.get("single_book_fallback"):
        out += " [single-book fallback]"
    if p.get("summary"):
        out += f" {p['summary']}"
    return out


def _mkt_label(mkt: str) -> str:
    return {
        "h2h": "ML", "spreads": "SPREAD", "totals": "TOTAL", "team_totals": "TEAM TOT",
        "player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
        "player_points_rebounds_assists": "PRA", "player_points_rebounds": "PR",
        "player_points_assists": "PA", "player_receptions": "REC",
        "player_receiving_yards": "RECV YDS", "player_anytime_td": "ANYTIME TD",
        "player_rush_attempts": "RUSH ATT", "player_threes_made": "3PM",
        "player_steals": "STL", "player_blocks": "BLK",
    }.get(mkt, mkt)


def digest(picks: list[dict]) -> bool:
    if not picks:
        return True   # nothing to send: not a failure
    body = "StatScout picks (ranked by win%):\n\n" + "\n\n".join(fmt_pick(p) for p in picks)
    return push("StatScout picks", body)


def dfs_digest(props: list[dict], event_notes: dict | None = None) -> bool:
    """DFS section: player props ranked by edge (market price), each followed by its event's context note."""
    if not props:
        return True   # nothing to send: not a failure
    lines = ["StatScout Player Props (ranked by edge):"]
    for p in props:
        pt = p.get("point")
        line = f" {format(pt, '.1f').rstrip('0').rstrip('.')}" if pt is not None else ""
        label = _mkt_label(p.get("market", ""))
        note = (event_notes or {}).get(p.get("event_id", ""), "")
        ev = p.get("event_label") or p.get("opponent") or ""
        evtxt = f" [{ev}]" if ev else ""
        mktpct = f"{p['implied']:.0%} (devigged)" if not p.get("implied_raw") else f"{p['implied']:.0%} (raw)"
        lines.append(f"{p['side']} {label}{line}{evtxt} @ {(p.get('best_price') or p['price']):+.0f} | model {p['model_prob']:.0%} vs market {mktpct}")
        note = p.get("summary") or note
        if note:
            lines.append(f"   {note}")
        lines.append("")
    return push("StatScout Player Props", "\n".join(lines))


def parlay_digest(parlays: list[dict]) -> bool:
    """Parlays section: ranked by parlay win% (highest first). SGP legs flagged + haircut shown."""
    if not parlays:
        return True
    lines = ["StatScout Parlays (ranked by win%, SGP legs haircut):"]
    for p in parlays:
        tag = " [SGP haircut]" if p.get("same_game") else ""
        leg_txt = " + ".join(
            f"{c['side']} {_mkt_label(c.get('market','h2h'))}" + (f" {c['point']:+.1f}" if c.get("point") is not None else "")
            + f" @{(c.get('best_price') or c['price']):+.0f}" + (f" [{c.get('event_label') or ''}]" if c.get("event_label") else "")
            for c in p["legs"]
        )
        lines.append(f"win {p['model_prob']:.0%} | payout {p['payout_decimal']:.2f}x{tag}\n   {leg_txt}")
        lines.append("")
    return push("StatScout Parlays", "\n".join(lines))


def _api(method: str, **params):
    """Call a Telegram Bot API method (GET with query params). Returns parsed JSON or None."""
    import json as _json
    if not TELEGRAM_BOT_TOKEN:
        return None
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}?" + urllib.parse.urlencode(params)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=35) as r:
            return _json.loads(r.read().decode())
    except Exception as e:
        # urllib HTTPError embeds the full URL (with bot token) — never log it raw
        from ..main import _redact as _red
        print(f"telegram api {method}: {type(e).__name__} {_red(str(e))}")
        return None


def _cmd_text(chat_id: str, text: str) -> bool:
    """Send a plain-text reply to a specific chat (the command's sender)."""
    import urllib.parse as _up
    if not TELEGRAM_BOT_TOKEN:
        return False
    data = _up.urlencode({"chat_id": chat_id, "text": text[:MAX_LEN]}).encode()
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
        data=data, method="POST", headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status == 200
    except Exception as e:
        from ..main import _redact as _red
        print(f"telegram reply: {type(e).__name__} {_red(str(e))}")
        return False


def _handle_command(chat_id: str, cmd: str, args: str):
    """Answer on-demand commands from the configured chat: /picks /results /health /help."""
    from .. import db as dbmod
    from ..engine import clv as clv_mod
    cmd = cmd.lower().lstrip("/")
    if cmd in ("help", "start"):
        _cmd_text(chat_id, "StatScout commands:\n/picks — today's logged picks\n/results — last 30 settled + CLV\n/health — quota, credits, picks today\n/leaks — worst CLV teams")
        return
    if cmd == "picks":
        db = dbmod.connect(); dbmod.migrate(db)
        rows = db.execute("SELECT outcome, market, entry_price, entry_point, model_prob, edge, sport, event_label, ts FROM picks WHERE date(ts,'unixepoch')=date('now') ORDER BY ts DESC LIMIT 10").fetchall()
        if not rows:
            _cmd_text(chat_id, "no picks logged today yet")
        else:
            lines = [f"{r['outcome']} {r['market']} @ {r['entry_price']:+.0f}" + (f" ({r['entry_point']:+.1f})" if r["entry_point"] else "") + f" | mp {r['model_prob']:.0%} edge {r['edge']:+.1%}" if r["model_prob"] is not None and r["edge"] is not None else f"{r['outcome']} {r['market']} @ {r['entry_price']:+.0f}" + (f" ({r['entry_point']:+.1f})" if r["entry_point"] else "") + " | manual entry (no model)" for r in rows]
            _cmd_text(chat_id, "Today's picks:\n" + "\n".join(lines))
        return
    if cmd == "results":
        db = dbmod.connect(); dbmod.migrate(db)
        rows = db.execute("SELECT result, units, market, outcome, clv_delta FROM picks WHERE result IS NOT NULL ORDER BY ts DESC LIMIT 30").fetchall()
        if not rows:
            _cmd_text(chat_id, "no settled picks yet")
            return
        w = sum(1 for r in rows if r["result"] == "win"); l = sum(1 for r in rows if r["result"] == "loss"); p = sum(1 for r in rows if r["result"] == "push")
        u = sum(r["units"] or 0 for r in rows)
        clv = clv_mod.rolling_clv(db)
        clv_txt = f"CLV% {clv['clv_pct']:.0%} (n={clv['n']})" if clv["clv_pct"] is not None else "CLV n/a"
        _cmd_text(chat_id, f"last 30 settled: {w}W-{l}L-{p}P, units {u:+.2f}, {clv_txt}")
        return
    if cmd == "leaks":
        db = dbmod.connect(); dbmod.migrate(db)
        leaks = clv_mod.per_team_clv(db, min_n=5)
        worst = [(t, s) for t, s in leaks.items() if s["avg_delta"] < 0][:5]
        _cmd_text(chat_id, "CLV leaks (worst first):\n" + ("\n".join(f"{t}: {s['avg_delta']:+.2f} (n={s['n']})" for t, s in worst) if worst else "none with n>=5"))
        return
    if cmd == "health":
        db = dbmod.connect(); dbmod.migrate(db)
        from ..fetch import odds as _odds
        rem = _odds.quota_remaining()
        n = db.execute("SELECT COUNT(*) c FROM picks WHERE date(ts,'unixepoch')=date('now')").fetchone()["c"]
        _cmd_text(chat_id, f"odds-api remaining: {rem}\ncredits today: {dbmod.daily_credits(db):.0f}\npicks today: {n}")
        return
    _cmd_text(chat_id, f"unknown command /{cmd} — try /help")


def poll_loop():
    """Long-poll getUpdates and answer commands. Runs forever; launchd KeepAlive supervises.
    Exits non-zero immediately if credentials are missing so the failure is visible in
    launchd state instead of silently retrying a dead listener."""
    import time as _t
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("telegram listener: TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID not set — exiting non-zero", flush=True)
        raise SystemExit(2)
    print("telegram listener: starting long-poll (getUpdates)", flush=True)
    offset = None
    while True:
        params = {"timeout": 25, "allowed_updates": ["message"]}
        if offset is not None:
            params["offset"] = offset
        d = _api("getUpdates", **params)
        if not d or not d.get("ok"):
            _t.sleep(5)
            continue
        for upd in d.get("result", []):
            offset = upd["update_id"] + 1
            msg = upd.get("message") or {}
            text = (msg.get("text") or "").strip()
            chat_id = str((msg.get("chat") or {}).get("id") or "")
            if not text.startswith("/"):
                continue
            # only answer the configured chat
            if chat_id != str(TELEGRAM_CHAT_ID):
                continue
            parts = text.split()
            try:
                _handle_command(chat_id, parts[0], " ".join(parts[1:]))
            except Exception as e:
                from ..main import _redact as _red
                print(f"telegram: command error {_red(str(e))}")  # one bad command must not kill the poll loop
        _t.sleep(1.1)  # stay under ~1 req/s per-bot rate limit


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) > 1 and _sys.argv[1] == "poll":
        poll_loop()
    else:
        print("usage: python -m statscout.notify.telegram poll")
