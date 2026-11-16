import json
import urllib.parse
import urllib.request
import os as _os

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
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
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
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                if r.status != 200:
                    ok = False
        except Exception:
            ok = False
    return ok


def get_updates(offset: int | None = None, timeout: int = 10) -> list[dict]:
    """Poll Telegram for new messages. Returns list of update dicts."""
    if not TELEGRAM_BOT_TOKEN:
        return []
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
    params = {"timeout": timeout}
    if offset is not None:
        params["offset"] = offset
    url += "?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url, timeout=timeout + 5) as r:
            d = json.loads(r.read().decode())
    except Exception:
        return []
    return d.get("result", []) or []


def send_message(chat_id: int, text: str) -> bool:
    """Send a message to a specific chat ID."""
    if not TELEGRAM_BOT_TOKEN:
        return False
    data = urllib.parse.urlencode({
        "chat_id": chat_id,
        "text": text,
    }).encode()
    req = urllib.request.Request(
        API.format(token=TELEGRAM_BOT_TOKEN),
        data=data,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status == 200
    except Exception:
        return False


def poll_and_run() -> str:
    """Poll Telegram for /picks command. If found, send today's picks from DB.
    Returns a status string."""
    from statscout import db as dbmod

    updates = get_updates()
    for upd in updates:
        msg = upd.get("message", {})
        text = msg.get("text", "").strip()
        chat_id = msg.get("chat", {}).get("id")
        # Restrict to authorized chat only
        if chat_id != TELEGRAM_CHAT_ID:
            continue
        if text.lower() in ("/picks", "/picks@statscout_bot"):
            # Run-lock: prevent concurrent pipeline runs
            import os, time, fcntl
            lockfile = "/tmp/statcout_pipeline.lock"
            try:
                lock_fd = os.open(lockfile, os.O_CREAT | os.O_WRONLY)
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (OSError, BlockingIOError):
                send_message(chat_id, "StatScout pipeline already running. Try again shortly.")
                return "busy"
            try:
                import yaml
                cfg = yaml.safe_load(open("statscout/config.yaml"))
                from statscout import main as main_mod
                main_mod.run(cfg)
            except Exception as e:
                send_message(chat_id, f"StatScout pipeline error: {e}")
                return "error"
            finally:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    os.close(lock_fd)
                except Exception:
                    pass
            # Send the picks from DB (don't re-run pipeline)
            db = dbmod.connect()
            picks = db.execute(
                "SELECT * FROM picks WHERE date(ts,'unixepoch')=date('now') ORDER BY edge DESC"
            ).fetchall()
            if not picks:
                send_message(chat_id, "StatScout: No picks for today.")
            else:
                lines = ["StatScout picks (ranked by win%):\n"]
                for p in picks:
                    lines.append(
                        f"{p['side']} — {p['market']} @ {p['entry_price']:+.0f} | "
                        f"model {p['model_prob']:.0%} | edge {p['edge']:+.1%}"
                    )
                send_message(chat_id, "\n".join(lines))
            return "sent"
    return "no_command"


def fmt_pick(p: dict) -> str:
    """Minimal readable block: team/player + market(+line), win%, one-sentence why."""
    mkt = _mkt_label(p.get("market", "h2h"))
    pt = p.get("point")
    line = f" {format(pt, '.1f').rstrip('0').rstrip('.')}" if pt is not None else ""
    why = p.get("reason") or "model vs market"
    ev = p.get("event_label") or p.get("_teams") or ""
    evtxt = f" [{ev}]" if ev else ""
    mktpct = f"{p['implied']:.0%} (devigged)" if not p.get("implied_raw") else f"{p['implied']:.0%} (raw, single-sided)"
    out = f"{p['side']} — {mkt}{line}{evtxt} @ {p['price']:+.0f} | model {p['model_prob']:.0%} vs market {mktpct}. {why}."
    if p.get("single_book_fallback"):
        out += " [single-book fallback]"
    if p.get("summary"):
        out += f" {p['summary']}"
    return out


def _mkt_label(mkt: str) -> str:
    return {
        "h2h": "ML", "spreads": "SPREAD", "totals": "TOTAL",
        "player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
        "player_points_rebounds_assists": "PRA", "player_points_rebounds": "PR",
        "player_points_assists": "PA", "player_receptions": "REC",
        "player_receiving_yards": "RECV YDS", "player_anytime_td": "ANYTIME TD",
        "player_rush_attempts": "RUSH ATT", "player_threes_made": "3PM",
        "player_steals": "STL", "player_blocks": "BLK",
    }.get(mkt, mkt)


def digest(picks: list[dict]) -> bool:
    if not picks:
        return False
    body = "StatScout picks (ranked by win%):\n\n" + "\n\n".join(fmt_pick(p) for p in picks)
    return push("StatScout picks", body)


def dfs_digest(props: list[dict], event_notes: dict | None = None) -> bool:
    """DFS section: player props ranked by win%, each followed by its event's context note."""
    if not props:
        return False
    lines = ["StatScout Player Props (ranked by win%):"]
    for p in props:
        pt = p.get("point")
        line = f" {format(pt, '.1f').rstrip('0').rstrip('.')}" if pt is not None else ""
        label = _mkt_label(p.get("market", ""))
        note = (event_notes or {}).get(p.get("event_id", ""), "")
        ev = p.get("event_label") or p.get("opponent") or ""
        evtxt = f" [{ev}]" if ev else ""
        mktpct = f"{p['implied']:.0%} (devigged)" if not p.get("implied_raw") else f"{p['implied']:.0%} (raw)"
        lines.append(f"{p['side']} {label}{line}{evtxt} @ {p['price']:+.0f} | model {p['model_prob']:.0%} vs market {mktpct}")
        note = p.get("summary") or note
        if note:
            lines.append(f"   {note}")
        lines.append("")
    return push("StatScout Player Props", "\n".join(lines))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "poll":
        print(poll_and_run())
    else:
        print("Usage: python -m statscout.notify.telegram poll")