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
                print(f"telegram: HTTP {e.code} {body} (attempt {attempt+1})")
                if e.code == 429:
                    try:
                        import json as _j
                        _t.sleep(int(_j.loads(body).get("parameters", {}).get("retry_after", 2)) + 1)
                    except Exception:
                        _t.sleep(3)
                else:
                    break  # non-429 4xx won't fix themselves
            except Exception as e:
                print(f"telegram: error {type(e).__name__} {e} (attempt {attempt+1})")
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
    elif p.get("market") == "spreads":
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
    out = f"{p['side']} — {mkt}{line}{evtxt} @ {p['price']:+.0f} | win {p['model_prob']:.0%} vs mkt {mktpct} | edge {p['edge']:+.1%}{juice_txt}. {why}."
    if p.get("live"):
        out += " [LIVE in-play]"
    if p.get("fallback_no_edge"):
        out += " [NO-EDGE-FLOOR fallback]"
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
        lines.append(f"{p['side']} {label}{line}{evtxt} @ {p['price']:+.0f} | model {p['model_prob']:.0%} vs market {mktpct}")
        note = p.get("summary") or note
        if note:
            lines.append(f"   {note}")
        lines.append("")
    return push("StatScout Player Props", "\n".join(lines))
