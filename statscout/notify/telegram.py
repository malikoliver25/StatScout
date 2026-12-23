import os
import urllib.error
import urllib.parse
import urllib.request

from ..secrets import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
from .compliance import compliance_gate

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
            # 2026-12-09 (swarm3 ops #1): priority was accepted but never sent — p<=2 goes silent
            # (disable_notification); p>=5 alerts are Telegram's loud path by default.
            **({"disable_notification": "true"} if priority <= 2 else {}),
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
                    print(f"telegram: status {r.status} (attempt {attempt+1})", flush=True)
            except urllib.error.HTTPError as e:
                body = e.read().decode()[:200]
                from ..utils import redact as _red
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
                from ..utils import redact as _red
                print(f"telegram: error {type(e).__name__} {_red(str(e))} (attempt {attempt+1})")
            if attempt < 2:
                _t.sleep(1.1)  # stay under Telegram ~1 msg/s per-chat rate limit
        if not sent:
            ok = False
    return ok


def fmt_pick(p: dict) -> str:
    """Full detailed block: team/player + market(+line), win%, edge bar, all context tags,
    followed by a 2-3 sentence summary on a new line."""
    mkt = _mkt_label(p.get("market", "h2h"))
    _pt = p.get("point")
    if _pt is not None:
        try:
            _pt = float(_pt)
        except (TypeError, ValueError):
            _pt = None
    if _pt is None:
        line = ""
    elif "spread" in p.get("market", ""):
        line = f" {_pt:+.1f}"  # signed: +10.5 vs -10.5 are different bets
    else:
        line = f" {format(_pt, '.1f').rstrip('0').rstrip('.')}"  # totals have no sign
    # Show ALL fired context reasons (split by " | "), no truncation
    why = " | ".join((p.get("reason") or "model vs market").split(" | "))
    ev = p.get("event_label") or p.get("_teams") or ""
    evtxt = f" [{ev}]" if ev else ""
    # Handle both 'implied' (legacy) and 'implied_prob' (DB column) keys
    implied_val = p.get("implied") if p.get("implied") is not None else p.get("implied_prob", 0)
    from ..engine.odds_math import breakeven_pct as _be
    mktpct = f"{implied_val:.0%} (devigged)" if not p.get("implied_raw") else f"{implied_val:.0%} (raw, single-sided)"
    # _entry is defined below; compute juice from it first
    juice = p.get("_overround_pct")  # stored as percent (score.py:714 multiplies by 100); guard against a raw fraction leaking in
    juice_txt = f" | juice {juice * 100:.1f}%" if (juice is not None and juice <= 1.0) else (f" | juice {juice:.1f}%" if juice is not None else "")
    # spreads: model_prob is P(cover); totals: P(over) for Over sides, P(under)=1-P(over) for Under; else P(win)
    if "total" in p.get("market", ""):
        win_label = "under" if str(p.get("side", "")).lower() == "under" else "over"
    else:
        win_label = "cover" if "spread" in p.get("market", "") else "win"
    # Map 'side' to 'outcome' if needed
    p['side'] = p.get('side') or p.get('outcome', '')
    _entry = p.get("best_price") or p.get("entry_price") or p.get("price", 0)
    _edge = max(0.0, min(1.0, p.get('edge', 0)))
    _ebar = "🟩" * int(round(_edge * 10))
    _be_pct = _be(_entry) if _entry else 0.0  # break-even win% at this price
    _book = p.get("best_price_book") or ""
    out = f"{p['side']} — {mkt}{line}{evtxt} @ {_entry:+.0f} [{_book}] | {win_label} {p['model_prob']:.0%} vs mkt {mktpct} (be {_be_pct:.0%}) | edge {p['edge']:+.1%} {_ebar}{juice_txt}. {why}."
    # Model info
    _model = p.get("model_version") or p.get("model_name")
    if _model:
        out += f" [model: {_model}]"
    # per-pick CLV vs Pinnacle close (when a close snapshot exists) and line movement since open
    _close = p.get("_close_price")
    if _close is not None and _entry:
        from ..engine.clv import clv_delta as _clv_delta
        _d = _clv_delta(_entry, _close, p.get("market", "h2h"), p.get("point"), p.get("_close_point"), side=p.get("side", ""))
        if _d is not None:
            # 2026-12-03: clv_delta is CENTS for h2h and POINTS for spreads/totals — do NOT *100 it
            # as a percent (entry +107 vs close -106 rendered as "CLV +21300%"). Render in the
            # delta's own unit.
            _m = p.get("market", "h2h")
            out += f" [CLV {_d:+.1f}pt]" if _m in ("spreads", "totals") else f" [CLV {_d:+.0f}c]"
    _open = p.get("_open_price")
    if _open is not None and _entry and _open != _entry:
        out += f" [line {_open:+.0f}->{_entry:+.0f}]"
    _ctx = p.get("ctx") or {}
    _lag = _ctx.get("steam_lag_min")
    if _lag is not None and _lag < 120:
        out += f" [steam lag {_lag:.0f}min]"
    _pp = (_ctx.get("public_betting_pct") or {}).get(p.get("event_id")) or {}
    _side_team = p.get("side_team") or p.get("side") or ""
    _teams = [t for t in (p.get("_teams") or p.get("event_label") or "").split(" vs ") if t]
    if _pp:
        # 2026-12-09: per-market rows — select this pick's market; totals/prop sides read
        # home=Over / away=Under. Legacy flat maps still work via the fallback.
        _pmkt = (p.get("market_key") or p.get("market") or "h2h")
        _prow = _pp.get({"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(_pmkt, _pmkt)) if isinstance(_pp, dict) else None
        if _prow is None and isinstance(_pp, dict) and any(k in _pp for k in ("home", "away")):
            _prow = _pp
        _prow = _prow or {}
        _st_l = str(_side_team or "").lower()
        if _pmkt in ("totals", "team_totals") or _st_l in ("over", "o", "under", "u") or (p.get("market") or "").startswith("player_"):
            _pct = _prow.get("home") if _st_l in ("over", "o") else _prow.get("away")
        elif len(_teams) == 2:
            _pct = _prow.get("away") if _side_team == _teams[1] else _prow.get("home")
        else:
            _pct = None
        if _pct is not None:
            out += f" [public {_pct:.0%} on this side{' — fade risk' if _pct >= 0.80 else ''}]"
    if p.get("live"):
        out += " [LIVE in-play]"
    if p.get("key_number"):
        out += " [KEY-NUMBER line]"
    if p.get("clv_tier"):
        out += " [CLV+]"
    if p.get("alt_lines"):
        out += " | alts: " + ", ".join(f"{a['book']} {a.get('point'):+.1f} @ {a['price']:+.0f}" for a in p["alt_lines"])
    if p.get("top3_books"):
        out += " | books: " + ", ".join(f"{b} {v:+.0f}" for b, v in p["top3_books"])
    if p.get("best_key_alt"):
        _b = p["best_key_alt"]
        out += f" | key alt: {_b.get('point'):+.1f} @ {_b.get('price'):+.0f} on {_b.get('book')} (key {_b.get('key_number')})"
    if p.get("single_book_fallback"):
        out += " [single-book fallback]"
    # 2-3 sentence summary on a new line (not inline)
    if p.get("summary"):
        out += f"\n   {p['summary']}"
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


def digest(picks: list[dict], fallback: bool = False) -> bool:
    if not picks:
        return True   # nothing to send: not a failure
    # repeated league headers IN RANK ORDER: a header prints every time the league changes, so
    # top-to-bottom reading follows config rank_by (default: win_prob then edge)
    _hdr = "StatScout picks (FALLBACK — free odds source, ranked by win%, then edge):" if fallback else "StatScout picks (ranked by win%, then edge):"
    parts = [_hdr]
    _last_sport = None
    for p in picks:
        s = (p.get("sport") or "other").replace("_", " ").upper()
        if s != _last_sport:
            parts.append(f"\n== {s} ==")
            _last_sport = s
        parts.append(fmt_pick(p))
    _text, _blocked, _reasons = compliance_gate("\n\n".join(parts))
    if _blocked:
        return False
    return push("StatScout picks", _text)


def dfs_digest(props: list[dict], event_notes: dict | None = None, rank_by: str = "win_prob", fallback: bool = False) -> bool:
    """DFS section: player props ranked by edge or model_prob per rank_by config, each followed by its event's context note.
    Full detailed format: edge bar, model vs market, CLV, line move, public %, steam lag, key number, alt lines, top books, summary on new line."""
    if not props:
        return True   # nothing to send: not a failure
    # rank_by can be "edge", "win_prob", or "win_prob_edge" (default)
    _is_edge = rank_by == "edge"
    _rank_label = "edge" if _is_edge else "win%"
    _fb = "FALLBACK — free odds source, " if fallback else ""
    lines = [f"StatScout Player Props ({_fb}ranked by {_rank_label}, then {'win%' if _is_edge else 'edge'}):"]
    _last_sport = None
    for p in props:
        s = (p.get("sport") or "other").replace("_", " ").upper()
        if s != _last_sport:
            lines.append(f"\n== {s} ==")
            _last_sport = s
        pt = p.get("point")
        line = f" {format(pt, '.1f').rstrip('0').rstrip('.')}" if pt is not None else ""
        label = _mkt_label(p.get("market", ""))
        note = (event_notes or {}).get(p.get("event_id", ""), "")
        ev = p.get("event_label") or p.get("opponent") or ""
        evtxt = f" [{ev}]" if ev else ""
        mktpct = f"{p['implied']:.0%} (devigged)" if not p.get("implied_raw") else f"{p['implied']:.0%} (raw)"
        live_tag = " [LIVE in-play]" if p.get("live") else ""
        # Edge bar
        _edge = max(0.0, min(1.0, p.get('edge', 0)))
        _ebar = "🟩" * int(round(_edge * 10))
        # Juice
        juice = p.get("_overround_pct")
        juice_txt = f" | juice {juice * 100:.1f}%" if (juice is not None and juice <= 1.0) else (f" | juice {juice:.1f}%" if juice is not None else "")
        _prop_side = str(p.get("side", "")).lower()
        _prop_mkt = p.get("market", "")
        if _prop_mkt.startswith("player_") or _prop_mkt in ("totals", "team_totals"):
            _prop_label = "under" if _prop_side in ("under", "u") else "over"
        elif "spread" in _prop_mkt:
            _prop_label = "cover"
        else:
            _prop_label = "win"
        lines.append(f"{p['side']} {label}{line}{evtxt} @ {(p.get('best_price') or p['price']):+.0f} | {_prop_label} {p['model_prob']:.0%} vs market {mktpct} | edge {_edge:+.1%} {_ebar}{juice_txt}{live_tag}")
        # Model info
        _model = p.get("model_version") or p.get("model_name")
        if _model:
            lines.append(f"   [model: {_model}]")
        # CLV
        _close = p.get("_close_price")
        _entry = p.get("best_price") or p.get("price", 0)
        if _close is not None and _entry:
            from ..engine.clv import clv_delta as _clv_delta
            _d = _clv_delta(_entry, _close, p.get("market", "h2h"), p.get("point"), p.get("_close_point"), side=p.get("side", ""))
            if _d is not None:
                _m = p.get("market", "h2h")
                lines.append(f"   [CLV {_d:+.1f}pt]" if _m in ("spreads", "totals", "team_totals") or _m.startswith("player_") else f"   [CLV {_d:+.0f}c]")
        # Line move
        _open = p.get("_open_price")
        if _open is not None and _entry and _open != _entry:
            lines.append(f"   [line {_open:+.0f}->{_entry:+.0f}]")
        # Steam lag
        _ctx = p.get("ctx") or {}
        _lag = _ctx.get("steam_lag_min")
        if _lag is not None and _lag < 120:
            lines.append(f"   [steam lag {_lag:.0f}min]")
        # Public betting %
        _pp = (_ctx.get("public_betting_pct") or {}).get(p.get("event_id")) or {}
        _side_team = p.get("side_team") or p.get("side") or ""
        _teams = [t for t in (p.get("_teams") or p.get("event_label") or "").split(" vs ") if t]
        if _pp:
            _pmkt = (p.get("market_key") or p.get("market") or "h2h")
            _prow = _pp.get({"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(_pmkt, _pmkt)) if isinstance(_pp, dict) else None
            if _prow is None and isinstance(_pp, dict) and any(k in _pp for k in ("home", "away")):
                _prow = _pp
            _prow = _prow or {}
            _st_l = str(_side_team or "").lower()
            if _pmkt in ("totals", "team_totals") or _st_l in ("over", "o", "under", "u") or (p.get("market") or "").startswith("player_"):
                _pct = _prow.get("home") if _st_l in ("over", "o") else _prow.get("away")
            elif len(_teams) == 2:
                _pct = _prow.get("away") if _side_team == _teams[1] else _prow.get("home")
            else:
                _pct = None
            if _pct is not None:
                lines.append(f"   [public {_pct:.0%} on this side{' — fade risk' if _pct >= 0.80 else ''}]")
        # Key number
        if p.get("key_number"):
            lines.append("   [KEY-NUMBER line]")
        if p.get("clv_tier"):
            lines.append("   [CLV+]")
        # Alt lines
        if p.get("alt_lines"):
            lines.append("   | alts: " + ", ".join(f"{a['book']} {a.get('point'):+.1f} @ {a['price']:+.0f}" for a in p["alt_lines"]))
        # Top 3 books
        if p.get("top3_books"):
            lines.append("   | books: " + ", ".join(f"{b} {v:+.0f}" for b, v in p["top3_books"]))
        # Best key alt
        if p.get("best_key_alt"):
            _b = p["best_key_alt"]
            lines.append(f"   | key alt: {_b.get('point'):+.1f} @ {_b.get('price'):+.0f} on {_b.get('book')} (key {_b.get('key_number')})")
        if p.get("single_book_fallback"):
            lines.append("   [single-book fallback]")
        # 2-3 sentence summary on a new line
        note = p.get("summary") or note
        if note:
            lines.append(f"   {note}")
        lines.append("")
    _text, _blocked, _reasons = compliance_gate("\n".join(lines))
    if _blocked:
        return False
    return push("StatScout Player Props", _text)


def parlay_digest(parlays: list[dict], teaser: dict | None = None, fallback: bool = False) -> bool:
    """Parlays section: ranked by win% then EV. SGP legs flagged + haircut shown.
    Full detailed format: each parlay has legs + summary on new line.
    Wong teaser (6pt, crosses 3 and 7 on every leg) appended when present."""
    if not parlays and not teaser:
        return True
    _fb = "FALLBACK — free odds source, " if fallback else ""
    lines = [f"StatScout Parlays ({_fb}ranked by win%, then EV, SGP legs haircut):"]
    for p in parlays:
        tag = " [SGP haircut]" if p.get("same_game") else ""
        _leagues = "+".join(s.replace("_", " ").upper() for s in p.get("sports") or [])
        if _leagues:
            tag += f" [{_leagues}]"
        leg_txt = " + ".join(
            f"{c['side']} {_mkt_label(c.get('market','h2h'))}" + (f" {c['point']:+.1f}" if c.get("point") is not None else "")
            + f" @{(c.get('best_price') or c['price']):+.0f}" + (f" [{c.get('event_label') or ''}]" if c.get("event_label") else "")
            for c in p["legs"]
        )
        lines.append(f"win {p['model_prob']:.0%} | EV {p.get('ev', 0)*100:+.1f}% | payout {p['payout_decimal']:.2f}x | stake {p.get('stake', 0):.2f}u{tag}")
        lines.append(f"   {leg_txt}")
        # 2-3 sentence summary on a new line
        if p.get("summary"):
            lines.append(f"   {p['summary']}")
        lines.append("")
    if teaser:
        lines.append(f"Wong 6pt teaser ({len(teaser['legs'])} legs, payout {teaser['payout']:.2f}x):")
        for c, ln in zip(teaser["legs"], teaser["lines"]):
            teased = ln + 6 if ln > 0 else ln - 6
            lines.append(f"   {c['side']} {teased:+.1f} @{(c.get('best_price') or c['price']):+.0f} [{c.get('event_label') or ''}]")
        lines.append("")
    _text, _blocked, _reasons = compliance_gate("\n".join(lines))
    if _blocked:
        return False
    return push("StatScout Parlays", _text)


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
        from ..utils import redact as _red
        print(f"telegram api {method}: {type(e).__name__} {_red(str(e))}")
        return None


# ============================================================
# Agent Alert System
# ============================================================

def send_alert(title: str, message: str, priority: int = 3) -> bool:
    """Send a generic alert to Telegram.
    
    Args:
        title: Alert title
        message: Alert message body
        priority: 1=low, 2=normal, 3=high, 4=urgent
    """
    priority_emoji = {1: "ℹ️", 2: "📢", 3: "⚠️", 4: "🚨"}.get(priority, "📢")
    text = f"{priority_emoji} <b>{title}</b>\n\n{message}"
    return push("StatScout Alert", text)


def send_agent_alert(agent_name: str, event_type: str, message: str, 
                     priority: int = 3, details: dict = None) -> bool:
    """Send an agent-specific alert.
    
    Opt-in via STATSCOUT_AGENT_ALERTS=1; otherwise silent so daily runs
    don't spam Telegram with agent startup chatter.
    
    Args:
        agent_name: Name of the agent (e.g., "PortfolioManager", "LineWatcher")
        event_type: Type of event (started, stopped, error, alert, milestone)
        message: Human-readable message
        priority: 1=low, 2=normal, 3=high, 4=urgent
        details: Optional dict of additional details
    """
    if os.getenv("STATSCOUT_AGENT_ALERTS") != "1":
        return False
    event_emoji = {
        "started": "🟢",
        "stopped": "🔴", 
        "paused": "⏸️",
        "resumed": "▶️",
        "error": "🔴",
        "alert": "⚠️",
        "milestone": "🎯",
        "warning": "⚠️",
        "info": "ℹ️",
    }.get(event_type, "📢")
    
    priority_emoji = {1: "ℹ️", 2: "📢", 3: "⚠️", 4: "🚨"}.get(priority, "📢")
    
    text = f"{priority_emoji} Agent {event_emoji} {event_type.title()}\n"
    text += f"Agent: {agent_name}\n"
    text += f"Message: {message}\n"
    
    if details:
        text += "\nDetails:\n"
        for k, v in details.items():
            text += f"  - {k}: {v}\n"
    
    return push(f"StatScout Agent: {agent_name}", text)


def send_steam_alert(sport: str, market: str, team: str, 
                     line_before: float, line_after: float,
                     public_pct: float = None, sharp_side: str = None) -> bool:
    """Send steam/RLM alert."""
    direction = "📈" if line_after > line_before else "📉"
    text = f"📊 <b>Steam/RLM Alert</b>\n"
    text += f"<b>Sport:</b> {sport}\n"
    text += f"<b>Market:</b> {market}\n"
    text += f"<b>Team:</b> {team}\n"
    text += f"<b>Line:</b> {line_before:+.1f} → {line_after:+.1f} {direction}\n"
    
    if public_pct is not None:
        text += f"<b>Public %:</b> {public_pct:.0%}\n"
    if sharp_side:
        text += f"<b>Sharp Side:</b> {sharp_side}\n"
    
    return push("StatScout Steam Alert", text)


def send_injury_alert(sport: str, team: str, player: str, 
                      status: str, impact: str = None) -> bool:
    """Send injury alert."""
    text = f"🏥 <b>Injury Alert</b>\n"
    text += f"<b>Sport:</b> {sport}\n"
    text += f"<b>Team:</b> {team}\n"
    text += f"<b>Player:</b> {player}\n"
    text += f"<b>Status:</b> {status}\n"
    if impact:
        text += f"<b>Impact:</b> {impact}\n"
    
    return push("StatScout Injury Alert", text)


def send_line_move_alert(sport: str, market: str, team: str,
                         old_line: float, new_line: float,
                         move_size: float, time_elapsed: str = None) -> bool:
    """Send significant line movement alert."""
    direction = "📈" if new_line > old_line else "📉"
    text = f"📉 <b>Line Move Alert</b>\n"
    text += f"<b>Sport:</b> {sport}\n"
    text += f"<b>Market:</b> {market}\n"
    text += f"<b>Team:</b> {team}\n"
    text += f"<b>Move:</b> {old_line:+.1f} → {new_line:+.1f} ({move_size:+.1f}) {direction}\n"
    if time_elapsed:
        text += f"<b>Time:</b> {time_elapsed}\n"
    
    return push("StatScout Line Move", text)


def send_portfolio_alert(event_type: str, message: str,
                         portfolio_value: float = None,
                         daily_pnl: float = None,
                         drawdown: float = None,
                         priority: int = 3) -> bool:
    """Send portfolio/risk alert."""
    priority_emoji = {1: "ℹ️", 2: "📢", 3: "⚠️", 4: "🚨"}.get(priority, "📢")
    text = f"{priority_emoji} <b>Portfolio {event_type}</b>\n\n{message}\n"
    
    if portfolio_value is not None:
        text += f"\n<b>Portfolio:</b> {portfolio_value:.2f}u"
    if daily_pnl is not None:
        text += f" | <b>Daily P&L:</b> {daily_pnl:+.2f}u"
    if drawdown is not None:
        text += f" | <b>Drawdown:</b> {drawdown:.1%}"
    
    return push("StatScout Portfolio", text)


def send_backtest_alert(strategy: str, metric: str, value: float,
                       threshold: float = None, passed: bool = None) -> bool:
    """Send backtest validation alert."""
    status = "✅ PASSED" if passed else ("❌ FAILED" if passed is False else "📊 RESULT")
    text = f"📊 <b>Backtest {status}</b>\n"
    text += f"<b>Strategy:</b> {strategy}\n"
    text += f"<b>Metric:</b> {metric}\n"
    text += f"<b>Value:</b> {value:.4f}\n"
    if threshold is not None:
        text += f"<b>Threshold:</b> {threshold:.4f}\n"
    
    return push("StatScout Backtest", text)


