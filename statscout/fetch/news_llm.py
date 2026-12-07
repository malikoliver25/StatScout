"""2026-12-07: Laya pilot — LLM-scored news, RUN-LOCAL ONLY, never in CI.

Design (per advisory: CPU latency makes runner inference pointless):
- score_news() is meant to be called from a local dev box, batched over many events,
  results persisted via dbmod.cache_set under 'laya_news:<event_id>:<day>'.
- On the Actions runner the env flag STATSCOUT_LAYA=1 is never set, so
  attach_laya_scores() is a no-op there and roster_news uses the regex score only.
- Even locally: 20s timeout per event, regex score always computed and stored
  alongside (A/B in the ledger: picks table gains laya_* columns? no — we store
  both in fetch_cache and log them; grading joins on pick row's stored ctx).

Zero Odds-API credits: pure text in, probability out.
"""
import os
import time

LAYA_TTL = 6 * 3600  # cache per event per 6h window
TIMEOUT_S = 20
MAX_HEADLINES = 12

# typed questions asked per event (single forward pass, batched by laya)
QUESTIONS = [
    ("any_out", "yesno", "Does the text state that any key player is ruled OUT or will not play in this game?"),
    ("doubtful", "yesno", "Does the text say any key player is doubtful, questionable, or game-time decision?"),
    ("injury_line_move", "yesno", "Does the text say the betting line moved because of an injury?"),
    ("source_credibility", "score", "Rate the credibility of the news sources cited: 1 (anonymous rumor) to 5 (official team/league statement)."),
]

_AGENT = None


def _enabled() -> bool:
    return os.environ.get("STATSCOUT_LAYA", "") == "1"


def _load():
    """Lazy-load the laya agent once per process. Returns None on any failure."""
    global _AGENT
    if _AGENT is not None:
        return _AGENT or None
    if not _enabled():
        return None
    try:
        import laya  # pip install laya — heavy dep, local-only
        _AGENT = laya.load("convaiinnovations/laya")
    except Exception as e:
        print(f"LAYA load failed (regex fallback will be used): {type(e).__name__}: {e}")
        _AGENT = False
    return _AGENT or None


def score_news(db, event_id: str, event_label: str, headlines: list[str]) -> dict | None:
    """Score one event's news text with Laya. Returns {'any_out': p, ...} or None.

    Cached in fetch_cache key 'laya_news:<event_id>:<yyyymmddhh>' for LAYA_TTL.
    Never raises. Returns None if laya is unavailable/disabled/timeout — caller
    falls back to the regex score.
    """
    if not _enabled() or not headlines:
        return None
    import datetime as _dt
    day_key = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d%H")
    cache_key = f"laya_news:{event_id}:{day_key}"
    try:
        from .. import db as dbmod
        hit = dbmod.cache_get(db, cache_key, LAYA_TTL)
        if hit:
            return hit
    except Exception:
        pass
    agent = _load()
    if agent is None:
        return None
    state = (f"Game: {event_label}\n" + "\n".join(f"- {h}" for h in headlines[:MAX_HEADLINES]))
    t0 = time.monotonic()
    try:
        qs = [{"type": t, "name": n, "question": q} for n, t, q in QUESTIONS]
        # laya API: agent.decide(state, questions) -> {name: {"value": ..., "prob": ...}}
        res = agent.decide(state, qs) if hasattr(agent, "decide") else agent(state, qs)
        out = {}
        for n, _, _ in QUESTIONS:
            r = (res or {}).get(n) or {}
            v = r.get("prob", r.get("value"))
            if isinstance(v, (int, float)):
                out[n] = round(float(v), 4)
        if time.monotonic() - t0 > TIMEOUT_S:
            return None
        try:
            from .. import db as dbmod
            dbmod.cache_set(db, cache_key, out)
        except Exception:
            pass
        return out or None
    except Exception as e:
        print(f"LAYA decide failed for {event_label}: {type(e).__name__} (regex fallback)")
        return None


def attach_laya_scores(db, events: list[dict], ctx: dict) -> int:
    """2026-12-07 pilot: run Laya over each event's fresh news and stash the probs on ctx
    as ctx['laya_news'][event_id]. No-op unless STATSCOUT_LAYA=1 (local runs only —
    CPU latency ~0.2-0.6s/question on 4 cores makes this wrong for the 20-min CI runner).
    Returns count of events scored. Zero Odds-API credits.
    """
    if not _enabled():
        return 0
    news_items = ctx.get("news_items") or []
    headlines = [(a.get("headline") or a.get("title") or "") for a in news_items[:MAX_HEADLINES]]
    headlines = [h for h in headlines if h]
    if not headlines:
        return 0
    ctx.setdefault("laya_news", {})
    n = 0
    for ev in events:
        eid = ev.get("id") or ev.get("event_id")
        if not eid:
            continue
        label = ev.get("label") or ev.get("name") or str(ev.get("teams", ""))
        r = score_news(db, eid, label, headlines)
        if r:
            ctx["laya_news"][eid] = r
            n += 1
    return n
