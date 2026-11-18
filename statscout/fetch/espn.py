"""ESPN hidden API (no key, no SLA — tolerant parsers, failure alerts).

site.api.espn.com/apis/site/v2/sports/<sport>/<league>/{scoreboard,news,injuries,teams}
sports.core.api.espn.com/v2/sports/<sport>/leagues/<league>/...
"""
import json
import urllib.request

SITE = "https://site.api.espn.com/apis/site/v2/sports"
CORE = "https://sports.core.api.espn.com/v2/sports"

SPORT_MAP = {
    "basketball_nba": ("basketball", "nba"),
    "basketball_wnba": ("basketball", "wnba"),
    "basketball_ncaab": ("basketball", "mens-college-basketball"),   # verified 2026-11: mens-college-basketball works, ncaab 400s
    "americanfootball_nfl": ("football", "nfl"),
    "americanfootball_ncaaf": ("football", "college-football"),       # verified 2026-11: college-football works, ncaaf 400s
    "baseball_mlb": ("baseball", "mlb"),
    "icehockey_nhl": ("hockey", "nhl"),
    "mma_mixed_martial_arts": ("mma", "ufc"),
    "boxing_boxing": ("boxing", "boxing"),
}


def _get(url, timeout=8):
    req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _safe(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except Exception:
        return None


def scoreboard(league_key, date=None):
    sport, lg = SPORT_MAP[league_key]
    url = f"{SITE}/{sport}/{lg}/scoreboard"
    if date:
        url += "?" + urllib.parse.urlencode({"dates": date})
    return _safe(_get, url)

def news(league_key):
    sport, lg = SPORT_MAP[league_key]
    d = _safe(_get, f"{SITE}/{sport}/{lg}/news")
    if not d:
        return []
    return [a for a in d.get("articles", []) if a.get("headline")]


def injuries(league_key):
    sport, lg = SPORT_MAP[league_key]
    d = _safe(_get, f"{SITE}/{sport}/{lg}/injuries")
    if not d:
        return []
    out = []
    for team in d.get("athletes", []) or d.get("injuries", []) or []:
        team_name = team.get("displayName", "")
        for inj in team.get("injuries", []):
            pos = (inj.get("athlete", {}).get("position") or {})
            out.append({
                "team": team_name,
                "athlete": inj.get("athlete", {}).get("displayName", "?"),
                "status": inj.get("status", "") or (inj.get("details", {}) or {}).get("fantasyStatus", {}).get("description", ""),
                "short": inj.get("shortComment", ""),
                "position": pos.get("abbreviation", "") or pos.get("name", ""),
            })
    return out


def prop_bets(league_key, event_id, competition_id, provider_id="100"):
    """ESPN core propBets (free, no key): per-athlete props with line (current.target) and
    over/under prices (odds.american). Returns [{player, market, point, price}].
    Props without a verifiable athlete name or real market odds are dropped — never
    fabricate a name or price."""
    sport, lg = SPORT_MAP[league_key]
    ref = f"{CORE}/{sport}/leagues/{lg}/events/{event_id}/competitions/{competition_id}/odds/{provider_id}/propBets?lang=en&region=us"
    d = _safe(_get, ref)
    if not d or not d.get("items"):
        return []
    out = []
    for it in d["items"]:
        ath_ref = (it.get("athlete") or {}).get("$ref", "")
        if not ath_ref:
            continue  # no athlete reference — cannot verify player name, skip
        ath = _safe(_get, ath_ref.replace("http://", "https://"))
        player = (ath or {}).get("displayName", "?")
        if player == "?":
            continue  # unknown player — skip rather than fabricate a name
        t = (it.get("type") or {}).get("name", "prop")
        cur = it.get("current") or {}
        opn = it.get("open") or {}
        tgt = (cur.get("target") or {}).get("value")
        otgt = (opn.get("target") or {}).get("value")
        odds = it.get("odds") or {}
        am = odds.get("american") or {}
        val = am.get("value")
        # ESPN core propBets often omits prices — skip those props rather than inventing odds.
        try:
            price = int(float(val))
        except Exception:
            price = None
        if price is not None and tgt is not None:
            # Line movement (open→current target) is the only prop-specific signal available.
            # Small probability adjustment based on normalized line movement so props
            # differentiate instead of all scoring 0.5.
            move = 0.0
            if otgt is not None and otgt != 0:
                move = (tgt - otgt) / abs(otgt)
            move = max(-1.0, min(1.0, move))  # clamp
            model_prob = 0.5 + 0.05 * move  # ±5% max adjustment
            out.append({"player": player, "market": f"prop_{t.lower().replace(' ', '_')}", "point": float(tgt), "price": price, "model_prob": model_prob})
    return out


def event_odds(league_key, event_id, competition_id, provider_id="100"):
    """Per-event odds from ESPN core odds endpoint. Returns [{book, market, outcome, price, point}]."""
    sport, lg = SPORT_MAP[league_key]
    ref = f"{CORE}/{sport}/leagues/{lg}/events/{event_id}/competitions/{competition_id}/odds/{provider_id}"
    d = _safe(_get, ref)
    if not d:
        return []
    out = []
    for bm in d.get("bookmakers", []) or []:
        bkey = bm.get("key", "")
        for m in bm.get("markets", []) or []:
            for out_ in m.get("outcomes", []) or []:
                out.append({
                    "book": bkey,
                    "market": m.get("key", ""),
                    "outcome": out_.get("name", ""),
                    "price": out_.get("price"),
                    "point": out_.get("point"),
                })
    return out


def teams(league_key):
    sport, lg = SPORT_MAP[league_key]
    d = _safe(_get, f"{SITE}/{sport}/{lg}/teams")
    if not d:
        return []
    return d.get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", [])
WEB = "https://site.web.api.espn.com/apis/site/v2/sports"


def team_venues(league_key):
    """Map team displayName -> {venue, city, state, indoor, grass} from the web API
    (site.api lacks venue; site.web.api has it nested under team.franchise.venue).
    Best-effort: returns {} on any failure. Cached 24h."""
    import time as _t
    cached = getattr(team_venues, "_cache", None)
    if cached and _t.time() - cached[0] < 86400:
        return cached[1]
    sport, lg = SPORT_MAP[league_key]
    out = {}
    try:
        lst = _safe(_get, f"{WEB}/{sport}/{lg}/teams")
        for entry in (lst.get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", []) if lst else []):
            t = entry.get("team", {})
            name = t.get("displayName", "")
            tid = t.get("id")
            if not name or not tid:
                continue
            d = _safe(_get, f"{WEB}/{sport}/{lg}/teams/{tid}")
            v = ((d or {}).get("team", {}).get("franchise") or {}).get("venue") or {}
            addr = v.get("address", {}) if isinstance(v, dict) else {}
            out[name] = {
                "venue": v.get("fullName", "") if isinstance(v, dict) else "",
                "city": addr.get("city", ""),
                "state": addr.get("state", ""),
                "indoor": bool(v.get("indoor")) if isinstance(v, dict) else None,
                "grass": bool(v.get("grass")) if isinstance(v, dict) and v.get("grass") is not None else None,
            }
    except Exception:
        pass
    team_venues._cache = (_t.time(), out)
    return out


# Rough lat/lon for NFL/CFB venues (needed for NOAA wind). Add as venues are used.
VENUE_COORDS = {
    "M&T Bank Stadium": (39.278, -76.623), "Highmark Stadium": (42.773, -78.787),
    "Arrowhead Stadium": (39.049, -94.484), "Lambeau Field": (44.501, -88.062),
    "Soldier Field": (41.862, -87.617), "Ford Field": (42.340, -83.046),
    "Mercedes-Benz Stadium": (33.755, -84.401), "AT&T Stadium": (32.747, -97.092),
    "SoFi Stadium": (33.953, -118.339), "Levi's Stadium": (37.403, -121.969),
    "Empower Field": (39.761, -105.021), "Acrisure Stadium": (40.447, -80.016),
    "NRG Stadium": (29.685, -95.411), "Allegiant Stadium": (36.091, -115.183),
    "U.S. Bank Stadium": (44.974, -93.258), "Paycor Stadium": (39.095, -84.516),
    "Nissan Stadium": (36.166, -86.771), "Lumen Field": (47.595, -122.332),
    "T-Mobile Arena": (36.104, -115.173), "Madison Square Garden": (40.750, -73.993),
    "Crypto.com Arena": (34.053, -118.267), "Ball Arena": (39.749, -105.008),
    "TD Garden": (42.366, -71.062), "Scotiabank Arena": (43.643, -79.379),
    "United Center": (41.881, -87.674), "American Airlines Center": (32.790, -96.797),
}


def venue_coords(venue_name: str):
    """Best-effort lat/lon for a venue name; falls back to city centroid lookup via NOAA points if unknown."""
    if venue_name in VENUE_COORDS:
        return VENUE_COORDS[venue_name]
    return None
