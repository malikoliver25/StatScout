"""Free context fetchers: NOAA weather, Google News RSS, Bluesky, Open-Meteo."""
import json
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict
from . import espn




NOAA_CACHE = {}  # (lat, lon) -> (ts, period); grid points are stable per venue, 30min TTL


def noaa_forecast(lat, lon):
    """api.weather.gov, no key. Wind first, then temp/precip. Cached 30min per grid point;
    returns {} on any failure so one bad venue never aborts the slate's rest/travel context."""
    import time as _t
    key = (round(lat, 3), round(lon, 3))
    dbkey = f"noaa:{key[0]}/{key[1]}"  # string key — JSON round-trip of a tuple key would miss
    cached = NOAA_CACHE.get(key)
    if cached and _t.time() - cached[0] < 1800:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, dbkey, 1800)
        if pv is not None:
            NOAA_CACHE[key] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        req = urllib.request.Request(f"https://api.weather.gov/points/{lat},{lon}",
                                     headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            meta = json.loads(r.read().decode())
        grid = meta["properties"]
        import urllib.parse as _up
        fu = _up.urlparse(grid["forecast"])
        if fu.scheme != "https" or fu.hostname != "api.weather.gov":
            return {}
        req = urllib.request.Request(grid["forecast"], headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            fc = json.loads(r.read().decode())
        period = fc["properties"]["periods"][0]
    except Exception:
        return {}
    NOAA_CACHE[key] = (_t.time(), period)
    try:
        from .. import db as _dbmod
        if period:  # never persist an empty result from a caught exception (would be served for the full TTL)
            _dbmod.cache_set(None, dbkey, period)
    except Exception:
        pass
    return period


def google_news_rss(query):
    """Google News RSS search — free, no key, no 24h delay."""
    import urllib.parse
    url = "https://news.google.com/rss/search?q=" + urllib.parse.quote(query) + "&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        root = ET.fromstring(r.read().decode())
    return [{"title": i.findtext("title"), "link": i.findtext("link"), "pubDate": i.findtext("pubDate")}
            for i in root.iter("item")]




RSS_FEEDS = {
    "basketball_nba": ["https://sports.yahoo.com/nba/rss.xml", "https://www.cbssports.com/rss/headlines/nba", "https://theathletic.com/rss/nba"],
    "americanfootball_nfl": ["https://sports.yahoo.com/nfl/rss.xml", "https://www.cbssports.com/rss/headlines/nfl", "https://theathletic.com/rss/nfl"],
    "baseball_mlb": ["https://sports.yahoo.com/mlb/rss.xml", "https://www.cbssports.com/rss/headlines/mlb"],
    "basketball_wnba": ["https://sports.yahoo.com/wnba/rss.xml"],
    "icehockey_nhl": ["https://sports.yahoo.com/nhl/rss.xml", "https://www.cbssports.com/rss/headlines/nhl"],
    "basketball_ncaab": ["https://sports.yahoo.com/ncaab/rss.xml", "https://www.cbssports.com/rss/headlines/ncaab"],
    "americanfootball_ncaaf": ["https://sports.yahoo.com/ncaaf/rss.xml", "https://www.cbssports.com/rss/headlines/ncaaf"],
    # new 2026-11-30 (all verified HTTP 200): soccer + combat get the same RSS treatment as the original 7
    "soccer_epl": ["https://sports.yahoo.com/soccer/rss.xml", "https://www.cbssports.com/rss/headlines/soccer"],
    "soccer_spain_la_liga": ["https://sports.yahoo.com/soccer/rss.xml", "https://www.cbssports.com/rss/headlines/soccer"],
    "soccer_germany_bundesliga": ["https://sports.yahoo.com/soccer/rss.xml", "https://www.cbssports.com/rss/headlines/soccer"],
    "soccer_italy_serie_a": ["https://sports.yahoo.com/soccer/rss.xml", "https://www.cbssports.com/rss/headlines/soccer"],
    "soccer_france_ligue_one": ["https://sports.yahoo.com/soccer/rss.xml", "https://www.cbssports.com/rss/headlines/soccer"],
    "soccer_usa_mls": ["https://sports.yahoo.com/soccer/rss.xml", "https://www.cbssports.com/rss/headlines/soccer"],
    "soccer_uefa_champs_league": ["https://sports.yahoo.com/soccer/rss.xml", "https://www.cbssports.com/rss/headlines/soccer"],
    "mma_mixed_martial_arts": ["https://sports.yahoo.com/mma/rss.xml", "https://www.cbssports.com/rss/headlines/ufc"],
    "boxing_boxing": ["https://sports.yahoo.com/boxing/rss.xml", "https://www.cbssports.com/rss/headlines/boxing"],
}


def league_rss_headlines(league_key, limit=15):
    """Free RSS headlines per league (Yahoo/CBS/Fox), deduped by title."""
    out, seen = [], set()
    for url in RSS_FEEDS.get(league_key, []):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=12) as r:
                root = ET.fromstring(r.read().decode())
        except Exception:
            continue
        for item in root.iter("item"):
            t = (item.findtext("title") or "").strip()
            if t and t not in seen:
                seen.add(t)
                out.append({"title": t, "link": item.findtext("link"), "pubDate": item.findtext("pubDate")})
            if len(out) >= limit:
                return out
    return out




# Bluesky public API (no key). Beat-reporter / team accounts as a fast social feed.
# Only hard availability/minutes/usage signals score; everything else is noise (framework gate).
BSKY = "https://public.api.bsky.app/xrpc"
# beat reporters + team accounts per league (handles, not DIDs — resolved at fetch time)
BSKY_ACCOUNTS = {
    "basketball_nba": ["espn.com", "ShamsBot", "wojespn"],
    "basketball_wnba": ["espn.com", "wnba.com"],  # activates when WNBA season starts (handles verified 200 on bsky)
    "americanfootball_nfl": ["espn.com", "AdamSchefter", "RapSheet", "TomPelissero"],
    "icehockey_nhl": ["espn.com", "TSNBobMcKenzie"],
    "americanfootball_ncaaf": ["espn.com", "PeteThamel"],
    "basketball_ncaab": ["espn.com", "PeteThamel"],
    "baseball_mlb": ["espn.com", "JeffPassan"],
    # new 2026-11-30: soccer + combat beat accounts (public Bluesky API, no key)
    "soccer_epl": ["espn.com", "BBCSoccer", "FabrizioRomano"],
    "soccer_spain_la_liga": ["espn.com", "FabrizioRomano"],
    "soccer_germany_bundesliga": ["espn.com", "FabrizioRomano"],
    "soccer_italy_serie_a": ["espn.com", "FabrizioRomano"],
    "soccer_france_ligue_one": ["espn.com", "FabrizioRomano"],
    "soccer_usa_mls": ["espn.com"],
    "soccer_uefa_champs_league": ["espn.com", "FabrizioRomano"],
    "mma_mixed_martial_arts": ["espn.com", "espnmma", "MMAFighting"],
    "boxing_boxing": ["espn.com"],
}
# hard availability signals only — these map to minutes/availability changes
BSKY_SIGNAL_KW = ("out", "injured", "injury", "surgery", "suspended", "questionable", "doubtful",
                  "ruled out", "load management", "rest", "day-to-day", "gtd", "ir", "ir-lt",
                  "traded", "waived", "10-day", "hardship", "called up", "g league", "g-league",
                  "DNP", "did not play")  # hard availability only — no minute/usage words (too noisy)
_BSKY_CACHE = {}


def bluesky_signals(league_key, limit=25):
    """Pull recent posts from beat/team accounts on Bluesky; return only posts whose text
    matches a hard availability signal keyword. Returns [{author, text, createdAt}].
    Cached 30min. Never a primary metric — feeds the same news_hits gate as RSS."""
    import re, time
    cached = _BSKY_CACHE.get(league_key)
    if cached and time.time() - cached[0] < 1800:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, f"bsky:{league_key}", 1800)
        if pv is not None:
            _BSKY_CACHE[league_key] = (time.time(), pv)
            return pv
    except Exception:
        pass
    kw_re = re.compile(r"\b(?:" + "|".join(re.escape(k) + r"\b" for k in BSKY_SIGNAL_KW) + r")", re.I)
    # cross-sport relevance: espn.com posts all sports; keep only posts naming a team/player in
    # THIS league (else WNBA/NFL noise passes the keyword gate and reads as signal in the ledger)
    try:
        from . import espn as _espn
        _team_words = set()
        for t in (_espn.teams(league_key) or [])[:40]:
            _dn = t.get("team", {}).get("displayName", "")
            _ab = t.get("team", {}).get("abbreviation", "")
            # drop generic city words entirely (new/york/san/los/st) so common words don't match every post
            _city_parts = [p for p in _dn.split()[:-1] if p.lower() not in ("new", "york", "san", "los", "st")]
            for w in re.findall(r"[A-Za-z]{3,}", " ".join(_city_parts + [_dn.split()[-1]])):
                _team_words.add(w.lower())
            if _ab and _ab.lower() not in ("no", "ok", "la", "ny", "st"):
                _team_words.add(_ab.lower())  # skip 2-letter abbreviations that are common words (NO = Pelicans)
        # player last names too — beat posts name players ("LeBron ruled out"), not teams.
        # Skip surnames shared with other sports' stars (e.g. "williams" hits Serena Williams tennis
        # noise) — keep a player word only if it doesn't appear in other leagues' rosters either.
        try:
            # use espn.player_season_stats directly (sibling fetch module — avoids importing main)
            _stopwords = {"smart", "coach", "house", "court", "point", "guard", "alert", "link", "news", "team", "game", "play", "out", "new"}
            _mine = set()
            for _p in (_espn.player_season_stats(league_key) or {}):
                _parts = _p.split()
                if _parts and len(_parts[-1]) >= 5 and _parts[-1].lower() not in _stopwords:
                    _mine.add(_parts[-1].lower())  # >=5 chars + stoplist: drops common-word surnames (smart, ball, fox...)
            _others = set()
            for _lk in [k for k in BSKY_ACCOUNTS if k not in (league_key, "basketball_ncaab")]:  # skip slow NCAAB roster walk (~160s cold); fast leagues suffice for collisions
                if _lk == league_key:
                    continue
                try:
                    for _p in (_espn.player_season_stats(_lk) or {}):
                        _parts = _p.split()
                        if _parts and len(_parts[-1]) >= 5:
                            _others.add(_parts[-1].lower())
                except Exception:
                    continue
            for _w in _mine:
                if _w not in _others:
                    _team_words.add(_w)
            for _p in (_espn.player_season_stats(league_key) or {}):
                _parts = _p.split()
                if len(_parts) >= 2 and len(_parts[0]) >= 5 and _parts[0].lower() not in _stopwords:
                    _team_words.add(_parts[0].lower())  # first names >=5 chars + stoplist
        except Exception:
            pass
        team_re = re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(_team_words, key=len, reverse=True)) + r")\b", re.I) if _team_words else None
    except Exception:
        team_re = None
    out = []

    try:
        for handle in BSKY_ACCOUNTS.get(league_key, [])[:3]:  # cap at 3 accounts/league — each is one HTTP call
            if not handle or not handle.replace('.', '').replace('_', '').isalnum():
                continue  # skip placeholder/non-handle entries
            try:
                url = f"{BSKY}/app.bsky.feed.getAuthorFeed?actor={handle}&limit={limit}&filter=posts_no_replies"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=12) as r:
                    d = json.loads(r.read().decode())
                for item in d.get("feed", []):
                    p = item.get("post", {})
                    txt = (p.get("record", {}).get("text") or "").strip()
                    if txt and kw_re.search(txt) and (team_re is None or team_re.search(txt)) and len(out) < limit:
                        out.append({
                            "author": p.get("author", {}).get("handle", handle),
                            "text": txt[:300],
                            "createdAt": p.get("record", {}).get("createdAt", ""),
                            "source": "bluesky",
                        })
            except Exception:
                continue
    except Exception:
        pass
    if out:
        _BSKY_CACHE[league_key] = (time.time(), out)
        try:
            from .. import db as _dbmod
            _dbmod.cache_set(None, f"bsky:{league_key}", out)
        except Exception:
            pass
    return out


# --- 2026-12-05: Open-Meteo hourly forecast — fills the gaps NOAA's 12h grid periods miss ---
OM_CACHE = {}


def open_meteo_hourly(lat, lon, hours=48):
    """2026-12-05: Open-Meteo free forecast API (no key, no signup) — hourly wind_speed_10m,
    wind_gusts_10m, precipitation_probability, temperature_2m for the next `hours` hours.
    NOAA api.weather.gov returns 12h-period text (no gust/prob fields reliably); Open-Meteo's
    hourly fields are machine-readable and include gusts + precip probability NOAA lacks.
    Cached 30min per grid point. {} on failure."""
    import time as _t
    key = (round(lat, 3), round(lon, 3), hours)
    dbkey = f"om:{key[0]}/{key[1]}/{hours}"
    cached = OM_CACHE.get(key)
    if cached and _t.time() - cached[0] < 1800:
        return cached[1]
    try:
        from .. import db as _dbmod
        pv = _dbmod.cache_get(None, dbkey, 1800)
        if pv is not None:
            OM_CACHE[key] = (_t.time(), pv)
            return pv
    except Exception:
        pass
    try:
        import urllib.parse as _up
        q = _up.urlencode({
            "latitude": lat, "longitude": lon,
            "hourly": "wind_speed_10m,wind_gusts_10m,precipitation_probability,temperature_2m,wind_direction_10m",
            "forecast_hours": hours, "timezone": "UTC",
        })
        req = urllib.request.Request(f"https://api.open-meteo.com/v1/forecast?{q}",
                                     headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode())
        hourly = d.get("hourly") or {}
        out = {
            "times": hourly.get("time") or [],
            "wind_mph": [round(float(w) * 0.621371, 1) for w in (hourly.get("wind_speed_10m") or [])],  # km/h -> mph
            "wind_gust_mph": [round(float(w) * 0.621371, 1) for w in (hourly.get("wind_gusts_10m") or [])],
            "precip_prob": hourly.get("precipitation_probability") or [],
            "temp_f": [round(float(t) * 9 / 5 + 32, 1) for t in (hourly.get("temperature_2m") or [])],  # C -> F
            "wind_dir": hourly.get("wind_direction_10m") or [],
        }
    except Exception:
        return {}
    OM_CACHE[key] = (_t.time(), out)
    try:
        from .. import db as _dbmod
        if out.get("times"):
            _dbmod.cache_set(None, dbkey, out)
    except Exception:
        pass
    return out


def get_context(sport: str) -> Dict:
    """Fetch context data for a sport (rest, travel, altitude, weather).
    Aggregates free sources: NOAA weather, RSS headlines, Bluesky signals.
    Returns dict with keys: weather, headlines, signals, rest_days, travel, altitude.
    """
    import json
    import datetime
    import urllib.request
    import urllib.parse
    from ..secrets import odds_api_keys
    from ..fetch import odds as _odds
    
    try:
        # Get schedule to know venues and game times
        from ..fetch.schedule import get_schedule
        schedule = get_schedule(sport, days_ahead=7)
        
        if not schedule:
            return {
                "weather": {},
                "headlines": [],
                "signals": [],
                "rest_days": {},
                "travel": {},
                "altitude": {},
                "venue_conditions": {},
            }
        
        # Get venues and weather for each game
        weather_data = {}
        for game in schedule[:20]:  # Limit to 20 games
            event_id = game.get("id")
            if not event_id:
                continue
            
            # Try to get venue info from ESPN scoreboard
            try:
                from . import espn as _espn
                espn_event = _espn.scoreboard(sport)
                if espn_event:
                    for ev in espn_event.get("events", []):
                        if event_id in ev.get("id", ""):
                            comp = (ev.get("competitions") or [{}])[0]
                            venue = comp.get("venue", {})
                            if venue:
                                lat = venue.get("address", {}).get("latitude")
                                lon = venue.get("address", {}).get("longitude")
                                if lat and lon:
                                    # Get NOAA weather
                                    from .context import noaa_forecast
                                    weather_data[event_id] = noaa_forecast(float(lat), float(lon))
            except Exception:
                pass
        
        # Get RSS headlines
        from .context import league_rss_headlines
        headlines = league_rss_headlines(sport, limit=20)
        
        # Get Bluesky signals
        from .context import bluesky_signals
        signals = bluesky_signals(sport, limit=20)
        
                # Compute weather_impact per event (0-1: 0 = neutral, 1 = severe impact)
        weather_impact = {}
        for event_id, period in weather_data.items():
            if not period:
                continue
            temp = period.get("temperature")
            wind = period.get("windSpeed")
            precip = period.get("probabilityOfPrecipitation")
            precip = precip.get("value") if isinstance(precip, dict) else precip
            short_forecast = (period.get("shortForecast") or "").lower()
            impact = 0.0
            if wind is not None:
                try:
                    w = float(wind)
                    if w >= 20:
                        impact += 0.30
                    elif w >= 15:
                        impact += 0.20
                    elif w >= 10:
                        impact += 0.10
                except (ValueError, TypeError):
                    pass
            if temp is not None:
                try:
                    t = float(temp)
                    if t <= 32:
                        impact += 0.15
                    elif t >= 95:
                        impact += 0.10
                except (ValueError, TypeError):
                    pass
            if precip is not None:
                try:
                    p = float(precip)
                    if p >= 0.60:
                        impact += 0.20
                    elif p >= 0.30:
                        impact += 0.10
                except (ValueError, TypeError):
                    pass
            if any(kw in short_forecast for kw in ("thunderstorm", "snow", "blizzard", "hail")):
                impact += 0.15
            elif any(kw in short_forecast for kw in ("rain", "showers")):
                impact += 0.05
            weather_impact[event_id] = min(impact, 1.0)

        return {
            "weather": weather_data,
            "weather_impact": weather_impact,
            "headlines": headlines,
            "signals": signals,
            "rest_days": {},  # Would need historical schedule
            "travel": {},
            "altitude": {},
            "venue_conditions": {},
        }
    except Exception as e:
        print(f"[context] get_context error for {sport}: {e}")
        return {
            "weather": {},
            "headlines": [],
            "signals": [],
            "rest_days": {},
            "travel": {},
            "altitude": {},
            "venue_conditions": {},
        }