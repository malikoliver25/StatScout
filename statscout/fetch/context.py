"""Free context fetchers: NOAA weather, Google News RSS, nflverse weekly, CFBD."""
import json
import urllib.request
import xml.etree.ElementTree as ET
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
        pv = _dbmod.cache_get(_dbmod.connect(), dbkey, 1800)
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
        _dbmod.cache_set(_dbmod.connect(), dbkey, period)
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
        pv = _dbmod.cache_get(_dbmod.connect(), f"bsky:{league_key}", 1800)
        if pv is not None:
            _BSKY_CACHE[league_key] = (time.time(), pv)
            return pv
    except Exception:
        pass
    kw_re = re.compile(r"\b(?:" + "|".join(re.escape(k) + r"\b" for k in BSKY_SIGNAL_KW) + r")", re.I)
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
                    if txt and kw_re.search(txt) and len(out) < limit:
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
    _BSKY_CACHE[league_key] = (time.time(), out)
    try:
        from .. import db as _dbmod
        _dbmod.cache_set(_dbmod.connect(), f"bsky:{league_key}", out)
    except Exception:
        pass
    return out
