"""Free context fetchers: NOAA weather, Google News RSS, nflverse weekly, CFBD."""
import json
import urllib.request
import xml.etree.ElementTree as ET
from . import espn


def http_get(url, timeout=15, tries=2):
    """Shared HTTP GET with timeout + one retry on 5xx/timeout. Returns text or None."""
    import time
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (statscout)"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode()
        except Exception as e:
            last = e
            code = getattr(e, "code", None)
            if code is not None and 400 <= code < 500:
                return None  # 4xx = don't retry
            time.sleep(min(2 ** i, 5))
    return None


NOAA_CACHE = {}  # (lat, lon) -> (ts, period); grid points are stable per venue, 30min TTL


def noaa_forecast(lat, lon):
    """api.weather.gov, no key. Wind first, then temp/precip. Cached 30min per grid point;
    returns {} on any failure so one bad venue never aborts the slate's rest/travel context."""
    import time as _t
    key = (round(lat, 3), round(lon, 3))
    cached = NOAA_CACHE.get(key)
    if cached and _t.time() - cached[0] < 1800:
        return cached[1]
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


EXTRA_DATA_URLS = {
    # verified 2026-11, all free, no key
    "nflverse_pbp_2025": "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2025.parquet",
    "nflverse_pbp_2024": "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2024.csv",
    "538_nba_allelo": "https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-elo/nbaallelo.csv",
    "538_nba_raptor": "https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-raptor/historical_RAPTOR_by_team.csv",
}


def fetch_url(url, dest, timeout=60):
    """Download a free data file into data/ (gitignored). Returns path or None."""
    import os
    os.makedirs("data", exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(dest, "wb") as f:
            f.write(r.read())
        return dest
    except Exception:
        return None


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


def nflverse_weekly(cache_path="data/nflverse"):
    """Weekly nflverse download (raw GitHub CSVs / parquet). Placeholder: download pointers."""
    import os
    os.makedirs(cache_path, exist_ok=True)
    # pbp: https://github.com/nflverse/nflverse-data/releases (parquet). Download on schedule, cache locally.
    return cache_path


def cfbd_lines(year, week, bearer):
    """CollegeFootballData free key: 1,000 calls/mo."""
    url = f"https://api.collegefootballdata.com/lines?year={year}&week={week}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {bearer}"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def combined_news(league_key: str, limit: int = 30) -> list[dict]:
    """Merge ESPN news + Yahoo/CBS/Fox RSS headlines for a league, deduped by title.
    Returns list of {title, link, pubDate, source} dicts."""
    items = []
    seen = set()
    for a in (espn.news(league_key) or []):
        t = (a.get("headline") or a.get("title") or "").strip()
        if t and t not in seen:
            seen.add(t)
            items.append({"title": t, "link": a.get("link"), "pubDate": a.get("pubDate"), "source": "espn"})
        if len(items) >= limit:
            return items
    for n in league_rss_headlines(league_key, limit=limit):
        t = (n.get("title") or "").strip()
        if t and t not in seen:
            seen.add(t)
            items.append({"title": t, "link": n.get("link"), "pubDate": n.get("pubDate"), "source": "rss"})
        if len(items) >= limit:
            return items
    return items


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
    return out
