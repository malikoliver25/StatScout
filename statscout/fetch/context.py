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


def noaa_forecast(lat, lon):
    """api.weather.gov, no key. Wind first, then temp/precip."""
    req = urllib.request.Request(f"https://api.weather.gov/points/{lat},{lon}",
                                 headers={"User-Agent": "statscout/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        meta = json.loads(r.read().decode())
    grid = meta["properties"]
    req = urllib.request.Request(grid["forecast"], headers={"User-Agent": "statscout/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        fc = json.loads(r.read().decode())
    return fc["properties"]["periods"][0]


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
