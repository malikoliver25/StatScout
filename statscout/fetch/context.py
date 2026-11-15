"""Free context fetchers: NOAA weather, Google News RSS, nflverse weekly, CFBD."""
import json
import urllib.request
import xml.etree.ElementTree as ET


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


RSS_FEEDS = {
    "basketball_nba": ["https://sports.yahoo.com/nba/rss.xml", "https://www.cbssports.com/rss/headlines/nba"],
    "americanfootball_nfl": ["https://sports.yahoo.com/nfl/rss.xml", "https://www.cbssports.com/rss/headlines/nfl"],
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
