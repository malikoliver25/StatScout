"""
Alternative Data Fetch Module
Fetches social sentiment, beat reporter NLP, and weather nowcast from free sources.
"""
import asyncio
import json
import re
import urllib.request
import urllib.parse
import feedparser
import html
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from html.parser import HTMLParser
from .. import db as dbmod

# Cache for alternative data
_ALT_DATA_CACHE = {}

def _cached_json(key: str, ttl: int, fn):
    """Cached JSON fetch with TTL."""
    import time
    cached = _ALT_DATA_CACHE.get(key)
    if cached and time.time() - cached[0] < ttl:
        return cached[1]
    try:
        result = fn()
        _ALT_DATA_CACHE[key] = (time.time(), result)
        return result
    except Exception as e:
        print(f"[AlternativeData] Error fetching {key}: {e}")
        return {}


# ============================================================
# Bluesky Social Sentiment (AT Protocol - Free, No Auth for Public)
# ============================================================
BLUESKY_BASE = "https://public.api.bsky.app"

async def _fetch_bluesky_search(query: str, limit: int = 50) -> List[Dict]:
    """Search Bluesky posts using AT Protocol."""
    try:
        url = f"{BLUESKY_BASE}/xrpc/app.bsky.feed.searchPosts"
        params = urllib.parse.urlencode({"q": query, "limit": limit})
        url = f"{url}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode())
            return data.get("posts", [])
    except Exception as e:
        print(f"[Bluesky] Search failed for '{query}': {e}")
        return []


def _analyze_sentiment(text: str) -> float:
    """Simple sentiment analysis using word lists."""
    positive = {"bullish", "bull", "moon", "pump", "surge", "rally", "buy", "long", "green", "profit", "gain", "win", "up", "rise", "high", "strong", "good", "great", "best", "love", "like", "smart", "value", "cheap", "oversold", "undervalued", "steal", "deal", "confidence", "confident", "optimistic"}
    negative = {"bearish", "bear", "dump", "crash", "sell", "short", "red", "loss", "lose", "down", "fall", "drop", "low", "weak", "bad", "worst", "hate", "dislike", "dumb", "overvalued", "overpriced", "scam", "rug", "fear", "scared", "panic", "pessimistic", "bearish"}
    
    words = re.findall(r'\b\w+\b', text.lower())
    pos = sum(1 for w in words if w in positive)
    neg = sum(1 for w in words if w in negative)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


async def social_sentiment(sport: str) -> Dict:
    """Fetch social sentiment from Bluesky/Reddit for a sport."""
    # Try cache first
    cached = _ALT_DATA_CACHE.get(f"social_sentiment:{sport}")
    if cached and time.time() - cached[0] < 1800:
        return cached[1]
    
    # Get team/player keywords for the sport
    keywords = _get_sport_keywords(sport)
    
    all_sentiments = {"teams": {}, "players": {}, "overall": "neutral", "source": "bluesky+reddit"}
    
    # Search Bluesky
    for keyword in keywords[:5]:  # Limit API calls
        posts = await _fetch_bluesky_search(keyword, limit=20)
        for post in posts:
            text = post.get("record", {}).get("text", "")
            sentiment = _analyze_sentiment(text)
            author = post.get("author", {}).get("handle", "unknown")
            # Simple attribution - in production would use NER
            all_sentiments.setdefault("posts", []).append({
                "text": text[:200],
                "sentiment": sentiment,
                "author": author,
                "keyword": keyword,
                "uri": post.get("uri", "")
            })
    
    # Aggregate overall sentiment
    if "posts" in all_sentiments and all_sentiments["posts"]:
        avg_sent = sum(p["sentiment"] for p in all_sentiments["posts"]) / len(all_sentiments["posts"])
        all_sentiments["overall"] = "bullish" if avg_sent > 0.1 else "bearish" if avg_sent < -0.1 else "neutral"
        all_sentiments["score"] = round(avg_sent, 3)
    
    return all_sentiments


def _get_sport_keywords(sport: str) -> List[str]:
    """Get search keywords for a sport."""
    keywords = {
        "basketball_nba": ["NBA", "Lakers", "Warriors", "Celtics", "LeBron", "Curry", "Jokic", "Giannis", "Durant", "Tatum"],
        "basketball_ncaab": ["NCAA", "March Madness", "NCAAB", "college basketball"],
        "americanfootball_nfl": ["NFL", "Chiefs", "Eagles", "Bills", "Cowboys", "Mahomes", "Allen", "Burrow", "Hurts", "Lamar"],
        "americanfootball_ncaaf": ["CFB", "NCAAF", "college football", "Alabama", "Georgia", "Ohio State", "Michigan"],
        "baseball_mlb": ["MLB", "Yankees", "Dodgers", "Astros", "Braves", "Ohtani", "Judge", "Trout", "Acuna"],
        "icehockey_nhl": ["NHL", "Oilers", "Avalanche", "Lightning", "Bruins", "McDavid", "MacKinnon", "Kucherov"],
        "soccer_epl": ["Premier League", "EPL", "Arsenal", "Liverpool", "Man City", "Chelsea", "Tottenham", "Man United", "Haaland", "Salah"],
        "soccer_spain_la_liga": ["La Liga", "Real Madrid", "Barcelona", "Atletico", "Vinicius", "Lewandowski"],
        "soccer_germany_bundesliga": ["Bundesliga", "Bayern Munich", "Dortmund", "Leverkusen", "Kane", "Musiala"],
        "soccer_italy_serie_a": ["Serie A", "Inter Milan", "AC Milan", "Napoli", "Juventus", "Lautaro", "Osimhen"],
        "soccer_france_ligue_one": ["Ligue 1", "PSG", "Marseille", "Monaco", "Lyon", "Mbappe", "Dembele"],
        "soccer_usa_mls": ["MLS", "Inter Miami", "LAFC", "LA Galaxy", "Seattle Sounders", "Messi"],
        "soccer_uefa_champs_league": ["Champions League", "UCL", "Real Madrid", "Man City", "Bayern", "PSG", "Dortmund", "Arsenal"],
        "mma_mixed_martial_arts": ["UFC", "MMA", "Pereira", "Jones", "Strickland", "Volkanovski", "Topuria", "Islam Makhachev"],
        "boxing_boxing": ["Boxing", "Canelo", "Inoue", "Tyson Fury", "Usyk", "Crawford", "Haney"],
    }
    return keywords.get(sport, [sport])


# ============================================================
# Reddit Social Sentiment (Pushshift Archive - Free)
# ============================================================
async def social_sentiment_reddit(sport: str) -> Dict:
    """Fetch social sentiment from Reddit using Pushshift archive."""
    try:
        subreddits = {
            "basketball_nba": ["nba", "nbadiscussion", "nbacirclejerk"],
            "americanfootball_nfl": ["nfl", "fantasyfootball", "nfldraft"],
            "baseball_mlb": ["baseball", "fantasybaseball"],
            "icehockey_nhl": ["hockey", "nhl"],
            "soccer_epl": ["premierleague", "reddevils", "gunners", "liverpoolfc", "coys"],
        }
        subs = subreddits.get(sport, [])
        if not subs:
            return {"teams": {}, "players": {}, "overall": "neutral", "source": "reddit"}
        
        results = {"posts": [], "overall": "neutral", "source": "reddit"}
        for sub in subs[:2]:  # Limit API calls
            try:
                url = f"https://api.pushshift.io/reddit/search/submission/?subreddit={sub}&size=25&sort=desc&sort_type=created_utc"
                req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
                with urllib.request.urlopen(req, timeout=10) as r:
                    data = json.loads(r.read().decode())
                    for post in data.get("data", []):
                        title = post.get("title", "")
                        selftext = post.get("selftext", "")
                        text = f"{title} {selftext}"
                        sentiment = _analyze_sentiment(text)
                        results["posts"].append({
                            "title": title[:200],
                            "sentiment": sentiment,
                            "subreddit": sub,
                            "score": post.get("score", 0),
                            "url": post.get("url", "")
                        })
            except Exception as e:
                print(f"[Reddit] Error for r/{sub}: {e}")
        
        if results["posts"]:
            avg_sent = sum(p["sentiment"] for p in results["posts"]) / len(results["posts"])
            results["overall"] = "bullish" if avg_sent > 0.1 else "bearish" if avg_sent < -0.1 else "neutral"
            results["score"] = round(avg_sent, 3)
        
        return results
    except Exception as e:
        print(f"[Reddit] Error: {e}")
        return {"overall": "neutral", "source": "reddit"}


# ============================================================
# Beat Reporter NLP for Injuries (Free RSS Feeds)
# ============================================================
async def _fetch_rss_feed(url: str) -> List[Dict]:
    """Parse RSS feed for injury news."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            content = r.read().decode()
        feed = feedparser.parse(content)
        return [{"title": entry.get("title", ""), 
                 "summary": entry.get("summary", ""),
                 "link": entry.get("link", ""),
                 "published": entry.get("published", "")} 
                for entry in feed.entries]
    except Exception as e:
        print(f"[RSS] Error fetching {url}: {e}")
        return []


def _extract_injury_info(text: str) -> Optional[Dict]:
    """Extract injury info from text using regex patterns."""
    text_lower = text.lower()
    
    # Injury keywords
    injury_keywords = {
        "out": ["out", "ruled out", "placed on ir", "injured reserve", "season-ending"],
        "questionable": ["questionable", "gt", "game-time decision", "50/50"],
        "probable": ["probable", "likely to play", "expected to play"],
        "doubtful": ["doubtful", "unlikely to play", "unlikely to suit up"],
        "injury": ["injury", "injured", "strain", "sprain", "tear", "fracture", "concussion", 
                   "acl", "mcl", "achilles", "hamstring", "quad", "groin", "ankle", "knee", 
                   "shoulder", "elbow", "wrist", "hand", "foot", "back", "rib", "hip"]
    }
    
    # Player name patterns (simplified)
    player_pattern = r'\b([A-Z][a-z]+ [A-Z][a-z]+)\b'
    
    injury_status = "unknown"
    for status, keywords in injury_keywords.items():
        if any(kw in text_lower for kw in keywords):
            injury_status = status
            break
    
    # Extract player names (simplified)
    players = re.findall(player_pattern, text)
    # Filter common false positives
    players = [p for p in players if len(p.split()) == 2 and 
               not any(w in p.lower() for w in ["the", "and", "for", "with", "from", "team", "coach"])]
    
    injuries = [kw for kw in injury_keywords["injury"] if kw in text_lower]
    
    if injury_status != "unknown" or injuries or players:
        return {
            "status": injury_status,
            "players": players[:5],
            "injuries": injuries[:3],
            "source_text": text[:300]
        }
    return None


async def beat_reporter_nlp(sport: str) -> Dict:
    """Fetch beat reporter NLP injury news for a sport from free RSS feeds."""
    # Team-specific RSS feeds for injury news
    rss_feeds = {
        "basketball_nba": [
            "https://www.espn.com/nba/rss",
            "https://www.cbssports.com/rss/headlines/nba",
            "https://www.nba.com/rss.xml",
        ],
        "americanfootball_nfl": [
            "https://www.espn.com/nfl/rss",
            "https://www.cbssports.com/rss/headlines/nfl",
            "https://www.nfl.com/rss.xml",
        ],
        "americanfootball_ncaaf": [
            "https://www.espn.com/college-football/rss",
            "https://www.cbssports.com/rss/headlines/cfb",
        ],
        "baseball_mlb": [
            "https://www.espn.com/mlb/rss",
            "https://www.cbssports.com/rss/headlines/mlb",
            "https://www.mlb.com/rss",
        ],
        "icehockey_nhl": [
            "https://www.espn.com/nhl/rss",
            "https://www.cbssports.com/rss/headlines/nhl",
        ],
    }
    
    feeds = rss_feeds.get(sport, [])
    if not feeds:
        return {"injuries": [], "news": [], "source": "rss_placeholder"}
    
    all_injuries = []
    all_news = []
    
    for url in feeds[:3]:  # Limit to 3 feeds per sport
        entries = await _fetch_rss_feed(url)
        for entry in entries[:20]:  # Limit entries per feed
            text = f"{entry['title']} {entry['summary']}"
            injury_info = _extract_injury_info(text)
            if injury_info:
                all_injuries.append(injury_info)
            elif any(kw in text.lower() for kw in ["injury", "injured", "out", "questionable", "doubtful", "probable"]):
                all_news.append({
                    "title": entry["title"][:200],
                    "summary": entry["summary"][:300],
                    "link": entry["link"],
                    "published": entry["published"]
                })
    
    return {
        "injuries": all_injuries[:20],
        "news": all_news[:30],
        "source": "rss_feeds"
    }


# ============================================================
# NOAA Weather Nowcast (Free API)
# ============================================================
NOAA_BASE = "https://api.weather.gov"

async def _fetch_noaa_gridpoints(lat: float, lon: float) -> Optional[Dict]:
    """Get NOAA gridpoints for a lat/lon."""
    try:
        url = f"{NOAA_BASE}/points/{lat},{lon}"
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        print(f"[NOAA] Gridpoints error: {e}")
        return None


async def _fetch_noaa_forecast(grid_id: str, grid_x: int, grid_y: int) -> Optional[Dict]:
    """Fetch forecast from NOAA for gridpoint."""
    try:
        url = f"{NOAA_BASE}/gridpoints/{grid_id}/{grid_x},{grid_y}/forecast"
        req = urllib.request.Request(url, headers={"User-Agent": "statscout/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        print(f"[NOAA] Forecast error: {e}")
        return None


# Venue coordinates for major sports venues (lat, lon, name)
VENUE_COORDS = {
    # NFL
    "americanfootball_nfl": {
        "Arrowhead Stadium": (39.0489, -94.4844),
        "Lambeau Field": (44.5013, -88.0622),
        "AT&T Stadium": (32.7473, -97.0945),
        "MetLife Stadium": (40.8136, -74.0745),
        "Lincoln Financial Field": (39.9008, -75.1675),
        "SoFi Stadium": (33.9535, -118.3391),
        "Allegiant Stadium": (36.0909, -115.1833),
        "Caesars Superdome": (29.9507, -90.0827),
        "Ford Field": (42.3400, -83.0456),
        "Gillette Stadium": (42.0910, -71.2643),
        "Hard Rock Stadium": (25.9580, -80.2389),
        "Highmark Stadium": (42.7738, -78.7868),
        "Levi's Stadium": (37.4032, -121.9699),
        "Lumen Field": (47.5952, -122.3316),
        "M&T Bank Stadium": (39.2780, -76.6234),
        "Mercedes-Benz Stadium": (33.7554, -84.4008),
        "MetLife Stadium": (40.8136, -74.0745),
        "NRG Stadium": (29.6847, -95.4107),
        "Northwest Stadium": (38.9077, -76.8645),
        "Paycor Stadium": (39.0964, -84.5161),
        "Raymond James Stadium": (27.9759, -82.5033),
        "SoFi Stadium": (33.9535, -118.3391),
        "Soldier Field": (41.8623, -87.6167),
        "State Farm Stadium": (33.5271, -112.2626),
        "TIAA Bank Field": (30.3235, -81.6373),
        "U.S. Bank Stadium": (44.9739, -93.2584),
    },
    # MLB
    "baseball_mlb": {
        "Fenway Park": (42.3467, -71.0972),
        "Wrigley Field": (41.9484, -87.6553),
        "Yankee Stadium": (40.8296, -73.9262),
        "Dodger Stadium": (34.0739, -118.2400),
        "Oracle Park": (37.7786, -122.3893),
        "Busch Stadium": (38.6226, -90.1928),
        "Truist Park": (33.8907, -84.4677),
        "Citi Field": (40.7571, -73.8458),
        "Oriole Park at Camden Yards": (39.2840, -76.6217),
        "Guaranteed Rate Field": (41.8299, -87.6338),
        "Progressive Field": (41.4959, -81.6852),
        "Comerica Park": (42.3390, -83.0485),
        "Kauffman Stadium": (39.0517, -94.4803),
        "Target Field": (44.9817, -93.2780),
        "LoanDepot Park": (25.7781, -80.2197),
        "Minute Maid Park": (29.7570, -95.3555),
        "Nationals Park": (38.8730, -77.0074),
        "Oracle Park": (37.7786, -122.3893),
        "Petco Park": (32.7073, -117.1573),
        "PNC Park": (40.4469, -80.0057),
        "Rogers Centre": (43.6414, -79.3894),
        "T-Mobile Park": (47.5914, -122.3325),
        "Target Field": (44.9817, -93.2780),
        "Tropicana Field": (27.7683, -82.6534),
        "Wrigley Field": (41.9484, -87.6553),
    },
}

async def weather_nowcast(sport: str) -> Dict:
    """Fetch weather nowcast from NOAA for outdoor sports."""
    # Only for outdoor sports
    outdoor_sports = ["americanfootball_nfl", "americanfootball_ncaaf", 
                      "baseball_mlb", "soccer_epl", "soccer_spain_la_liga",
                      "soccer_germany_bundesliga", "soccer_italy_serie_a",
                      "soccer_france_ligue_one", "soccer_usa_mls", 
                      "soccer_uefa_champs_league"]
    
    if sport not in outdoor_sports:
        return {"indoor": True}
    
    # Get venue coords for the sport
    venues = VENUE_COORDS.get(sport, {})
    if not venues:
        return {"indoor": True}
    
    all_forecasts = {}
    for venue_name, (lat, lon) in list(venues.items())[:5]:  # Limit to 5 venues
        try:
            gridpoints = await _fetch_noaa_gridpoints(lat, lon)
            if not gridpoints:
                continue
            
            props = gridpoints.get("properties", {})
            grid_id = props.get("gridId")
            grid_x = props.get("gridX")
            grid_y = props.get("gridY")
            
            if not all([grid_id, grid_x is not None, grid_y is not None]):
                continue
            
            forecast = await _fetch_noaa_forecast(grid_id, grid_x, grid_y)
            if forecast:
                periods = forecast.get("properties", {}).get("periods", [])
                all_forecasts[venue_name] = periods[:4]  # Next 4 periods
        except Exception as e:
            print(f"[NOAA] Error for {venue_name}: {e}")
    
    return {
        "venues": all_forecasts,
        "source": "NOAA",
        "timestamp": datetime.utcnow().isoformat()
    }


# ============================================================
# Main entry points (wrappers for backward compatibility)
# ============================================================

async def social_sentiment(sport: str) -> Dict:
    """Main entry point for social sentiment - combines Bluesky + Reddit."""
    bluesky_data = await social_sentiment(sport)
    reddit_data = await social_sentiment_reddit(sport)
    
    # Combine
    combined = {
        "teams": {},
        "players": {},
        "overall": "neutral",
        "source": "bluesky+reddit",
        "bluesky": bluesky_data,
        "reddit": reddit_data,
    }
    
    # Aggregate overall sentiment
    scores = []
    if bluesky_data.get("score") is not None:
        scores.append(bluesky_data["score"])
    if reddit_data.get("score") is not None:
        scores.append(reddit_data["score"])
    
    if scores:
        avg = sum(scores) / len(scores)
        combined["overall"] = "bullish" if avg > 0.1 else "bearish" if avg < -0.1 else "neutral"
        combined["score"] = round(avg, 3)
    
    return combined


async def beat_reporter_nlp(sport: str) -> Dict:
    """Main entry point for beat reporter NLP."""
    return await beat_reporter_nlp(sport)


async def weather_nowcast(sport: str) -> Dict:
    """Main entry point for weather nowcast."""
    return await weather_nowcast(sport)


async def social_sentiment_detailed(sport: str) -> Dict:
    """Detailed social sentiment with Bluesky + Reddit breakdown."""
    return await social_sentiment(sport)


async def beat_reporter_nlp_detailed(sport: str) -> Dict:
    """Detailed beat reporter NLP."""
    return await beat_reporter_nlp(sport)


async def weather_nowcast_detailed(sport: str) -> Dict:
    """Detailed weather nowcast."""
    return await weather_nowcast(sport)
