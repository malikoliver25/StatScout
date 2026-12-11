"""Fixture congestion vs team's OWN baseline — free from football-data.co.uk.

Signal: teams playing ≤3 days since prior kickoff (congested) vs their own non-congested
rolling baseline (≥6 days rest). Congested performance vs baseline measured in goals/xG
differential. Used for soccer totals/unders and fade-favorite angles.

Returns {team_abbr: {"congested_perf": float, "baseline_perf": float, "signal": float}}
where signal = (congested_perf - baseline_perf) / baseline_sd, threshold ≤ -0.75 = lean under.
Cached 6h under key `soccer_congestion`.
"""
from .. import db as dbmod
import urllib.request
import csv
import io
from datetime import datetime, timezone, timedelta

_FD_URL = "https://www.football-data.co.uk/mmz4281/2627/E0.csv"  # 2026-27 PL
_HDRS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

# Map FD team names to ESPN abbreviations
_FD_TO_ESPN = {
    "Arsenal": "ARS", "Aston Villa": "AVL", "Bournemouth": "BOU", "Brentford": "BRE",
    "Brighton": "BHA", "Burnley": "BUR", "Chelsea": "CHE", "Crystal Palace": "CRY",
    "Everton": "EVE", "Fulham": "FUL", "Liverpool": "LIV", "Luton": "LUT",
    "Man City": "MCI", "Man United": "MUN", "Newcastle": "NEW", "Nott'm Forest": "NFO",
    "Sheffield United": "SHU", "Tottenham": "TOT", "West Ham": "WHU", "Wolves": "WOL",
    "Leicester": "LEI", "Ipswich": "IPS", "Southampton": "SOU",
}


def _fetch_fd_csv(league_url: str):
    """Fetch and parse football-data.co.uk CSV."""
    try:
        req = urllib.request.Request(league_url, headers=_HDRS)
        with urllib.request.urlopen(req, timeout=15) as r:
            text = r.read().decode("utf-8", errors="replace")
    except Exception:
        return []

    rows = []
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        # Standard FD columns: Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, HS, AS, HST, AST, ...
        try:
            date_str = row.get("Date", "").strip()
            if not date_str:
                continue
            # FD date format: DD/MM/YY
            day, month, year = map(int, date_str.split("/"))
            full_year = 2000 + year if year < 50 else 1900 + year
            match_date = datetime(full_year, month, day, tzinfo=timezone.utc)

            home = row.get("HomeTeam", "").strip()
            away = row.get("AwayTeam", "").strip()
            fthg = int(row.get("FTHG", 0))
            ftag = int(row.get("FTAG", 0))

            rows.append({
                "date": match_date,
                "home": home,
                "away": away,
                "home_goals": fthg,
                "away_goals": ftag,
                "total_goals": fthg + ftag,
            })
        except (ValueError, KeyError):
            continue
    return rows


def _compute_congestion(rows: list, team: str, as_of: datetime) -> dict | None:
    """Compute congested vs baseline performance for a team."""
    # Filter matches for this team before as_of
    team_rows = [r for r in rows if (r["home"] == team or r["away"] == team) and r["date"] < as_of]
    if len(team_rows) < 10:
        return None  # not enough data

    # Sort by date descending
    team_rows.sort(key=lambda r: r["date"], reverse=True)

    # Classify each match as congested (≤3 days since prior kickoff) or baseline (≥6 days)
    congested_goals = []
    baseline_goals = []

    for i, match in enumerate(team_rows):
        is_home = match["home"] == team
        goals = match["home_goals"] if is_home else match["away_goals"]
        conceded = match["away_goals"] if is_home else match["home_goals"]

        # Find prior match
        prior = next((m for m in team_rows if m["date"] < match["date"]), None)
        if not prior:
            continue

        days_rest = (match["date"] - prior["date"]).days

        if days_rest <= 3:
            congested_goals.append({"gf": goals, "ga": conceded, "total": goals + conceded})
        elif days_rest >= 6:
            baseline_goals.append({"gf": goals, "ga": conceded, "total": goals + conceded})

    if len(congested_goals) < 3 or len(baseline_goals) < 5:
        return None  # not enough samples

    import statistics
    cong_avg = statistics.mean(m["total"] for m in congested_goals)
    base_avg = statistics.mean(m["total"] for m in baseline_goals)

    # Standard deviation of baseline
    if len(baseline_goals) >= 2:
        base_sd = statistics.stdev(m["total"] for m in baseline_goals)
    else:
        base_sd = 1.0  # fallback

    signal = (cong_avg - base_avg) / base_sd if base_sd > 0 else 0.0

    return {
        "congested_perf": round(cong_avg, 3),
        "baseline_perf": round(base_avg, 3),
        "signal": round(signal, 3),
        "congested_n": len(congested_goals),
        "baseline_n": len(baseline_goals),
    }


def soccer_congestion(db=None):
    """Return {espn_abbr: {congested_perf, baseline_perf, signal, ...}} for all PL teams.
    Cached 6h. {} on failure.
    """
    if db is None:
        db = dbmod.connect()
    ck = "soccer_congestion"
    try:
        pv = dbmod.cache_get(db, ck, 21600)
        if pv is not None:
            return pv
    except Exception:
        pass

    rows = _fetch_fd_csv(_FD_URL)
    if not rows:
        return {}

    now = datetime.now(timezone.utc)
    out = {}
    for fd_name, espn_abbr in _FD_TO_ESPN.items():
        res = _compute_congestion(rows, fd_name, now)
        if res:
            out[espn_abbr] = res

    try:
        if out:
            dbmod.cache_set(db, ck, out)
    except Exception:
        pass
    return out