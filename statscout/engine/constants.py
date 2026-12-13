"""
Shared constants for StatScout engine - EXACT COPY from score.py
"""
from typing import Dict

# Team divisions by sport - EXACT COPY from score.py
_DIVISIONS = {
    "basketball_nba": {"BOS":"Atlantic","BKN":"Atlantic","NYK":"Atlantic","PHI":"Atlantic","TOR":"Atlantic","CHI":"Central","CLE":"Central","DET":"Central","IND":"Central","MIL":"Central","ATL":"Southeast","CHA":"Southeast","MIA":"Southeast","ORL":"Southeast","WAS":"Southeast","DEN":"Northwest","MIN":"Northwest","OKC":"Northwest","POR":"Northwest","UTA":"Northwest","GSW":"Pacific","LAC":"Pacific","LAL":"Pacific","PHX":"Pacific","SAC":"Pacific","DAL":"Southwest","HOU":"Southwest","MEM":"Southwest","NOP":"Southwest","SAS":"Southwest"},
    "americanfootball_nfl": {"BUF":"AFC East","MIA":"AFC East","NE":"AFC East","NYJ":"AFC East","BAL":"AFC North","CIN":"AFC North","CLE":"AFC North","PIT":"AFC North","HOU":"AFC South","IND":"AFC South","JAX":"AFC South","TEN":"AFC South","DEN":"AFC West","KC":"AFC West","LV":"AFC West","LAC":"AFC West","DAL":"NFC East","NYG":"NFC East","PHI":"NFC East","WAS":"NFC East","CHI":"NFC North","DET":"NFC North","GB":"NFC North","MIN":"NFC North","ATL":"NFC South","CAR":"NFC South","NO":"NFC South","TB":"NFC South","ARI":"NFC West","LAR":"NFC West","SF":"NFC West","SEA":"NFC West"},
    "icehockey_nhl": {"BOS":"Atlantic","BUF":"Atlantic","DET":"Atlantic","FLA":"Atlantic","MTL":"Atlantic","OTT":"Atlantic","TBL":"Atlantic","TOR":"Atlantic","CAR":"Metropolitan","CBJ":"Metropolitan","NJD":"Metropolitan","NYI":"Metropolitan","NYR":"Metropolitan","PHI":"Metropolitan","PIT":"Metropolitan","WSH":"Metropolitan","CHI":"Central","COL":"Central","DAL":"Central","MIN":"Central","NSH":"Central","STL":"Central","UTA":"Central","WPG":"Central","ANA":"Pacific","CGY":"Pacific","EDM":"Pacific","LAK":"Pacific","SJS":"Pacific","SEA":"Pacific","VAN":"Pacific","VGK":"Pacific"},
    "baseball_mlb": {"BAL":"AL East","BOS":"AL East","NYY":"AL East","TB":"AL East","TOR":"AL East","CWS":"AL Central","CLE":"AL Central","DET":"AL Central","KC":"AL Central","MIN":"AL Central","HOU":"AL West","LAA":"AL West","OAK":"AL West","SEA":"AL West","TEX":"AL West","ATL":"NL East","MIA":"NL East","NYM":"NL East","PHI":"NL East","WSN":"NL East","CHC":"NL Central","CIN":"NL Central","MIL":"NL Central","PIT":"NL Central","STL":"NL Central","ARI":"NL West","COL":"NL West","LAD":"NL West","SD":"NL West","SF":"NL West"},
}

CATEGORIES = ["matchup", "context", "roster_news", "market_clv"]

# ---- gap fix 2: rest/travel context weights ----
REST_PENALTY = {
    0: 0.075,   # back-to-back — halved 2026-12-10: rest advantage 49.2% ATS 1999-2025 (CI spans 50%) = priced, not an edge
    1: 0.04,    # 1 day rest
    2: 0.015,   # 2 days rest
}


def _abbr(name):
    """Best-effort team abbreviation from a display name (last token upper) or name_map value."""
    import re as _re
    m = _re.search(r"\(([A-Z]{2,4})\)", str(name))
    if m: return m.group(1)
    return str(name).split()[-1].upper() if name else ""


def trend_gate_ok(checks: list[bool]) -> bool:
    """8-point trend checklist; >=6 of 8 pass AND first two (sample size, repeatability) pass, else scores zero."""
def trend_gate_ok(checks: list[bool]) -> bool:
    """8-point trend checklist; >=6 of 8 pass AND first two (sample size, repeatability) pass, else scores zero."""
    return sum(checks) >= 6 and all(checks[:2])


def _get_home_field_advantage(sport: str) -> float:
    """League-specific home field advantage."""
    hfa_map = {
        "americanfootball_nfl": 0.03,
        "basketball_nba": 0.05,
        "basketball_ncaab": 0.04,
        "baseball_mlb": 0.02,
        "icehockey_nhl": 0.03,
        "americanfootball_ncaaf": 0.04,
        "basketball_ncaab": 0.05,
        "basketball_wnba": 0.04,
        "icehockey_nhl": 0.03,
        "soccer_epl": 0.03,
        "soccer_spain_la_liga": 0.03,
        "soccer_germany_bundesliga": 0.03,
        "soccer_italy_serie_a": 0.03,
        "soccer_france_ligue_one": 0.03,
        "soccer_usa_mls": 0.03,
        "soccer_uefa_champs_league": 0.03,
    }
    return hfa_map.get(sport, 0.03)