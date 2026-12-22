"""Win-rate dashboard — weekly per-market win rate report for public-facing stats.

Used to show customers a transparent, auditable record of pick performance
across markets. Nothing is hidden: win rate, units, CLV, and market health.

Example output:

    NFL Spreads: 12-8 (60.0%), CLV +1.2%
    NBA Props: 23-17 (57.5%), CLV +0.8%
    NBA Totals: 9-11 (45.0%), CLV -0.3%   <- pause this market
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

from statscout import db as dbmod


def win_rate_report(db, lookback_days: int = 30):
    """Build a per-market win rate report from graded picks and prop_picks.

    Returns a list of dicts sorted by win_rate desc:
        {"market": str, "games": int, "wins": int, "losses": int,
         "win_rate": float, "units": float, "clv": float}
    """
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    lookback = (datetime.datetime.now(datetime.timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    agg: dict[str, dict] = defaultdict(lambda: {"wins": 0, "losses": 0, "units": 0.0, "clv": 0.0, "clv_n": 0})

    for table in ("picks", "prop_picks"):
        try:
            rows = db.execute(
                f"""
                SELECT market,
                       SUM(CASE WHEN result = 'win' THEN 1 ELSE 0 END) AS wins,
                       SUM(CASE WHEN result = 'loss' THEN 1 ELSE 0 END) AS losses,
                       COALESCE(SUM(units), 0) AS units,
                       COALESCE(SUM(clv_delta), 0) AS clv_sum,
                       COUNT(CASE WHEN clv_delta IS NOT NULL THEN 1 END) AS clv_n
                FROM {table}
                WHERE result IS NOT NULL AND result != 'void'
                  AND date(ts, 'unixepoch') >= ?
                  AND date(ts, 'unixepoch') <= ?
                GROUP BY market
                """,
                (lookback, today),
            ).fetchall()
        except Exception:
            continue
        for r in rows:
            mkt = r["market"] if isinstance(r, dict) else r[0]
            if not mkt:
                continue
            wins = int(r["wins"] if isinstance(r, dict) else r[1] or 0)
            losses = int(r["losses"] if isinstance(r, dict) else r[2] or 0)
            units = float(r["units"] if isinstance(r, dict) else r[3] or 0)
            clv_sum = float(r["clv_sum"] if isinstance(r, dict) else r[4] or 0)
            clv_n = int(r["clv_n"] if isinstance(r, dict) else r[5] or 0)
            a = agg[mkt]
            a["wins"] += wins
            a["losses"] += losses
            a["units"] += units
            a["clv_sum"] += clv_sum
            a["clv_n"] += clv_n

    report = []
    for mkt, a in agg.items():
        games = a["wins"] + a["losses"]
        if games == 0:
            continue
        wr = a["wins"] / games
        clv = a["clv_sum"] / a["clv_n"] if a["clv_n"] else 0.0
        report.append(
            {
                "market": mkt,
                "games": games,
                "wins": a["wins"],
                "losses": a["losses"],
                "win_rate": round(wr, 3),
                "units": round(a["units"], 2),
                "clv": round(clv, 3),
            }
        )
    return sorted(report, key=lambda x: -x["win_rate"])


def format_report(report) -> str:
    """Format the win-rate report as a human-readable string."""
    lines = []
    for r in report:
        status = ""
        if r["games"] >= 10 and r["win_rate"] < 0.45:
            status = "   <- PAUSE (negative CLV / low win rate)"
        elif r["games"] >= 10 and r["win_rate"] >= 0.55:
            status = "   <- STRONG"
        lines.append(
            f"{r['market']:28s} {r['wins']:>3d}-{r['losses']:<3d} "
            f"({r['win_rate']:.1%})  CLV {r['clv']:+.2f}  {r['units']:+.1f}u{status}"
        )
    if not lines:
        return "No graded picks in lookback window."
    return "\n".join(lines)


def paused_markets(db) -> list[str]:
    """Return markets paused by CLV (from DB meta set by the grading loop)."""
    val = dbmod.meta_get(db, "clv_paused_markets") or ""
    return [x.strip() for x in val.split(",") if x.strip()]


def generate(db, lookback_days: int = 30) -> str:
    """Full dashboard text: win-rate report + paused markets."""
    report = win_rate_report(db, lookback_days=lookback_days)
    paused = paused_markets(db)
    lines = ["=== StatScout Win-Rate Dashboard (last {} days) ===".format(lookback_days),
             format_report(report),
             ""]
    if paused:
        lines.append("Paused markets (negative CLV): " + ", ".join(paused))
    else:
        lines.append("No markets currently paused.")
    return "\n".join(lines)