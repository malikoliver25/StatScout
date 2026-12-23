"""Per-book CLV tests — verifies per_book_clv() routes volume to positive-CLV books."""
import sqlite3
from statscout import db as dbmod
from statscout.engine import clv as clv_mod


def _make_picks(db):
    """Insert graded picks with CLV deltas across books."""
    db.execute("DELETE FROM picks")
    db.execute("DELETE FROM meta")
    rows = [
        # fanduel: positive CLV (beat close)
        ("fanduel", 2.0), ("fanduel", 1.5), ("fanduel", -0.5),
        # draftkings: negative CLV
        ("draftkings", -1.5), ("draftkings", -2.0),
        # betmgm: barely positive
        ("betmgm", 0.5), ("betmgm", 0.5),
    ]
    for i, (book, delta) in enumerate(rows):
        db.execute(
            "INSERT INTO picks (ts, event_id, market, outcome, entry_price, result, clv_delta, clv_excluded, book, units, sport) "
            "VALUES (1, 'e%d', 'h2h', 'A', -110, 'win', ?, 0, ?, 1.0, 'basketball_nba')" % i,
            (delta, book),
        )
    db.commit()


def test_per_book_clv_routes_to_positive_books():
    """Books with positive CLV sort first; negative-CLV books sort last."""
    con = dbmod.connect(":memory:")
    dbmod.init_schema(con)
    _make_picks(con)
    out = clv_mod.per_book_clv(con, min_n=1)
    books = list(out.keys())
    # fanduel (avg ~1.0) and betmgm (0.5) ahead of draftkings (-1.75)
    assert books.index("fanduel") < books.index("draftkings")
    assert books.index("betmgm") < books.index("draftkings")
    assert out["fanduel"]["clv_pct"] == 2 / 3  # 2 of 3 wins
    assert out["draftkings"]["clv_pct"] == 0.0  # 0 of 2 wins
    assert out["fanduel"]["n"] == 3
    assert out["draftkings"]["n"] == 2


def test_per_book_clv_min_n_filters():
    """Books below min_n are excluded."""
    con = dbmod.connect(":memory:")
    dbmod.init_schema(con)
    _make_picks(con)
    out = clv_mod.per_book_clv(con, min_n=3)
    # fanduel has 3 (>=3), draftkings 2 (<3), betmgm 2 (<3)
    assert "fanduel" in out
    assert "draftkings" not in out
    assert "betmgm" not in out
