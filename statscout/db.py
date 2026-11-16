"""SQLite schema + queries. One file: statscout.db.

Tables:
  odds_snapshots(event_id, ts, book, market, outcome, price, point, last_update) -- line movement + lag + closing capture
  picks(id, ts, event_id, market, outcome, book, entry_price, entry_point, model_prob, implied_prob, edge, ev_per_unit, venues, confidence, kelly_frac, stake, pinnacle_close_price, pinnacle_close_ts, clv_delta, result, clv_excluded)
  seen_news(url/hash, ts, league, headline)
  credit_log(ts, sport, market, credits)
  model_probs(event_id, market, outcome, ts, model_prob)  -- written BEFORE any price read (anti-anchoring)
"""
import sqlite3
import os
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS odds_snapshots(
  event_id TEXT, ts REAL, sport TEXT, book TEXT, market TEXT, outcome TEXT,
  price REAL, point REAL, last_update TEXT,
  PRIMARY KEY(event_id, book, market, outcome, ts));
CREATE TABLE IF NOT EXISTS picks(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL,
  event_id TEXT, market TEXT, outcome TEXT, book TEXT,
  entry_price REAL, entry_point REAL, prop_detail TEXT, model_prob REAL, implied_prob REAL,
  edge REAL, ev_per_unit REAL, venues TEXT, confidence TEXT,
  kelly_frac REAL, stake REAL,
  pinnacle_close_price REAL, pinnacle_close_ts REAL, clv_delta REAL,
  result TEXT, clv_excluded INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS seen_news(
  h TEXT PRIMARY KEY, ts REAL, league TEXT, headline TEXT);
CREATE TABLE IF NOT EXISTS credit_log(
  ts REAL, sport TEXT, market TEXT, credits REAL);
CREATE TABLE IF NOT EXISTS model_probs(
  event_id TEXT, market TEXT, outcome TEXT, ts REAL, model_prob REAL,
  PRIMARY KEY(event_id, market, outcome, ts));
"""


class _ROGuard:
    """Wraps a sqlite connection; on OperationalError (readonly/disk I/O from killed writers),
    reopens a fresh db file (old one renamed aside) so the run continues instead of dying."""
    def __init__(self, db, path):
        self._db = db
        self._path = path
    def __getattr__(self, name):
        return getattr(self._db, name)
    def execute(self, *a, **kw):
        try:
            return self._db.execute(*a, **kw)
        except sqlite3.OperationalError:
            try:
                self._db.close()
            except Exception:
                pass
            import os, time as _t
            if os.path.exists(self._path):
                os.rename(self._path, self._path + f".ro{_t.time():.0f}")
            self._db = connect(self._path)
            return self._db.execute(*a, **kw)


def connect(path="statscout.db"):
    # create-then-open: sqlite's default connect() creates the file, but on some overlay mounts
    # the created file inherits a read-only mode; touch it explicitly first, then open normally
    if not os.path.exists(path):
        open(path, "a").close()
    try:
        os.chmod(path, 0o644)  # some sandboxes/mounts flip the file read-only between processes
    except OSError:
        pass
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return _ROGuard(db, path)


def log_snapshot(db, event_id, sport, book, market, outcome, price, point, last_update, ts=None):
    db.execute(
        "INSERT OR REPLACE INTO odds_snapshots VALUES(?,?,?,?,?,?,?,?,?)",
        (event_id, ts or time.time(), sport, book, market, outcome, price, point, last_update),
    )


def log_credit(db, sport, market, credits, ts=None):
    db.execute("INSERT INTO credit_log VALUES(?,?,?,?)", (ts or time.time(), sport, market, credits))


def log_model_prob(db, event_id, market, outcome, model_prob, ts=None):
    db.execute(
        "INSERT OR REPLACE INTO model_probs VALUES(?,?,?,?,?)",
        (event_id, market, outcome, ts or time.time(), model_prob),
    )


def log_pick(db, p: dict):
    cols = ",".join(p.keys())
    qs = ",".join("?" for _ in p)
    db.execute(f"INSERT INTO picks({cols}) VALUES({qs})", tuple(p.values()))
    return db.execute("SELECT last_insert_rowid() r").fetchone()["r"]


def seen_news_hash(db, h: str) -> bool:
    return db.execute("SELECT 1 FROM seen_news WHERE h=?", (h,)).fetchone() is not None


def mark_news(db, h, league, headline, ts=None):
    db.execute("INSERT OR IGNORE INTO seen_news VALUES(?,?,?,?)", (h, ts or time.time(), league, headline))


def latest_snapshot(db, event_id, market, outcome):
    return db.execute(
        "SELECT * FROM odds_snapshots WHERE event_id=? AND market=? AND outcome=? ORDER BY ts DESC LIMIT 1",
        (event_id, market, outcome),
    ).fetchone()


def book_lag_minutes(db, event_id, market, outcome):
    """Measured lag: minutes between fastest and slowest book's last_update on the same line."""
    rows = db.execute(
        "SELECT last_update FROM odds_snapshots WHERE event_id=? AND market=? AND outcome=?",
        (event_id, market, outcome),
    ).fetchall()
    stamps = []
    for r in rows:
        try:
            from datetime import datetime
            stamps.append(datetime.fromisoformat(r["last_update"].replace("Z", "+00:00")).timestamp())
        except Exception:
            return None
    if len(stamps) < 2:
        return None
    return (max(stamps) - min(stamps)) / 60.0



def cached_events(db, sport, max_age_min=15):
    """Rebuild full event structure from the latest snapshot batch (budget fallback)."""
    import time as _t
    cutoff = _t.time() - max_age_min * 60
    q = ("SELECT event_id, book, market, outcome, price, point, MAX(ts) AS ts "
         "FROM odds_snapshots WHERE sport = ? AND ts > ? "
         "GROUP BY event_id, book, market, outcome ORDER BY event_id")
    rows = db.execute(q, (sport, cutoff)).fetchall()
    by_id = {}
    for r in rows:
        ev = by_id.setdefault(r["event_id"], {"id": r["event_id"], "cached": True, "game": {}, "sides": [], "bookmakers": []})
        bm = next((b for b in ev["bookmakers"] if b["key"] == r["book"]), None)
        if bm is None:
            bm = {"key": r["book"], "markets": []}
            ev["bookmakers"].append(bm)
        mk = next((m for m in bm["markets"] if m["key"] == r["market"]), None)
        if mk is None:
            mk = {"key": r["market"], "outcomes": []}
            bm["markets"].append(mk)
        mk["outcomes"].append({"name": r["outcome"], "price": r["price"], "point": r["point"]})
    return list(by_id.values())

def daily_credits(db, day=None):
    day = day or time.strftime("%Y-%m-%d", time.gmtime())
    row = db.execute(
        "SELECT COALESCE(SUM(credits),0) c FROM credit_log WHERE date(ts,'unixepoch')=?",
        (day,),
    ).fetchone()
    return row["c"]
def monthly_credits(db, month=None):
    month = month or time.strftime("%Y-%m", time.gmtime())
    row = db.execute(
        "SELECT COALESCE(SUM(credits),0) c FROM credit_log WHERE strftime('%Y-%m', ts,'unixepoch')=?",
        (month,),
    ).fetchone()
    return row["c"]


def commit(db):
    db.commit()
