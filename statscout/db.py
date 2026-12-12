"""SQLite schema + queries. One file: statscout.db."""
import os
import sqlite3
import time
import datetime

SCHEMA = """
CREATE TABLE IF NOT EXISTS odds_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    book TEXT NOT NULL,
    market TEXT NOT NULL,
    outcome TEXT NOT NULL,
    price REAL,
    point REAL,
    last_update TEXT,
    commence_time TEXT,
    ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS credit_log (
    ts REAL NOT NULL,
    sport TEXT NOT NULL,
    market TEXT NOT NULL,
    credits REAL NOT NULL,
    day TEXT  -- UTC calendar day of ts; written at insert so daily_credits* can index-scan instead of date(ts) full scans
);
CREATE TABLE IF NOT EXISTS picks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    event_id TEXT NOT NULL,
    event_label TEXT,
    side_role TEXT,
    market TEXT NOT NULL,
    outcome TEXT NOT NULL,
    book TEXT NOT NULL,
    entry_price REAL,
    entry_point REAL,
    model_prob REAL,
    implied_prob REAL,
    edge REAL,
    ev_per_unit REAL,
    venues TEXT,
    confidence TEXT,
    kelly_frac REAL,
    stake REAL DEFAULT 0,
    units REAL DEFAULT 0,
    pinnacle_close_price REAL,
    pinnacle_close_ts REAL,
    model_version TEXT,
    category_scores TEXT,
    sport TEXT,
    clv_delta REAL,
    result TEXT,
    result_graded_ts REAL,
    clv_excluded INTEGER DEFAULT 0,
    paper INTEGER DEFAULT 0
);  -- picks paper=1 = kill-list shadow row: graded for evidence but excluded from calibration/CLV/bankroll queries
CREATE TABLE IF NOT EXISTS prop_picks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    side TEXT NOT NULL,
    market TEXT NOT NULL,
    price REAL,
    point REAL,
    confidence TEXT,
    model_prob REAL,
    implied_prob REAL,
    edge REAL,
    ev_per_unit REAL,
    category_scores TEXT,
    pinnacle_close_price REAL,
    pinnacle_close_ts REAL,
    clv_delta REAL,
    stake REAL DEFAULT 0,
    result TEXT,
    result_graded_ts REAL,
    units REAL DEFAULT 0,
    clv_excluded INTEGER DEFAULT 0,
    min_at_pick REAL,
    paper INTEGER DEFAULT 0
);  -- prop_picks paper=1 = kill-list shadow row (props_off_sports); graded, excluded from prop ledger queries
CREATE TABLE IF NOT EXISTS seen_news (
    h TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    league TEXT,
    headline TEXT
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS fetch_cache (
    k TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_snap_event_ts ON odds_snapshots(event_id, ts);
CREATE INDEX IF NOT EXISTS idx_snap_sport_ts ON odds_snapshots(sport, ts);
CREATE INDEX IF NOT EXISTS idx_snap_ev_mkt_out ON odds_snapshots(event_id, market, outcome, ts);
CREATE INDEX IF NOT EXISTS idx_snap_dedupe ON odds_snapshots(event_id, book, market, outcome, price, point, ts);
CREATE INDEX IF NOT EXISTS idx_picks_result ON picks(result);
CREATE INDEX IF NOT EXISTS idx_picks_version ON picks(model_version);
CREATE INDEX IF NOT EXISTS idx_picks_dedup ON picks(event_id, market, outcome, ts);
CREATE INDEX IF NOT EXISTS idx_credit_ts ON credit_log(ts);
CREATE INDEX IF NOT EXISTS idx_credit_day ON credit_log(day);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    sport TEXT NOT NULL,
    market TEXT NOT NULL,
    event_id TEXT NOT NULL,
    event_label TEXT,
    alert_type TEXT NOT NULL,   -- line_move | price_move | disagreement | opening_vs_close | watchlist_hit
    side TEXT NOT NULL,
    point REAL,
    price REAL,
    prev_price REAL,
    prev_point REAL,
    move_bps REAL,
    sportsbook TEXT,
    sent INTEGER DEFAULT 0,
    ts_sent REAL
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts);
CREATE INDEX IF NOT EXISTS idx_alerts_unsent ON alerts(sent, ts);
CREATE INDEX IF NOT EXISTS idx_alerts_event ON alerts(event_id, market, side, ts);

-- New tables for advanced features
CREATE TABLE IF NOT EXISTS execution_orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    market TEXT NOT NULL,
    side TEXT NOT NULL,
    price REAL,
    point REAL,
    stake REAL,
    model_prob REAL,
    implied_prob REAL,
    edge REAL,
    status TEXT NOT NULL,
    book TEXT,
    book_order_id TEXT,
    error TEXT,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_execution_orders_event ON execution_orders(event_id);
CREATE INDEX IF NOT EXISTS idx_execution_orders_status ON execution_orders(status);

CREATE TABLE IF NOT EXISTS data_quality_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    source TEXT NOT NULL,
    details TEXT,
    timestamp TEXT NOT NULL,
    acknowledged INTEGER DEFAULT 0,
    resolved INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_dq_alerts_type ON data_quality_alerts(alert_type);
CREATE INDEX IF NOT EXISTS idx_dq_alerts_resolved ON data_quality_alerts(resolved);

CREATE TABLE IF NOT EXISTS social_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    platform TEXT NOT NULL,
    content TEXT,
    author TEXT,
    author_followers INTEGER,
    posted_at TEXT,
    entities TEXT,
    sentiment REAL,
    volume INTEGER,
    sport TEXT,
    entities_mentioned TEXT,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_social_signals_sport ON social_signals(sport);
CREATE INDEX IF NOT EXISTS idx_social_signals_platform ON social_signals(platform);

CREATE TABLE IF NOT EXISTS backtest_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    start_date TEXT,
    end_date TEXT,
    total_picks INTEGER,
    wins INTEGER,
    losses INTEGER,
    pushes INTEGER,
    win_rate REAL,
    roi REAL,
    sharpe REAL,
    max_drawdown REAL,
    calmar REAL,
    brier REAL,
    log_loss REAL,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_backtest_run ON backtest_results(run_id);

-- Weather table for alternative data
CREATE TABLE IF NOT EXISTS weather (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    venue_id TEXT NOT NULL,
    venue_name TEXT NOT NULL,
    sport TEXT NOT NULL,
    temperature_f REAL,
    wind_mph REAL,
    wind_direction INTEGER,
    humidity REAL,
    precipitation_prob REAL,
    condition TEXT,
    is_dome INTEGER DEFAULT 0,
    forecast_time TEXT NOT NULL,
    source TEXT,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_weather_venue ON weather(venue_id, forecast_time);
CREATE INDEX IF NOT EXISTS idx_weather_sport ON weather(sport);

-- Injuries table for alternative data
CREATE TABLE IF NOT EXISTS injuries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    player_name TEXT NOT NULL,
    team TEXT NOT NULL,
    sport TEXT NOT NULL,
    status TEXT NOT NULL,
    injury_type TEXT,
    body_part TEXT,
    expected_return TEXT,
    source TEXT,
    confidence REAL,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_injuries_player ON injuries(player_name, team);
CREATE INDEX IF NOT EXISTS idx_injuries_sport ON injuries(sport);
"""

def prune(db, days=7):
    """Delete snapshots older than `days` — the Actions cache restores the db across runs, so
    odds_snapshots grows unbounded without this. picks/credit_log are the ledger: never pruned.
    Runs at most once per UTC day (meta timestamp); skips quietly on lock contention."""
    import time as _t
    today = time.strftime("%Y-%m-%d", time.gmtime())
    if meta_get(db, "pruned_day") == today:
        return
    cutoff = _t.time() - days * 86400
    try:
        db.execute("DELETE FROM odds_snapshots WHERE ts < ?", (cutoff,))
        # compaction: beyond the retention window, keep only the NEWEST row per distinct line —
        # 27k+ superseded duplicates (same event/book/market/outcome/price/point logged repeatedly)
        # are dead weight that opening_snapshot/latest_snapshot never read (they ORDER BY ts).
        # Events referenced by picks are never touched.
        db.execute("""
            DELETE FROM odds_snapshots WHERE ts < ? AND id NOT IN (
                SELECT MAX(id) FROM odds_snapshots
                WHERE ts < ?
                GROUP BY event_id, book, market, outcome, price, point
            ) AND event_id NOT IN (SELECT DISTINCT event_id FROM picks)
        """, (cutoff, cutoff))
        db.execute("DELETE FROM seen_news WHERE ts < ?", (cutoff,))
        db.execute("DELETE FROM fetch_cache WHERE ts < ?", (cutoff,))  # persisted fetch caches ride the same 7-day prune
        db.execute("DELETE FROM alerts WHERE ts < ?", (cutoff,))  # alerts ride the same 7-day prune
        meta_set(db, "pruned_day", today)
        db.commit()
        # bound WAL growth: between daily prunes the -wal file can grow to tens of MB; a
        # TRUNCATE checkpoint after the deletes keeps the Actions cache entry (which includes
        # -wal/-shm) small and the VACUUM INTO artifact fast.
        try:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.OperationalError:
            pass
    except sqlite3.OperationalError:
        pass


def connect(path=None):
    """create-then-open: sqlite's default connect() creates the file, but on some overlay mounts
    the created file inherits a read-only mode; touch it explicitly first, chmod it writable,
    then open normally. Default path is anchored to the repo root so cli works from any cwd."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "statscout.db")
    if not os.path.exists(path):
        open(path, "a").close()
    os.chmod(path, 0o644)  # cache-restored files can arrive read-only; we need to write
    db = sqlite3.connect(path, timeout=30)  # busy timeout: concurrent cron + manual cli must not lock each other out
    try:
        db.execute("PRAGMA journal_mode=WAL")  # needs exclusive access briefly; skip if another process holds the db
        db.execute("PRAGMA wal_autocheckpoint=1000")  # bound WAL growth between manual checkpoints
    except sqlite3.OperationalError:
        pass
    db.row_factory = sqlite3.Row
    init_schema(db)
    return db


def init_schema(db):
    """Create all tables if DB is fresh (first Actions run). Also adds the credit_log.day
    column on pre-existing DBs BEFORE the idx_credit_day index is created — CREATE TABLE /
    CREATE INDEX IF NOT EXISTS never add columns, so an old 4-column credit_log would crash
    executescript here on every connect()."""
    db.executescript(SCHEMA.replace(
        "CREATE INDEX IF NOT EXISTS idx_credit_day ON credit_log(day);", ""
    ))
    ccols = [r["name"] for r in db.execute("PRAGMA table_info(credit_log)").fetchall()]
    if "day" not in ccols:
        db.execute("ALTER TABLE credit_log ADD COLUMN day TEXT")
        db.execute("UPDATE credit_log SET day = strftime('%Y-%m-%d', ts, 'unixepoch') WHERE day IS NULL")
    db.execute("CREATE INDEX IF NOT EXISTS idx_credit_day ON credit_log(day)")
    db.commit()
    prune(db)


def log_snapshot(db, event_id, sport, book, market, outcome, price, point, last_update, commence_time=None, ts=None):
    # dedupe on the actual line (price IS ? AND point IS ?), not last_update: the API bumps
    # last_update on every fetch even when the line didn't move (13.5k of 17.8k keys had
    # last_update states > price/point states), so keying on last_update still rewrote every row.
    if price is not None or point is not None:
        row = db.execute(
            "SELECT 1 FROM odds_snapshots WHERE event_id=? AND book=? AND market=? AND outcome=? AND price IS ? AND point IS ? ORDER BY ts DESC LIMIT 1",
            (event_id, book, market, outcome, price, point),
        ).fetchone()
        if row:
            return
    db.execute(
        "INSERT INTO odds_snapshots VALUES(NULL,?,?,?,?,?,?,?,?,?,?)",
        (event_id, sport, book, market, outcome, price, point, last_update, commence_time, ts or time.time()),
    )

def log_credit(db, sport, market, credits, ts=None):
    if db is None:
        db = _shared_db()  # same memoized connection the cache helpers use
    _ts = ts or time.time()
    _day = time.strftime("%Y-%m-%d", time.gmtime(_ts))
    db.execute("INSERT INTO credit_log VALUES(?,?,?,?,?)", (_ts, sport, market, credits, _day))





def log_credit(db, sport, market, credits, ts=None):
    if db is None:
        db = _shared_db()  # same memoized connection the cache helpers use
    _ts = ts or time.time()
    _day = time.strftime("%Y-%m-%d", time.gmtime(_ts))
    db.execute("INSERT INTO credit_log VALUES(?,?,?,?,?)", (_ts, sport, market, credits, _day))
    _CREDIT_MEMO.clear()  # invalidate the sum memos on write

def log_pick(db, p: dict):
    valid = {r["name"] for r in db.execute("PRAGMA table_info(picks)").fetchall()}
    unknown = set(p) - valid
    assert not unknown, f"unknown picks columns: {unknown}"  # loud, not silent — but never interpolate them
    cols = list(p.keys())
    placeholders = ",".join("?" for _ in cols)
    db.execute(f"INSERT INTO picks ({','.join(cols)}) VALUES({placeholders})", tuple(p.values()))
    return db.execute("SELECT last_insert_rowid() r").fetchone()["r"]

def log_prop_pick(db, p: dict):
    """Persist a prop watchlist pick (dfs output) without touching the picks ledger
    that grading/CLV/calibration read from."""
    valid = {r["name"] for r in db.execute("PRAGMA table_info(prop_picks)").fetchall()}
    unknown = set(p) - valid
    assert not unknown, f"unknown prop_picks columns: {unknown}"
    cols = list(p.keys())
    placeholders = ",".join("?" for _ in cols)
    db.execute(f"INSERT INTO prop_picks ({','.join(cols)}) VALUES({placeholders})", tuple(p.values()))
    return db.execute("SELECT last_insert_rowid() r").fetchone()["r"]

def seen_news_hash(db, h: str) -> bool:
    return db.execute("SELECT 1 FROM seen_news WHERE h=?", (h,)).fetchone() is not None

def mark_news(db, h, league, headline, ts=None):
    db.execute(
        "INSERT OR IGNORE INTO seen_news VALUES(?,?,?,?)", (h, ts or time.time(), league, headline)
    )
def log_alert(db, sport, market, event_id, alert_type, side, point=None, price=None,
              prev_price=None, prev_point=None, move_bps=None, sportsbook=None,
              event_label=None, ts=None):
    """Record an alert (line move / price move / disagreement / opening_vs_close / watchlist_hit).
    Returns the new row id. Dedupes identical (event_id, market, side, alert_type) within 24h."""
    if db is None:
        return None
    try:
        existing = db.execute(
            "SELECT id FROM alerts WHERE event_id=? AND market=? AND side=? AND alert_type=? "
            "AND ts > ? ORDER BY ts DESC LIMIT 1",
            (event_id, market, side, alert_type, (ts or time.time()) - 86400)).fetchone()
        if existing:
            return existing["id"]
    except Exception:
        pass
    cur = db.execute(
        "INSERT INTO alerts (ts, sport, market, event_id, event_label, alert_type, side, "
        "point, price, prev_price, prev_point, move_bps, sportsbook, sent, ts_sent) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,0,NULL)",
        (ts or time.time(), sport, market, event_id, event_label, alert_type, side, point,
         price, prev_price, prev_point, move_bps, sportsbook))
    db.commit()
    return cur.lastrowid


def get_unsent_alerts(db, limit=50):
    return db.execute(
        "SELECT * FROM alerts WHERE sent=0 ORDER BY ts ASC LIMIT ?", (limit,)).fetchall()


def mark_alert_sent(db, alert_id, ts=None):
    db.execute("UPDATE alerts SET sent=1, ts_sent=? WHERE id=?", (ts or time.time(), alert_id))
    db.commit()

def latest_snapshot(db, event_id, market, outcome):
    return db.execute(
        """
        SELECT book, price, point, last_update, ts
        FROM odds_snapshots
        WHERE event_id=? AND market=? AND outcome=?
        ORDER BY ts DESC LIMIT 1
        """,
        (event_id, market, outcome),
    ).fetchone()

def opening_snapshot(db, event_id, market, outcome):
    """Earliest snapshot of ANY book — used by score.py for steam/RLM line-movement detection.
    (Historically read the earliest row regardless of book; do not add a book filter here.)"""
    return db.execute(
        """
        SELECT book, price, point, last_update, ts
        FROM odds_snapshots
        WHERE event_id=? AND market=? AND outcome=?
        ORDER BY ts ASC LIMIT 1
        """,
        (event_id, market, outcome),
    ).fetchone()

def open_line_snapshot(db, event_id, market, outcome):
    """Earliest /odds-history open-line snapshot (book='{book}:open' rows only — never the
    pick's own entry snapshot, which would make clv_delta ~0 and pollute the ledger).
    Used ONLY for CLV reference, not for steam/RLM scoring."""
    return db.execute(
        """
        SELECT book, price, point, last_update, ts
        FROM odds_snapshots
        WHERE event_id=? AND market=? AND outcome=? AND book LIKE '%:open'
        ORDER BY ts ASC LIMIT 1
        """,
        (event_id, market, outcome),
    ).fetchone()

def book_lag_minutes(db, event_id, market, outcome, books=None):
    """Measured lag: minutes between fastest and slowest book's last_update on the same line.
    books: restrict to these book keys — pass my_books so the eu-region Pinnacle CLV reference
    (written by separate eu calls, often minutes stale) can't inflate the lag and mark a fresh
    US line stale."""
    q = """
            SELECT MAX(last_update)
            FROM odds_snapshots
            WHERE event_id=? AND market=? AND outcome=?
            """
    args = [event_id, market, outcome]
    if books:
        q += f" AND book IN ({','.join('?' for _ in books)})"
        args += list(books)
    q += " GROUP BY book"
    stamps = [r[0] for r in db.execute(q, args)]
    if len(stamps) < 2:
        return None
    parsed = []
    for s in stamps:
        try:
            # last_update is UTC ('...Z') — parse as UTC, not localtime (mktime added the TZ offset, inflating lag by it)
            parsed.append(datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc).timestamp())
        except Exception:
            continue
    if len(parsed) < 2:
        return None
    return (max(parsed) - min(parsed)) / 60.0


_CREDIT_MEMO = {}  # (kind, day) -> sum; credit_log only grows within a run, so memo is safe per process


def daily_credits(db, day=None):
    day = day or time.strftime("%Y-%m-%d", time.gmtime())
    k = ("all", day)
    if k not in _CREDIT_MEMO:
        row = db.execute("SELECT SUM(credits) AS c FROM credit_log WHERE day=?", (day,)).fetchone()
        _CREDIT_MEMO[k] = row["c"] or 0.0
    return _CREDIT_MEMO[k]

def daily_credits_us(db, day=None):
    """US-region credits only (excludes eu:/live: rows) — closest local proxy for the server-side
    x-requests-remaining drain, which the pace math (remaining//days_left) is denominated in."""
    day = day or time.strftime("%Y-%m-%d", time.gmtime())
    k = ("us", day)
    if k not in _CREDIT_MEMO:
        row = db.execute(
            "SELECT SUM(credits) AS c FROM credit_log WHERE day=? AND market NOT LIKE 'eu:%' AND market NOT LIKE 'live:%'",
            (day,),
        ).fetchone()
        _CREDIT_MEMO[k] = row["c"] or 0.0
    return _CREDIT_MEMO[k]

def monthly_credits(db, month=None):
    month = month or time.strftime("%Y-%m", time.gmtime())
    k = ("month", month)
    if k not in _CREDIT_MEMO:
        row = db.execute(
            "SELECT SUM(credits) AS c FROM credit_log WHERE substr(day,1,7)=?",
            (month,),
        ).fetchone()
        _CREDIT_MEMO[k] = row["c"] or 0.0
    return _CREDIT_MEMO[k]

def commit(db):
    db.commit()
def meta_get(db, key):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else None


def meta_set(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value)))
    db.commit()


def meta_delete(db, key):
    """Remove a meta key — used so a failed/thin measurement doesn't leave a stale value
    readable forever (e.g. rho_move:* when n < threshold)."""
    db.execute("DELETE FROM meta WHERE key=?", (key,))
    db.commit()



_SHARED_DB = None


def _shared_db():
    """One memoized connection per process for the cache helpers — callers pass db=None to reuse it.
    Avoids connect() (schema script + prune) per cache lookup."""
    global _SHARED_DB
    if _SHARED_DB is None:
        _SHARED_DB = connect()
    return _SHARED_DB


def cache_get(db, key, ttl):
    """Persistent TTL cache in fetch_cache: returns the JSON value if fresh, else None.
    Survives cold cron processes (the Actions cache restores statscout.db), unlike in-process dicts."""
    import json as _json
    if db is None:
        db = _shared_db()
    try:
        row = db.execute("SELECT ts, payload FROM fetch_cache WHERE k=?", (key,)).fetchone()
    except sqlite3.OperationalError:
        return None
    if not row:
        return None
    try:
        if time.time() - row["ts"] < ttl:
            return _json.loads(row["payload"])
    except Exception:
        pass
    return None


def cache_set(db, key, value):
    """Store (ts, payload) in fetch_cache. Locked db degrades to in-memory-only (never crashes the run)."""
    import json as _json
    if db is None:
        db = _shared_db()
    try:
        db.execute("INSERT OR REPLACE INTO fetch_cache (k, ts, payload) VALUES (?, ?, ?)",
                   (key, time.time(), _json.dumps(value)))
        db.commit()
    except sqlite3.OperationalError:
        pass

MODEL_VERSION = "v2_202611"

def migrate(db):
    """Add missing columns to existing picks tables."""
    cols = [r["name"] for r in db.execute("PRAGMA table_info(picks)").fetchall()]
    for col in ("model_version", "category_scores", "sport", "units", "clv_delta", "result", "result_graded_ts", "event_label", "side_role", "fallback_no_edge", "win_prob", "commence_time", "stake", "clv_excluded", "live", "paper"):
        if col not in cols:
            db.execute(f"ALTER TABLE picks ADD COLUMN {col} TEXT" if col in ("model_version", "category_scores", "sport", "result", "event_label", "side_role", "commence_time") else (f"ALTER TABLE picks ADD COLUMN {col} INTEGER DEFAULT 0" if col in ("clv_excluded", "live", "paper") else f"ALTER TABLE picks ADD COLUMN {col} REAL"))
            db.commit()
    cols = [r["name"] for r in db.execute("PRAGMA table_info(prop_picks)").fetchall()]
    for col in ("category_scores", "model_prob", "implied_prob", "edge", "ev_per_unit", "pinnacle_close_price", "pinnacle_close_ts", "clv_delta", "stake", "result", "result_graded_ts", "units", "clv_excluded", "espn_event_id", "player", "min_at_pick", "paper"):
        if col not in cols:
            db.execute(f"ALTER TABLE prop_picks ADD COLUMN {col} TEXT" if col in ("category_scores", "result", "espn_event_id", "player") else (f"ALTER TABLE prop_picks ADD COLUMN {col} INTEGER DEFAULT 0" if col in ("clv_excluded", "paper") else f"ALTER TABLE prop_picks ADD COLUMN {col} REAL"))
            db.commit()
    # legacy rows predate clv_excluded — NULL fails the `=0` filters, so backfill to 0
    for t in ("picks", "prop_picks"):
        db.execute(f"UPDATE {t} SET clv_excluded=0 WHERE clv_excluded IS NULL")
        db.execute(f"UPDATE {t} SET paper=0 WHERE paper IS NULL")
    # credit_log.day (UTC day column for index-scans): add on old DBs + backfill from ts
    ccols = [r["name"] for r in db.execute("PRAGMA table_info(credit_log)").fetchall()]
    if "day" not in ccols:
        db.execute("ALTER TABLE credit_log ADD COLUMN day TEXT")
    db.execute("UPDATE credit_log SET day = strftime('%Y-%m-%d', ts, 'unixepoch') WHERE day IS NULL")
    # odds_snapshots schema drift: add commence_time on old DBs (CREATE IF NOT EXISTS never adds columns)
    ocols = [r["name"] for r in db.execute("PRAGMA table_info(odds_snapshots)").fetchall()]
    if "commence_time" not in ocols:
        db.execute("ALTER TABLE odds_snapshots ADD COLUMN commence_time TEXT")
    # model_probs was a write-only sink (zero readers) — drop it on existing DBs
    db.execute("DROP TABLE IF EXISTS model_probs")
    db.commit()

def backfill_mlb_results(db, days_back=30):
    from .engine.calibrate import _normalize_team  # lazy: calibrate's consumers import db, so top-level would cycle
    """Grade unsettled MLB picks using historical statsapi schedules (calibration seed)."""
    from statscout.fetch import league_apis as la
    import datetime
    rows = db.execute(
        "SELECT id, event_id, market, outcome FROM picks WHERE result IS NULL AND sport='baseball_mlb'"
    ).fetchall()
    graded = 0
    skipped = 0
    errors = 0
    today = datetime.datetime.now(datetime.timezone.utc).date()
    for r in rows:
        pid = r["id"]
        event_id = r["event_id"]
        outcome = r["outcome"]
        found = False
        for offset in range(days_back + 1):
            d = (today - datetime.timedelta(days=offset)).strftime("%Y-%m-%d")
            try:
                sched = la.mlb_schedule(d)
            except Exception:
                continue
            for date_block in sched.get("dates", []):
                for g in date_block.get("games", []):
                    if str(g.get("gamePk")) == str(event_id):
                        teams = g.get("teams", {})
                        away_score = teams.get("away", {}).get("score")
                        home_score = teams.get("home", {}).get("score")
                        if away_score is None or home_score is None:
                            continue
                        # outcome stores the team NAME, not "home"/"away" — resolve winner to the team name and compare normalized
                        home_name = (teams.get("home", {}).get("team", {}) or {}).get("name", "")
                        away_name = (teams.get("away", {}).get("team", {}) or {}).get("name", "")
                        winner_name = home_name if home_score > away_score else away_name
                        if home_score == away_score:
                            result = "push"
                        elif _normalize_team(outcome) == _normalize_team(winner_name):
                            result = "win"
                        else:
                            result = "loss"
                        db.execute("UPDATE picks SET result=?, result_graded_ts=? WHERE id=?", (result, time.time(), pid))
                        graded += 1
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if not found:
            skipped += 1
    db.commit()
    return {"graded": graded, "skipped": skipped, "errors": errors}

def backfill_nhl_results(db, days_back=30):
    from .engine.calibrate import _normalize_team  # lazy (see backfill_mlb_results)
    """Grade unsettled NHL picks using historical api-web scoreboards (calibration seed)."""
    from statscout.fetch import league_apis as la
    import datetime
    rows = db.execute(
        "SELECT id, event_id, market, outcome FROM picks WHERE result IS NULL AND sport='icehockey_nhl'"
    ).fetchall()
    graded = 0
    skipped = 0
    errors = 0
    today = datetime.datetime.now(datetime.timezone.utc).date()
    for r in rows:
        pid = r["id"]
        event_id = r["event_id"]
        outcome = r["outcome"]
        found = False
        for offset in range(days_back + 1):
            d = (today - datetime.timedelta(days=offset)).strftime("%Y-%m-%d")
            try:
                sb = la.nhl_scoreboard(d)
            except Exception:
                continue
            for week in sb.get("gameWeek", []):
                for g in week.get("games", []):
                    if str(g.get("id")) == str(event_id):
                        away_score = g.get("awayScore", 0)
                        home_score = g.get("homeScore", 0)
                        home_name = (g.get("homeTeam") or {}).get("name", "")
                        away_name = (g.get("awayTeam") or {}).get("name", "")
                        winner_name = home_name if home_score > away_score else away_name
                        if home_score == away_score:
                            result = "push"
                        elif _normalize_team(outcome) == _normalize_team(winner_name):
                            result = "win"
                        else:
                            result = "loss"
                        db.execute("UPDATE picks SET result=?, result_graded_ts=? WHERE id=?", (result, time.time(), pid))
                        graded += 1
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if not found:
            skipped += 1
    db.commit()
    return {"graded": graded, "skipped": skipped, "errors": errors}

def edge_profit_bins_by_sport_market(db, days_back=90, min_n=8):
    """Mine graded picks ledger for profitable edge bins per sport×market.

    Returns {(sport, market): {"min_edge": float, "max_edge": float, "n": int,
    "win_rate": float, "units": float}} for bins where n>=min_n and avg units/pick > 0.
    Bins are 0.02 edge wide; the reported window covers the widest contiguous profitable
    bin chain. Falls back to {} if fewer than min_n graded picks exist."""
    rows = db.execute(
        """SELECT sport, market, edge, result
           FROM picks
           WHERE result IN ('win','loss')  # 2026-12-09: void (DNP) rows are neither wins nor losses — exclude like push
             AND edge IS NOT NULL
             AND ts > ?
        """, (time.time() - days_back * 86400,)).fetchall()
    if not rows:
        return {}
    # Aggregate by (sport, market, edge_bin_0.02)
    bins = {}
    for sport, market, edge, result in rows:
        bin_key = round(float(edge) / 0.02) * 0.02
        key = (sport or "unknown", market or "h2h", bin_key)
        b = bins.setdefault(key, {"wins": 0, "losses": 0, "units": 0.0})
        if result == "win":
            b["wins"] += 1
        elif result == "loss":
            b["losses"] += 1
        b["units"] += float(edge or 0) * (1 if result == "win" else -1 if result == "loss" else 0)

    # Find widest profitable contiguous bin per sport×market
    out = {}
    from collections import defaultdict
    by_sm = defaultdict(list)
    for (sport, market, bin_edge), b in bins.items():
        n = b["wins"] + b["losses"]
        if n < min_n:
            continue
        wr = b["wins"] / n
        avg_units = b["units"] / n
        if avg_units > 0 and wr >= 0.52:
            by_sm[(sport, market)].append((bin_edge, wr, avg_units, n))
    for (sport, market), blist in by_sm.items():
        blist.sort()
        # widest contiguous window where all bins profitable
        best = blist[0]
        cur_start = blist[0][0]
        for i in range(1, len(blist)):
            if blist[i][0] - blist[i-1][0] > 0.0201:  # gap breaks contiguity
                if blist[i-1][0] - cur_start > best[0] - cur_start:
                    best = (cur_start, blist[i-1][0], blist[i-1][2], blist[i-1][3], blist[i-1][1])
                cur_start = blist[i][0]
        if blist[-1][0] - cur_start > best[0] - cur_start:
            best = (cur_start, blist[-1][0], blist[-1][2], blist[-1][3], blist[-1][1])
        out[f"{sport}:{market}"] = {
            "min_edge": round(best[0], 3),
            "max_edge": round(best[1], 3),
            "n": best[3],
            "win_rate": round(best[4], 3),
            "avg_units": round(best[2], 3),
        }
    return out
