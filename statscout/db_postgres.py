"""
PostgreSQL Support for StatScout
Provides connection pooling, Alembic migrations, and dual SQLite/Postgres support.
"""
import os
import logging
from contextlib import contextmanager
from typing import Optional, Generator, Any
from datetime import datetime
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import NullPool
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


class PostgresConfig:
    """PostgreSQL connection configuration."""
    
    def __init__(
        self,
        host: str = None,
        port: int = 5432,
        database: str = None,
        user: str = None,
        password: str = None,
        pool_size: int = 10,
        max_overflow: int = 20,
        pool_timeout: int = 30,
        pool_recycle: int = 3600,
        echo: bool = False,
    ):
        self.host = host or os.getenv("POSTGRES_HOST", "localhost")
        self.port = port or int(os.getenv("POSTGRES_PORT", "5432"))
        self.database = database or os.getenv("POSTGRES_DB", "statscout")
        self.user = user or os.getenv("POSTGRES_USER", "postgres")
        self.password = password or os.getenv("POSTGRES_PASSWORD", "")
        self.pool_size = pool_size
        self.max_overflow = max_overflow
        self.pool_timeout = pool_timeout
        self.pool_recycle = pool_recycle
        self.echo = echo
    
    @property
    def url(self) -> str:
        """Generate SQLAlchemy connection URL."""
        if self.password:
            return f"postgresql+psycopg2://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"
        return f"postgresql+psycopg2://{self.user}@{self.host}:{self.port}/{self.database}"


class PostgresManager:
    """Manages PostgreSQL connections with pooling and Alembic migrations."""
    
    def __init__(self, config: PostgresConfig = None):
        self.config = config or PostgresConfig()
        self._engine: Optional[Engine] = None
        self._session_factory: Optional[sessionmaker] = None
        self._initialized = False
    
    def initialize(self) -> None:
        """Initialize engine and session factory."""
        if self._initialized:
            return
        
        self._engine = create_engine(
            self.config.url,
            pool_size=self.config.pool_size,
            max_overflow=self.config.max_overflow,
            pool_timeout=self.config.pool_timeout,
            pool_recycle=self.config.pool_recycle,
            echo=self.config.echo,
            # Prevent connection issues in forked processes
            poolclass=NullPool if os.getenv("STATSCOUT_DISABLE_POOL") == "1" else None,
        )
        
        # Add connection event listeners for debugging
        @event.listens_for(self._engine, "connect")
        def set_timezone(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("SET TIME ZONE 'UTC'")
            cursor.close()
        
        @event.listens_for(self._engine, "checkout")
        def checkout_listener(dbapi_connection, connection_record, connection_proxy):
            logger.debug("Connection checked out from pool")
        
        @event.listens_for(self._engine, "checkin")
        def checkin_listener(dbapi_connection, connection_record):
            logger.debug("Connection checked in to pool")
        
        self._session_factory = sessionmaker(bind=self._engine)
        self._initialized = True
        logger.info("PostgreSQL connection pool initialized")
    
    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        """Get a session with automatic commit/rollback."""
        if not self._initialized:
            self.initialize()
        
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
    
    def execute(self, query: str, params: dict = None) -> Any:
        """Execute a raw SQL query."""
        with self.session() as session:
            result = session.execute(text(query), params or {})
            return result
    
    def fetchall(self, query: str, params: dict = None) -> list:
        """Fetch all rows from a query."""
        with self.session() as session:
            result = session.execute(text(query), params or {})
            return result.fetchall()
    
    def fetchone(self, query: str, params: dict = None) -> Any:
        """Fetch one row from a query."""
        with self.session() as session:
            result = session.execute(text(query), params or {})
            return result.fetchone()
    
    def close(self) -> None:
        """Close the engine and pool."""
        if self._engine:
            self._engine.dispose()
            self._engine = None
            self._session_factory = None
            self._initialized = False
            logger.info("PostgreSQL connection pool closed")
    
    @property
    def engine(self) -> Engine:
        """Get the raw SQLAlchemy engine."""
        if not self._initialized:
            self.initialize()
        return self._engine


# Global instance
_postgres_manager: Optional[PostgresManager] = None


def get_postgres_manager(config: PostgresConfig = None) -> PostgresManager:
    """Get or create global PostgresManager instance."""
    global _postgres_manager
    if _postgres_manager is None:
        _postgres_manager = PostgresManager(config)
        _postgres_manager.initialize()
    return _postgres_manager


def close_postgres_manager() -> None:
    """Close global PostgresManager."""
    global _postgres_manager
    if _postgres_manager:
        _postgres_manager.close()
        _postgres_manager = None


@contextmanager
def postgres_session() -> Generator[Session, None, None]:
    """Context manager for getting a Postgres session."""
    manager = get_postgres_manager()
    with manager.session() as session:
        yield session


def init_postgres(config: PostgresConfig = None) -> PostgresManager:
    """Initialize and return PostgresManager."""
    global _postgres_manager
    _postgres_manager = PostgresManager(config)
    _postgres_manager.initialize()
    return _postgres_manager


# Dual database support (SQLite + Postgres)
class DualDBManager:
    """
    Manages both SQLite (for GH Actions) and Postgres (for production).
    Uses SQLite by default, Postgres when POSTGRES_HOST is set.
    """
    
    def __init__(self):
        self._sqlite_conn = None
        self._postgres: Optional[PostgresManager] = None
        self._use_postgres = bool(os.getenv("POSTGRES_HOST"))
    
    @property
    def use_postgres(self) -> bool:
        return self._use_postgres
    
    def get_connection(self):
        """Get appropriate database connection."""
        if self._use_postgres:
            if self._postgres is None:
                self._postgres = get_postgres_manager()
            return self._postgres
        else:
            # Import SQLite connection
            from . import db as sqlite_db
            if self._sqlite_conn is None:
                self._sqlite_conn = sqlite_db.connect()
            return self._sqlite_conn
    
    def close(self):
        if self._postgres:
            self._postgres.close()
        if self._sqlite_conn:
            self._sqlite_conn.close()


# Global dual DB manager
_dual_db: Optional[DualDBManager] = None


def get_dual_db() -> DualDBManager:
    """Get global dual database manager."""
    global _dual_db
    if _dual_db is None:
        _dual_db = DualDBManager()
    return _dual_db


def connect_db():
    """
    Universal connect function - returns appropriate DB connection.
    Uses Postgres if POSTGRES_HOST env var is set, otherwise SQLite.
    """
    manager = get_dual_db()
    return manager.get_connection()


# Compatibility layer for existing SQLite code
class PostgresCompat:
    """
    Compatibility wrapper to make PostgresManager behave like SQLite connection.
    Allows gradual migration of existing code.
    """
    
    def __init__(self, manager: PostgresManager):
        self.manager = manager
    
    def execute(self, query: str, params: tuple = None):
        """Execute query - compatible with sqlite3 API."""
        if params is None:
            return self.manager.execute(query)
        
        # Convert positional params to named params
        if isinstance(params, (list, tuple)):
            # For SELECT queries with ? placeholders
            if '?' in query:
                # Convert ? to named params
                new_query = query
                param_dict = {}
                for i, p in enumerate(params):
                    param_name = f"p{i}"
                    new_query = new_query.replace('?', f":{param_name}", 1)
                    param_dict[param_name] = p
                query = new_query
                params = param_dict
        
        result = self.manager.execute(query, params)
        return PostgresResultProxy(result)
    
    def fetchall(self):
        # This would be called on the result proxy
        pass
    
    def fetchone(self):
        pass
    
    def commit(self):
        pass  # Handled by context manager
    
    def close(self):
        pass


class PostgresResultProxy:
    """Proxy to make SQLAlchemy result look like sqlite3 result."""
    
    def __init__(self, result):
        self._result = result
        self._rows = None
    
    def fetchall(self):
        if self._rows is None:
            self._rows = self._result.fetchall()
        return self._rows
    
    def fetchone(self):
        return self._result.fetchone()
    
    def __iter__(self):
        return iter(self._result)


# Alembic integration helpers
def get_alembic_config() -> str:
    """Get alembic.ini path."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(base_dir), "alembic.ini")


def run_migrations(engine: Engine = None) -> None:
    """Run Alembic migrations."""
    from alembic import command
    from alembic.config import Config
    
    if engine is None:
        manager = get_postgres_manager()
        engine = manager.engine
    
    alembic_cfg = Config(get_alembic_config())
    alembic_cfg.set_main_option("sqlalchemy.url", str(engine.url))
    
    command.upgrade(alembic_cfg, "head")


def create_migration(message: str) -> None:
    """Create a new Alembic migration."""
    from alembic import command
    from alembic.config import Config
    
    manager = get_postgres_manager()
    engine = manager.engine
    
    alembic_cfg = Config(get_alembic_config())
    alembic_cfg.set_main_option("sqlalchemy.url", str(engine.url))
    
    command.revision(alembic_cfg, message=message, autogenerate=True)


# Schema initialization (mirror SQLite schema)
POSTGRES_SCHEMA = """
-- Picks table
CREATE TABLE IF NOT EXISTS picks (
    id SERIAL PRIMARY KEY,
    ts REAL NOT NULL,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    market TEXT NOT NULL,
    outcome TEXT NOT NULL,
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
    paper INTEGER DEFAULT 0,
    live INTEGER DEFAULT 0,
    win_prob REAL,
    fallback_no_edge REAL,
    espn_event_id TEXT
);

-- Prop picks table
CREATE TABLE IF NOT EXISTS prop_picks (
    id SERIAL PRIMARY KEY,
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
    paper INTEGER DEFAULT 0,
    player TEXT,
    espn_event_id TEXT
);

-- Odds snapshots
CREATE TABLE IF NOT EXISTS odds_snapshots (
    id SERIAL PRIMARY KEY,
    event_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    book TEXT NOT NULL,
    market TEXT NOT NULL,
    outcome TEXT NOT NULL,
    price REAL NOT NULL,
    point REAL,
    last_update TEXT,
    commence_time TEXT,
    ts REAL NOT NULL
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_picks_ts ON picks(ts);
CREATE INDEX IF NOT EXISTS idx_picks_event ON picks(event_id);
CREATE INDEX IF NOT EXISTS idx_picks_sport ON picks(sport);
CREATE INDEX IF NOT EXISTS idx_picks_paper ON picks(paper);
CREATE INDEX IF NOT EXISTS idx_picks_ungraded ON picks(result) WHERE result IS NULL;
CREATE INDEX IF NOT EXISTS idx_prop_picks_ts ON prop_picks(ts);
CREATE INDEX IF NOT EXISTS idx_prop_picks_event ON prop_picks(event_id);
CREATE INDEX IF NOT EXISTS idx_prop_picks_paper ON prop_picks(paper);
CREATE INDEX IF NOT EXISTS idx_odds_ts ON odds_snapshots(ts);
CREATE INDEX IF NOT EXISTS idx_odds_event ON odds_snapshots(event_id);
"""


async def init_postgres_schema(manager: PostgresManager = None) -> None:
    """Initialize PostgreSQL schema."""
    if manager is None:
        manager = get_postgres_manager()
    
    with manager.session() as session:
        # Run schema statements
        for stmt in POSTGRES_SCHEMA.strip().split(';'):
            stmt = stmt.strip()
            if stmt:
                session.execute(text(stmt))
        session.commit()
    
    logger.info("PostgreSQL schema initialized")


if __name__ == "__main__":
    # Test connection
    import sys
    config = PostgresConfig()
    try:
        manager = PostgresManager(config)
        manager.initialize()
        print("PostgreSQL connection successful!")
        
        # Test query
        result = manager.execute("SELECT 1 as test")
        print(f"Test query result: {result.fetchone()}")
        
        manager.close()
        print("Connection closed successfully")
    except Exception as e:
        print(f"Connection failed: {e}")
        sys.exit(1)
