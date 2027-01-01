"""
Materialize Streaming SQL Adapter for Statscout Live Betting.
Provides real-time SQL views for CLV, line movements, and live odds.
"""

from __future__ import annotations
import asyncio
import logging
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union, AsyncGenerator
from dataclasses import dataclass, field
from pathlib import Path
from contextlib import asynccontextmanager

try:
    import asyncpg
    ASYNCPG_AVAILABLE = True
except ImportError:
    ASYNCPG_AVAILABLE = False
    asyncpg = None

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False
    psycopg2 = None
    RealDictCursor = None

logger = logging.getLogger(__name__)


@dataclass
class MaterializeConfig:
    """Configuration for Materialize connection."""
    host: str = "localhost"
    port: int = 6875
    user: str = "materialize"
    password: str = "materialize"
    database: str = "materialize"
    # Connection pool settings
    min_pool_size: int = 2
    max_pool_size: int = 10
    # Source definitions
    kafka_bootstrap: str = "localhost:9092"
    schema_registry: str = "http://localhost:8081"
    # Late arrival handling
    allowed_lateness_seconds: int = 300  # 5 minutes
    watermark_interval_seconds: int = 60


@dataclass
class LiveOddsEvent:
    """Live odds event from Materialize stream."""
    event_id: str
    sport: str
    book: str
    market: str
    outcome: str
    price: int
    point: float
    last_update: float
    commence_time: float
    received_at: float


@dataclass
class LineMovement:
    """Detected line movement."""
    event_id: str
    market: str
    outcome: str
    book: str
    old_price: int
    new_price: int
    old_point: float
    new_point: float
    movement_bps: float
    timestamp: float
    is_steam: bool = False


@dataclass
class CLVSnapshot:
    """Closing line value snapshot."""
    event_id: str
    market: str
    outcome: str
    book: str
    bet_price: int
    bet_point: float
    closing_price: int
    closing_point: float
    clv_bps: float
    bet_time: float
    close_time: float


class MaterializeAdapter:
    """
    Adapter for Materialize streaming SQL engine.
    Provides real-time views for live betting pipeline.
    """

    def __init__(self, config: MaterializeConfig = None):
        self.config = config or MaterializeConfig()
        self._pool: Optional[asyncpg.Pool] = None
        self._sync_conn: Optional[psycopg2.extensions.connection] = None
        self._initialized = False
        self._sources_created = False

    async def initialize(self) -> bool:
        """Initialize Materialize connection pool and create sources."""
        if not ASYNCPG_AVAILABLE:
            logger.warning("asyncpg not available (asyncpg not installed)")
            return False
        if not PSYCOPG2_AVAILABLE:
            logger.warning("psycopg2 not available (psycopg2 not installed)")
            return False
        try:
            # Async connection pool for streaming queries
            self._pool = await asyncpg.create_pool(
                host=self.config.host,
                port=self.config.port,
                user=self.config.user,
                password=self.config.password,
                database=self.config.database,
                min_size=self.config.min_pool_size,
                max_size=self.config.max_pool_size,
            )

            # Sync connection for DDL
            self._sync_conn = psycopg2.connect(
                host=self.config.host,
                port=self.config.port,
                user=self.config.user,
                password=self.config.password,
                database=self.config.database,
            )
            self._sync_conn.autocommit = True

            # Create sources and views
            await self._create_sources()
            await self._create_views()

            self._initialized = True
            logger.info("Materialize adapter initialized")
            return True
        except Exception as e:
            logger.warning(f"Materialize initialization failed: {e}")
            return False

    async def _create_sources(self) -> None:
        """Create Materialize sources for odds, events, and alt data."""
        if self._sources_created:
            return

        ddl_statements = [
            # --- ODDS SNAPSHOTS SOURCE (Kafka) with watermark for late arrival ---
            f"""
            CREATE SOURCE IF NOT EXISTS odds_snapshots_source
            FROM KAFKA BROKER '{self.config.kafka_bootstrap}'
            TOPIC 'odds-snapshots'
            FORMAT AVRO USING CONFLUENT SCHEMA REGISTRY '{self.config.schema_registry}'
            ENVELOPE NONE
            WITH (
                watermark = 'last_update - interval \'{self.config.allowed_lateness_seconds} seconds\''
            )
            """,

            # --- EVENTS SOURCE (Kafka) ---
            f"""
            CREATE SOURCE IF NOT EXISTS events_source
            FROM KAFKA BROKER '{self.config.kafka_bootstrap}'
            TOPIC 'sports-events'
            FORMAT AVRO USING CONFLUENT SCHEMA REGISTRY '{self.config.schema_registry}'
            ENVELOPE NONE
            """,

            # --- INJURIES SOURCE (Kafka) ---
            f"""
            CREATE SOURCE IF NOT EXISTS injuries_source
            FROM KAFKA BROKER '{self.config.kafka_bootstrap}'
            TOPIC 'injuries'
            FORMAT AVRO USING CONFLUENT SCHEMA REGISTRY '{self.config.schema_registry}'
            ENVELOPE NONE
            """,

            # --- WEATHER SOURCE (Kafka) ---
            f"""
            CREATE SOURCE IF NOT EXISTS weather_source
            FROM KAFKA BROKER '{self.config.kafka_bootstrap}'
            TOPIC 'weather'
            FORMAT AVRO USING CONFLUENT SCHEMA REGISTRY '{self.config.schema_registry}'
            ENVELOPE NONE
            """,

            # --- POSTGRES SOURCE for historical data ---
            """
            CREATE SOURCE IF NOT EXISTS picks_source
            FROM POSTGRES CONNECTION 'host=postgres port=5432 user=postgres dbname=statscout'
            PUBLICATION 'statscout_pub'
            """,
        ]

        for stmt in ddl_statements:
            try:
                await self._execute_ddl(stmt.strip())
            except Exception as e:
                logger.warning(f"DDL failed (may already exist): {e}")

        self._sources_created = True

    async def _create_views(self) -> None:
        """Create Materialize views for real-time analytics."""

        view_statements = [
            # --- LIVE ODDS VIEW (deduplicated latest per event/book/market/outcome) ---
            """
            CREATE MATERIALIZED VIEW IF NOT EXISTS live_odds AS
            SELECT
                event_id,
                sport,
                book,
                market,
                outcome,
                price,
                point,
                last_update,
                commence_time,
                mz_logical_timestamp() AS received_at
            FROM (
                SELECT *,
                    ROW_NUMBER() OVER (
                        PARTITION BY event_id, book, market, outcome
                        ORDER BY last_update DESC
                    ) as rn
                FROM odds_snapshots_source
            )
            WHERE rn = 1
            """,

            # --- LINE MOVEMENTS (detect changes with watermark for late arrivals) ---
            """
            CREATE MATERIALIZED VIEW IF NOT EXISTS line_movements AS
            WITH ranked AS (
                SELECT
                    event_id,
                    market,
                    outcome,
                    book,
                    price,
                    point,
                    last_update,
                    LAG(price) OVER (PARTITION BY event_id, market, outcome, book ORDER BY last_update) AS prev_price,
                    LAG(point) OVER (PARTITION BY event_id, market, outcome, book ORDER BY last_update) AS prev_point,
                    LAG(last_update) OVER (PARTITION BY event_id, market, outcome, book ORDER BY last_update) AS prev_time
                FROM odds_snapshots_source
            )
            SELECT
                event_id,
                market,
                outcome,
                book,
                prev_price AS old_price,
                price AS new_price,
                prev_point AS old_point,
                point AS new_point,
                CASE 
                    WHEN prev_price IS NOT NULL AND prev_price != 0
                    THEN (price - prev_price) * 10000.0 / ABS(prev_price)
                    ELSE 0
                END AS movement_bps,
                last_update AS timestamp,
                CASE 
                    WHEN ABS(price - prev_price) * 10000.0 / ABS(prev_price) > 50
                    THEN true ELSE false
                END AS is_steam
            FROM ranked
            WHERE prev_price IS NOT NULL
              AND (price != prev_price OR point != prev_point)
            """,

            # --- CLV TRACKING VIEW with late arrival handling ---
            """
            CREATE MATERIALIZED VIEW IF NOT EXISTS clv_tracking AS
            WITH bet_prices AS (
                SELECT
                    p.event_id,
                    p.market,
                    p.outcome,
                    p.book,
                    p.price AS bet_price,
                    p.point AS bet_point,
                    p.ts AS bet_time
                FROM picks_source p
                WHERE p.result IN ('win', 'loss', 'push')
            ),
            closing_prices AS (
                SELECT
                    o.event_id,
                    o.market,
                    o.outcome,
                    o.book,
                    o.price AS closing_price,
                    o.point AS closing_point,
                    o.last_update AS close_time
                FROM (
                    SELECT *,
                        ROW_NUMBER() OVER (
                            PARTITION BY event_id, market, outcome, book
                            ORDER BY last_update DESC
                        ) as rn
                    FROM odds_snapshots_source
                    WHERE commence_time < EXTRACT(EPOCH FROM NOW())  -- only closed games
                ) o
                WHERE rn = 1
            )
            SELECT
                bp.event_id,
                bp.market,
                bp.outcome,
                bp.book,
                bp.bet_price,
                bp.bet_point,
                cp.closing_price,
                cp.closing_point,
                CASE
                    WHEN bp.bet_price > 0 AND cp.closing_price > 0
                    THEN (1.0 / (1.0 + bp.bet_price / 100.0) - 1.0 / (1.0 + cp.closing_price / 100.0)) * 10000
                    WHEN bp.bet_price < 0 AND cp.closing_price < 0
                    THEN (ABS(cp.closing_price) / (ABS(cp.closing_price) + 100.0) - ABS(bp.bet_price) / (ABS(bp.bet_price) + 100.0)) * 10000
                    ELSE 0
                END AS clv_bps,
                bp.bet_time,
                cp.close_time
            FROM bet_prices bp
            JOIN closing_prices cp
                ON bp.event_id = cp.event_id
                AND bp.market = cp.market
                AND bp.outcome = cp.outcome
                AND bp.book = cp.book
            WHERE cp.close_time > bp.bet_time
            """,

            # --- LIVE MARKET SUMMARY ---
            """
            CREATE MATERIALIZED VIEW IF NOT EXISTS live_market_summary AS
            SELECT
                event_id,
                sport,
                market,
                outcome,
                COUNT(DISTINCT book) AS book_count,
                MIN(price) AS min_price,
                MAX(price) AS max_price,
                AVG(price)::numeric(10,2) AS avg_price,
                MIN(point) AS min_point,
                MAX(point) AS max_point,
                STDDEV(price)::numeric(10,2) AS price_stddev,
                MAX(last_update) AS latest_update
            FROM live_odds
            GROUP BY event_id, sport, market, outcome
            """,

            # --- SHARP vs RECREATIONAL SPLIT ---
            """
            CREATE MATERIALIZED VIEW IF NOT EXISTS sharp_vs_rec AS
            SELECT
                event_id,
                market,
                outcome,
                AVG(CASE WHEN book IN ('pinnacle','circa','betonline','lowvig') THEN price END) AS sharp_avg_price,
                AVG(CASE WHEN book NOT IN ('pinnacle','circa','betonline','lowvig') THEN price END) AS rec_avg_price,
                COUNT(DISTINCT CASE WHEN book IN ('pinnacle','circa','betonline','lowvig') THEN book END) AS sharp_books,
                COUNT(DISTINCT CASE WHEN book NOT IN ('pinnacle','circa','betonline','lowvig') THEN book END) AS rec_books
            FROM live_odds
            GROUP BY event_id, market, outcome
            """,

            # --- INJURY IMPACT VIEW ---
            """
            CREATE MATERIALIZED VIEW IF NOT EXISTS injury_impact AS
            SELECT
                i.player_name,
                i.team,
                i.sport,
                i.status,
                i.injury_type,
                i.body_part,
                i.updated_at,
                COUNT(DISTINCT o.event_id) AS affected_games
            FROM injuries_source i
            LEFT JOIN live_odds o
                ON o.sport = i.sport
                AND (o.outcome ILIKE '%' || i.team || '%' OR o.outcome ILIKE '%' || i.player_name || '%')
            WHERE i.updated_at > EXTRACT(EPOCH FROM NOW()) - 86400 * 7
            GROUP BY i.player_name, i.team, i.sport, i.status, i.injury_type, i.body_part, i.updated_at
            """,

            # --- WEATHER IMPACT VIEW ---
            """
            CREATE MATERIALIZED VIEW IF NOT EXISTS weather_impact AS
            SELECT
                w.venue_name,
                w.sport,
                w.temperature_f,
                w.wind_mph,
                w.wind_direction,
                w.precipitation_prob,
                w.condition,
                COUNT(DISTINCT o.event_id) AS games_affected
            FROM weather_source w
            LEFT JOIN live_odds o
                ON o.sport = w.sport
            WHERE w.forecast_time > EXTRACT(EPOCH FROM NOW())
              AND w.forecast_time < EXTRACT(EPOCH FROM NOW()) + 86400 * 3
            GROUP BY w.venue_name, w.sport, w.temperature_f, w.wind_mph, w.wind_direction, w.precipitation_prob, w.condition
            """,

            # --- LATE ARRIVAL HANDLING VIEW ---
            """
            CREATE MATERIALIZED VIEW IF NOT EXISTS late_arrival_monitor AS
            SELECT
                event_id,
                market,
                outcome,
                book,
                price,
                point,
                last_update,
                mz_logical_timestamp() AS received_at,
                EXTRACT(EPOCH FROM NOW()) - last_update AS lateness_seconds,
                CASE 
                    WHEN EXTRACT(EPOCH FROM NOW()) - last_update > {allowed_lateness}
                    THEN 'late' ELSE 'on_time'
                END AS arrival_status
            FROM odds_snapshots_source
            WHERE last_update > EXTRACT(EPOCH FROM NOW()) - 3600
            """.format(allowed_lateness=self.config.allowed_lateness_seconds),

            # --- LATE ARRIVAL RECONCILIATION VIEW ---
            """
            CREATE MATERIALIZED VIEW IF NOT EXISTS late_arrival_reconciliation AS
            WITH late AS (
                SELECT
                    event_id,
                    market,
                    outcome,
                    book,
                    price,
                    point,
                    last_update,
                    mz_logical_timestamp() AS received_at
                FROM odds_snapshots_source
                WHERE EXTRACT(EPOCH FROM NOW()) - last_update > {allowed_lateness}
                  AND last_update > EXTRACT(EPOCH FROM NOW()) - 3600
            ),
            current AS (
                SELECT
                    event_id,
                    market,
                    outcome,
                    book,
                    price AS current_price,
                    point AS current_point
                FROM live_odds
            )
            SELECT
                l.event_id,
                l.market,
                l.outcome,
                l.book,
                l.price AS late_price,
                c.current_price,
                l.point AS late_point,
                c.current_point,
                l.received_at,
                CASE
                    WHEN c.current_price IS NOT NULL AND l.price != c.current_price
                    THEN 'correction_needed'
                    ELSE 'late_but_consistent'
                END AS reconciliation_status
            FROM late l
            LEFT JOIN current c
                ON l.event_id = c.event_id
                AND l.market = c.market
                AND l.outcome = c.outcome
                AND l.book = c.book
            """.format(allowed_lateness=self.config.allowed_lateness_seconds),
        ]

        for stmt in view_statements:
            try:
                await self._execute_ddl(stmt.strip())
            except Exception as e:
                logger.warning(f"View creation failed (may already exist): {e}")

    async def _execute_ddl(self, stmt: str) -> None:
        """Execute DDL statement on Materialize."""
        if not self._sync_conn:
            raise RuntimeError("Sync connection not available")
        
        with self._sync_conn.cursor() as cur:
            cur.execute(stmt)

    async def close(self) -> None:
        """Close connections."""
        if self._pool:
            await self._pool.close()
        if self._sync_conn:
            self._sync_conn.close()
        self._initialized = False

    # ============================================================
    # QUERY METHODS
    # ============================================================

    async def get_live_odds(
        self,
        event_id: str = None,
        sport: str = None,
        market: str = None,
        limit: int = 100,
    ) -> List[Dict]:
        """Get current live odds."""
        if not self._pool:
            return []

        query = "SELECT * FROM live_odds WHERE 1=1"
        params = []

        if event_id:
            query += " AND event_id = $1"
            params.append(event_id)
        if sport:
            query += f" AND sport = ${len(params) + 1}"
            params.append(sport)
        if market:
            query += f" AND market = ${len(params) + 1}"
            params.append(market)

        query += f" ORDER BY last_update DESC LIMIT {limit}"

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [dict(row) for row in rows]

    async def get_line_movements(
        self,
        event_id: str = None,
        min_bps: float = 10,
        since: datetime = None,
        limit: int = 100,
    ) -> List[Dict]:
        """Get recent line movements."""
        if not self._pool:
            return []

        query = "SELECT * FROM line_movements WHERE movement_bps >= $1"
        params = [min_bps]

        if event_id:
            query += f" AND event_id = ${len(params) + 1}"
            params.append(event_id)

        if since:
            query += f" AND timestamp >= ${len(params) + 1}"
            params.append(since.timestamp())

        query += f" ORDER BY timestamp DESC LIMIT {limit}"

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [dict(row) for row in rows]

    async def get_clv_snapshots(
        self,
        event_id: str = None,
        sport: str = None,
        since: datetime = None,
        limit: int = 100,
    ) -> List[Dict]:
        """Get CLV snapshots."""
        if not self._pool:
            return []

        query = "SELECT * FROM clv_tracking WHERE 1=1"
        params = []

        if event_id:
            query += f" AND event_id = ${len(params) + 1}"
            params.append(event_id)
        if sport:
            query += f" AND sport = ${len(params) + 1}"
            params.append(sport)
        if since:
            query += f" AND bet_time >= ${len(params) + 1}"
            params.append(since.timestamp())

        query += f" ORDER BY clv_bps DESC LIMIT {limit}"

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [dict(row) for row in rows]

    async def get_market_summary(self, event_id: str) -> Optional[Dict]:
        """Get market summary for an event."""
        if not self._pool:
            return None

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM live_market_summary WHERE event_id = $1",
                event_id
            )
            return dict(row) if row else None

    async def get_sharp_vs_rec(self, event_id: str) -> Optional[Dict]:
        """Get sharp vs recreational split for an event."""
        if not self._pool:
            return None

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM sharp_vs_rec WHERE event_id = $1",
                event_id
            )
            return dict(row) if row else None

    async def get_injury_impact(self, sport: str = None, limit: int = 50) -> List[Dict]:
        """Get injury impact on games."""
        if not self._pool:
            return []

        query = "SELECT * FROM injury_impact WHERE 1=1"
        params = []

        if sport:
            query += f" AND sport = ${len(params) + 1}"
            params.append(sport)

        query += f" ORDER BY affected_games DESC LIMIT {limit}"

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [dict(row) for row in rows]

    async def get_weather_impact(self, sport: str = None, limit: int = 50) -> List[Dict]:
        """Get weather impact on upcoming games."""
        if not self._pool:
            return []

        query = "SELECT * FROM weather_impact WHERE 1=1"
        params = []

        if sport:
            query += f" AND sport = ${len(params) + 1}"
            params.append(sport)

        query += f" ORDER BY games_affected DESC LIMIT {limit}"

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
            return [dict(row) for row in rows]

    async def get_late_arrivals(self, limit: int = 100) -> List[Dict]:
        """Get late-arriving odds records."""
        if not self._pool:
            return []

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT * FROM late_arrival_monitor WHERE arrival_status = 'late' ORDER BY received_at DESC LIMIT {limit}"
            )
            return [dict(row) for row in rows]

    async def get_late_arrival_reconciliation(self, limit: int = 100) -> List[Dict]:
        """Get late arrival reconciliation records."""
        if not self._pool:
            return []

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT * FROM late_arrival_reconciliation ORDER BY received_at DESC LIMIT {limit}"
            )
            return [dict(row) for row in rows]

    # ============================================================
    # TAILING (STREAMING SUBSCRIPTIONS)
    # ============================================================

    async def tail_line_movements(
        self,
        min_bps: float = 25,
    ) -> AsyncGenerator[Dict, None]:
        """Tail line movements in real-time using TAIL."""
        if not self._pool:
            return

        query = f"TAIL line_movements WHERE movement_bps >= {min_bps}"
        
        async with self._pool.acquire() as conn:
            async for row in conn.cursor(query):
                yield dict(row)

    async def tail_clv_updates(self) -> AsyncGenerator[Dict, None]:
        """Tail CLV updates in real-time."""
        if not self._pool:
            return

        query = "TAIL clv_tracking"
        
        async with self._pool.acquire() as conn:
            async for row in conn.cursor(query):
                yield dict(row)

    async def tail_live_odds(
        self,
        event_id: str = None,
    ) -> AsyncGenerator[Dict, None]:
        """Tail live odds updates in real-time."""
        if not self._pool:
            return

        query = "TAIL live_odds"
        if event_id:
            query += f" WHERE event_id = '{event_id}'"
        
        async with self._pool.acquire() as conn:
            async for row in conn.cursor(query):
                yield dict(row)

    async def tail_late_arrivals(self) -> AsyncGenerator[Dict, None]:
        """Tail late-arriving records in real-time."""
        if not self._pool:
            return

        query = "TAIL late_arrival_monitor WHERE arrival_status = 'late'"
        
        async with self._pool.acquire() as conn:
            async for row in conn.cursor(query):
                yield dict(row)

    # ============================================================
    # MATERIALIZATION CONTROL
    # ============================================================

    async def create_index(self, view_name: str, column: str) -> bool:
        """Create index on materialized view column."""
        try:
            await self._execute_ddl(f"CREATE INDEX IF NOT EXISTS idx_{view_name}_{column} ON {view_name} ({column})")
            return True
        except Exception as e:
            logger.warning(f"Index creation failed: {e}")
            return False

    async def get_view_stats(self, view_name: str) -> Dict:
        """Get statistics about a materialized view."""
        if not self._pool:
            return {}

        try:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow(
                    f"SELECT COUNT(*) as row_count FROM {view_name}"
                )
                return {"row_count": row["row_count"]}
        except Exception:
            return {}

    async def get_watermark_info(self) -> Dict:
        """Get watermark information for late arrival monitoring."""
        if not self._pool:
            return {}

        try:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow("""
                    SELECT 
                        MAX(last_update) as max_event_time,
                        MAX(mz_logical_timestamp()) as max_processing_time,
                        EXTRACT(EPOCH FROM NOW()) - MAX(last_update) as max_lateness_seconds
                    FROM odds_snapshots_source
                """)
                return dict(row) if row else {}
        except Exception:
            return {}


# ============================================================
# LIVE BETTING LOOP INTEGRATION
# ============================================================

class MaterializeLiveLoop:
    """
    Enhanced live betting loop using Materialize streaming views.
    Replaces polling with TAIL subscriptions.
    """

    def __init__(
        self,
        db,
        materialize: MaterializeAdapter,
        config: Any = None,
    ):
        self.db = db
        self.mz = materialize
        self.config = config
        self._running = False
        self._tasks: List[asyncio.Task] = []

    async def start(self) -> None:
        """Start the live loop with Materialize tails."""
        if not self.mz._initialized:
            await self.mz.initialize()

        self._running = True

        # Start tail tasks
        self._tasks = [
            asyncio.create_task(self._tail_line_movements()),
            asyncio.create_task(self._tail_clv_updates()),
            asyncio.create_task(self._tail_live_odds()),
            asyncio.create_task(self._tail_late_arrivals()),
            asyncio.create_task(self._periodic_market_scan()),
        ]

        logger.info("Materialize live loop started")

    async def stop(self) -> None:
        """Stop the live loop."""
        self._running = False
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        logger.info("Materialize live loop stopped")

    async def _tail_line_movements(self) -> None:
        """Tail line movements and trigger alerts."""
        try:
            async for movement in self.mz.tail_line_movements(min_bps=25):
                if not self._running:
                    break
                
                # Check if this is a significant move
                if movement["is_steam"] or abs(movement["movement_bps"]) > 50:
                    await self._handle_steam_move(movement)
                elif abs(movement["movement_bps"]) > 25:
                    await self._handle_line_move(movement)
                    
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Line movement tail error: {e}")

    async def _tail_clv_updates(self) -> None:
        """Tail CLV updates and log significant ones."""
        try:
            async for clv in self.mz.tail_clv_updates():
                if not self._running:
                    break
                
                if abs(clv.get("clv_bps", 0)) > 50:
                    await self._log_significant_clv(clv)
                    
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"CLV tail error: {e}")

    async def _tail_live_odds(self) -> None:
        """Tail live odds for real-time market monitoring."""
        try:
            async for odds in self.mz.tail_live_odds():
                if not self._running:
                    break
                
                # Could trigger on specific conditions
                pass
                    
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Live odds tail error: {e}")

    async def _tail_late_arrivals(self) -> None:
        """Tail late-arriving records and log/reconcile."""
        try:
            async for late in self.mz.tail_late_arrivals():
                if not self._running:
                    break
                
                logger.warning(f"LATE ARRIVAL: event={late['event_id']} book={late['book']} "
                              f"lateness={late['lateness_seconds']:.0f}s")
                
                # Trigger reconciliation check
                await self._check_late_reconciliation(late)
                    
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Late arrival tail error: {e}")

    async def _check_late_reconciliation(self, late_record: Dict) -> None:
        """Check if late arrival needs reconciliation."""
        if not self._pool:
            return

        try:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow("""
                    SELECT * FROM late_arrival_reconciliation
                    WHERE event_id = $1 AND market = $2 AND outcome = $3 AND book = $4
                    ORDER BY received_at DESC LIMIT 1
                """, late_record['event_id'], late_record['market'], 
                     late_record['outcome'], late_record['book'])
                
                if row and row['reconciliation_status'] == 'correction_needed':
                    logger.warning(f"RECONCILIATION NEEDED: {row['event_id']} {row['market']} "
                                  f"late_price={row['late_price']} current={row['current_price']}")
                    # Could trigger re-scoring of affected picks
        except Exception as e:
            logger.error(f"Reconciliation check failed: {e}")

    async def _tail_live_odds(self) -> None:
        """Tail live odds for real-time market monitoring."""
        try:
            async for odds in self.mz.tail_live_odds():
                if not self._running:
                    break
                
                # Could trigger on specific conditions
                pass
                    
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Live odds tail error: {e}")

    async def _periodic_market_scan(self) -> None:
        """Periodic full market scan for opportunities."""
        while self._running:
            try:
                await asyncio.sleep(60)  # Every minute
                
                # Scan for opportunities
                await self._scan_for_opportunities()
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Market scan error: {e}")
                await asyncio.sleep(10)

    async def _scan_for_opportunities(self) -> None:
        """Scan Materialize views for betting opportunities."""
        try:
            # Get live market summaries
            # Query for events with high sharp/rec divergence
            # Check for line value vs sharp consensus
            pass
        except Exception as e:
            logger.error(f"Opportunity scan error: {e}")

    async def _handle_steam_move(self, movement: Dict) -> None:
        """Handle detected steam move."""
        logger.info(f"STEAM MOVE: {movement['event_id']} {movement['market']} {movement['outcome']} "
                   f"{movement['old_price']}->{movement['new_price']} ({movement['movement_bps']:.0f} bps)")
        
        # Could trigger immediate pick generation
        # await self._generate_pick_from_steam(movement)

    async def _handle_line_move(self, movement: Dict) -> None:
        """Handle regular line move."""
        logger.debug(f"LINE MOVE: {movement['event_id']} {movement['market']} "
                    f"{movement['old_price']}->{movement['new_price']} ({movement['movement_bps']:.0f} bps)")

    async def _log_significant_clv(self, clv: Dict) -> None:
        """Log significant CLV."""
        logger.info(f"SIGNIFICANT CLV: {clv['event_id']} {clv['market']} "
                   f"bet={clv['bet_price']} close={clv['closing_price']} "
                   f"CLV={clv['clv_bps']:.0f} bps")


# ============================================================
# FACTORY
# ============================================================

_materialize_adapter: Optional[MaterializeAdapter] = None
_materialize_live_loop: Optional[MaterializeLiveLoop] = None


def get_materialize_adapter(config: MaterializeConfig = None) -> MaterializeAdapter:
    """Get or create global Materialize adapter."""
    global _materialize_adapter
    if _materialize_adapter is None:
        _materialize_adapter = MaterializeAdapter(config or MaterializeConfig())
    return _materialize_adapter


def get_materialize_live_loop(
    db,
    materialize: MaterializeAdapter = None,
    config: Any = None,
) -> MaterializeLiveLoop:
    """Get or create global Materialize live loop."""
    global _materialize_live_loop
    if _materialize_live_loop is None:
        _materialize_live_loop = MaterializeLiveLoop(db, materialize or get_materialize_adapter(), config)
    return _materialize_live_loop


def initialize_materialize(
    config: MaterializeConfig = None,
) -> MaterializeAdapter:
    """Initialize Materialize globally."""
    adapter = get_materialize_adapter(config)
    return adapter