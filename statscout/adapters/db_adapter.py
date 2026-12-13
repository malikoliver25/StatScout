"""
Database Adapter - Implements DatabaseAdapter protocol.
"""
from typing import Any, Optional, Dict, List, Tuple
from statscout.core.protocols import DatabaseAdapter
from statscout import db as dbmod


class DatabaseAdapterImpl:
    """Concrete implementation of DatabaseAdapter."""
    
    def connect(self) -> Any:
        """Get database connection."""
        return dbmod.connect()
    
    def migrate(self, db: Any) -> None:
        """Run migrations."""
        dbmod.migrate(db)
    
    def execute(self, db: Any, query: str, params: Tuple = ()) -> Any:
        """Execute query."""
        return db.execute(query, params)
    
    def fetch_one(self, db: Any, query: str, params: Tuple = ()) -> Optional[Dict]:
        """Fetch single row."""
        row = db.execute(query, params).fetchone()
        return dict(row) if row else None
    
    def fetch_all(self, db: Any, query: str, params: Tuple = ()) -> List[Dict]:
        """Fetch all rows."""
        rows = db.execute(query, params).fetchall()
        return [dict(r) for r in rows]
    
    # Additional helper methods for common operations
    def log_credit(self, db: Any, sport: str, market: str, credits: int) -> None:
        """Log credit usage."""
        dbmod.log_credit(db, sport, market, credits)
    
    def daily_credits(self, db: Any) -> Dict[str, float]:
        """Get daily credits used."""
        return dbmod.daily_credits(db)
    
    def commit(self, db: Any) -> None:
        """Commit transaction."""
        dbmod.commit(db)