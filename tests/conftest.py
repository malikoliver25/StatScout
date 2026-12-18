"""
pytest configuration and fixtures for StatScout tests.
"""
import pytest
import tempfile
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Force dry-run mode for ALL tests to prevent live API calls
os.environ.setdefault("STATSCOUT_DRY_RUN", "1")


@pytest.fixture
def temp_db():
    """Create a temporary database for testing."""
    from statscout import db as dbmod
    
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        db = dbmod.connect(db_path)
        dbmod.migrate(db)
        yield db
        db.close()


@pytest.fixture
def temp_db_path():
    """Create a temporary database path for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield os.path.join(tmpdir, "test.db")


@pytest.fixture
def sample_pick():
    """Create a sample pick for testing."""
    from statscout.domain.models import Pick, Market, MarketType, BetType
    
    market = Market(
        key="americanfootball_nfl:spreads",
        type=MarketType.SPREADS,
        sport="americanfootball_nfl",
        line=-3.5,
    )
    
    return Pick(
        event_id="test_event_123",
        sport="americanfootball_nfl",
        market=market,
        side="home",
        line=-3.5,
        price=-110,
        book="draftkings",
        edge=0.05,
        confidence=0.58,
        kelly_units=1.2,
        bet_type=BetType.SPREAD,
    )


@pytest.fixture
def sample_gate_config():
    """Create a sample gate config for testing."""
    from statscout.domain.models import GateConfig
    
    return GateConfig(
        market="americanfootball_nfl:spreads",
        min_edge=0.03,
        max_edge=0.15,
        min_model_prob=0.55,
        max_cv=0.45,
        min_price=-140,
        max_price=300,
    )


@pytest.fixture
def sample_game():
    """Create a sample game for testing."""
    from statscout.domain.models import Game, Team
    from datetime import datetime
    
    home_team = Team(abbr="KC", name="Kansas City Chiefs", sport="americanfootball_nfl")
    away_team = Team(abbr="BUF", name="Buffalo Bills", sport="americanfootball_nfl")
    
    return Game(
        id="test_game_123",
        sport="americanfootball_nfl",
        home_team=home_team,
        away_team=away_team,
        game_date=datetime(2026, 12, 15, 20, 0),
        is_live=False,
    )


@pytest.fixture(autouse=True)
def reset_correlation_ids():
    """Reset correlation IDs before each test."""
    from statscout.core.logging import clear_context
    clear_context()
    yield
    clear_context()


@pytest.fixture
def mock_config():
    """Create a mock config for testing."""
    from statscout.config_models import StatscoutConfig, BankrollConfig, AutoMarketConfig
    
    return StatscoutConfig(
        bankroll=BankrollConfig(bankroll_units=100, cap_pct_of_bankroll=0.03),
        auto_markets=AutoMarketConfig(
            enabled=True,
            min_samples=20,
            game_markets=["h2h", "spreads", "totals"],
            prop_markets={
                "americanfootball_nfl": ["player_pass_yds", "player_rush_yds", "player_receptions"]
            }
        )
    )


# Async test support
@pytest.fixture
def event_loop():
    """Create event loop for async tests."""
    import asyncio
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# Markers
def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "unit: marks tests as unit tests")
    config.addinivalue_line("markers", "async_test: marks tests as async")


# Async test helper
pytest_asyncio = pytest.importorskip("pytest_asyncio", reason="pytest-asyncio required for async tests")