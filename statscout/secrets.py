"""Secrets from env; if .env exists locally, load it (python-dotenv). Never print or commit."""
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass
import os
# Never hardcode keys here.
ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "")
CFBD_API_KEY = os.environ.get("CFBD_API_KEY", "")
BALLDONTLIE_API_KEY = os.environ.get("BALLDONTLIE_API_KEY", "")
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
def odds_api_keys() -> list[str]:
    """All configured Odds API keys: ODDS_API_KEYS (comma-separated) or single ODDS_API_KEY."""
    raw = os.environ.get("ODDS_API_KEYS", "") or ODDS_API_KEY
    return [k.strip() for k in raw.split(",") if k.strip()]
