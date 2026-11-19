"""Secrets from env; if .env exists locally, load it (python-dotenv). Never print or commit."""
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)  # CI secrets.* env must win over any stray local .env
except ImportError:
    pass
import os
# Never hardcode keys here.
ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "").strip()
CFBD_API_KEY = os.environ.get("CFBD_API_KEY", "").strip()
BALLDONTLIE_API_KEY = os.environ.get("BALLDONTLIE_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").split("#")[0].strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").split("#")[0].strip()
def odds_api_keys() -> list[str]:
    """All configured Odds API keys: ODDS_API_KEYS (comma-separated) or single ODDS_API_KEY."""
    raw = os.environ.get("ODDS_API_KEYS", "") or ODDS_API_KEY
    return [k.strip() for k in raw.split(",") if k.strip()]
