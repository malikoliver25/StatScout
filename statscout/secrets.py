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
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
