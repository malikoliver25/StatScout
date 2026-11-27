"""Public betting percentage provider.

Free tier: read from local JSON file (statscout/public_betting.json) that you
manually update from free sources (Action Network tweet screenshots, etc.).

Paid upgrade: replace _fetch_public_pct() with a real API call
(Action Network, VSIN, Covers all charge for public % data).

Returns dict: {event_id: {"home": pct, "away": pct}} where pct is 0.0-1.0
representing % of public bets on that side.
"""
import json
import os

PUBLIC_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "public_betting.json")


def load_public_pct() -> dict:
    """Load public betting percentages from local JSON file.
    Returns {} if file doesn't exist or is invalid."""
    try:
        with open(PUBLIC_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def load_public_pct_full() -> dict:
    """Like load_public_pct but returns the raw map including per-market public %.
    Schema: {event_id: {"home": p, "away": p, "spread": {"fav": p, "dog": p},
    "total": {"over": p, "under": p}}} — any subset of keys is fine; missing keys
    just leave that RLM check inert. p is 0.0-1.0."""
    try:
        with open(PUBLIC_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


