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


def public_for_event(db, event_id: str) -> dict | None:
    """Get public betting % for an event.
    Returns {"home": 0.6, "away": 0.4} or None if no data."""
    all_pct = load_public_pct()
    return all_pct.get(event_id)


def save_public_pct(data: dict):
    """Manually save public betting % to local file (for manual entry)."""
    with open(PUBLIC_FILE, "w") as f:
        json.dump(data, f, indent=2)
