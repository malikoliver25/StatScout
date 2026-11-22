#!/bin/bash
# launchd PATH doesn't include /usr/local/bin, so the .venv symlink chain (-> /usr/local/opt/python@3.15)
# launchd doesn't load .env — source it explicitly so TELEGRAM_*/ODDS_* are set.
set -a; [ -f /Users/malikoliver/statscout/.env ] && . /Users/malikoliver/statscout/.env; set +a
# launchd PATH doesn't include /usr/local/bin, so the .venv symlink chain (-> /usr/local/opt/python@3.15)
# can fail to resolve. Invoke the interpreter by absolute target path instead.
exec /usr/local/opt/python@3.15/bin/python3.15 -m statscout.notify.telegram poll
