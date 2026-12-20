"""Run the StatScout scheduled cycle from CI (blacksmith/github actions).

Mirrors .github/workflows/daily-scheduled-cycle.yml's inline python:
loads config.yaml, builds StatscoutConfig, and awaits statscout.main.run
with notify=True so Telegram alerts fire.
"""
import asyncio
import sys

import yaml
from statscout.config_models import StatscoutConfig
from statscout.main import run


async def main() -> None:
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    config = StatscoutConfig(**cfg)
    await run(config, notify=True, agent_pipeline=False, hybrid_enabled=True)


if __name__ == "__main__":
    asyncio.run(main())
    sys.exit(0)
