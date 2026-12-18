import asyncio
from types import SimpleNamespace

from statscout.agents.event_bus import EventBus
from statscout.scheduled_cycle import run_scheduled_cycle


def test_scheduled_cycle_scores_and_generates_picks(capsys, temp_db):
    bus = EventBus()

    async def on_budget(event):
        await bus.publish("budget.computed", {
            "request_id": event.data["request_id"],
            "state": {
                "run_cap": 100,
                "slate_budget": 50,
                "active_leagues_today": ["basketball_nba"],
            },
        })

    async def on_live_odds(event):
        # Mock live odds to return no live events
        await bus.publish("live.odds_response", {
            "request_id": event.data.get("request_id", ""),
            "results": {},
        })

    async def on_features(event):
        await bus.publish("features.pre_game_response", {
            "request_id": event.data["request_id"],
            "results": {
                "odds": {
                    "basketball_nba": [{
                        "id": "event-1",
                        "home_team": "Home",
                        "away_team": "Away",
                        "commence_time": "2026-12-18T00:00:00Z",
                        "bookmakers": [{
                            "key": "fanduel",
                            "markets": [{
                                "key": "h2h",
                                "outcomes": [{"name": "Home", "price": -110}],
                            }],
                        }],
                    }],
                },
                "odds_errors": {},
            },
        })

    async def on_score(event):
        await bus.publish("score.game.response", {
            "request_id": event.data["request_id"],
            "model_prob": 0.6,
            "category_scores": {"market": 1.0},
        })

    async def on_gate(event):
        await bus.publish("gates.single_result", {
            "request_id": event.data["request_id"],
            "decision": {
                "candidate_id": "event-1_h2h_Home",
                "final_decision": True,
            },
        })

    async def on_picks(event):
        assert len(event.data["candidates"]) == 1
        await bus.publish("picks.generated", {
            "request_id": event.data["request_id"],
            "picks": [{
                "event_id": "event-1",
                "sport": "basketball_nba",
                "market": "h2h",
                "side": "Home",
                "best_price": -110,
                "model_prob": 0.6,
                "implied_prob": 0.5238,
                "edge": 0.0762,
                "stake": None,
                "category_scores": {"market": 1.0},
            }],
        })

    bus.subscribe("budget.compute", on_budget)
    bus.subscribe("features.pre_game_request", on_features)
    bus.subscribe("score.game.request", on_score)
    bus.subscribe("gates.evaluate_single", on_gate)
    bus.subscribe("picks.generate_request", on_picks)
    bus.subscribe("live.odds_request", on_live_odds)

    async def flush_pending_picks():
        return None

    orchestrator = SimpleNamespace(
        config=SimpleNamespace(agent_configs={
            "risk_engine": {
                "live_gates": {}  # Disable live gates
            }
        }),
        event_bus=bus,
        _db=temp_db,
        _flush_pending_picks=flush_pending_picks,
    )

    asyncio.run(run_scheduled_cycle(orchestrator))

    output = capsys.readouterr().out
    assert "Built 1 raw candidates" in output
    assert "Scored 1 candidates" in output
    assert "Generated 1 picks" in output
    assert "Persisted 1/1 picks" in output
    assert temp_db.execute("SELECT COUNT(*) FROM picks").fetchone()[0] == 1
