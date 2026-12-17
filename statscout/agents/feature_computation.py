"""
FeatureComputationAgent - Computes advanced sports analytics features from raw data.
Supports NFL (nflverse), NBA (tracking), MLB (Statcast), Soccer (tracking).
Writes computed features to player_tracking_profiles.metrics_json.
"""
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import asyncio
import json
import math
import statistics
from collections import defaultdict

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from .. import db as dbmod
from ..engine.odds_math import american_to_decimal
from .feature_fetch import fetch_all_pre_game_features


class ComputeSchedule(str, Enum):
    """When to compute features."""
    POST_GAME = "post_game"      # After each game
    WEEKLY = "weekly"            # Weekly rolling updates
    SEASONAL = "seasonal"        # End-of-season aggregates


@dataclass
class NFLFeatureConfig:
    """NFL feature computation configuration."""
    min_plays: int = 20
    min_targets: int = 10
    min_snaps: int = 50
    air_yards_weight: float = 0.4
    target_share_weight: float = 0.3
    rz_share_weight: float = 0.2
    separation_weight: float = 0.1


@dataclass
class NBAFeatureConfig:
    """NBA feature computation configuration."""
    min_minutes: int = 100
    min_possessions: int = 50
    gravity_weight: float = 0.3
    spacing_weight: float = 0.2
    play_type_weight: float = 0.3
    rim_protection_weight: float = 0.2


@dataclass
class MLBFeatureConfig:
    """MLB feature computation configuration."""
    min_pa: int = 50
    min_bbe: int = 20
    xba_weight: float = 0.3
    xslg_weight: float = 0.3
    spin_weight: float = 0.2
    platoon_weight: float = 0.2


class FeatureComputationAgent(BaseAgent):
    """
    Computes advanced analytics features from raw tracking/play-by-play data.
    
    NFL: air_yards, WOPR, EPA, target_share, rz_share, pressure_rate, separation, yac, speed
    NBA: gravity_score, spacing_score, play_type_freq, rim_protection, pnr_defense, shot_contest_rate
    MLB: xBA, xSLG, xwOBA, spin_rate, horizontal_break, vertical_break, exit_velo, launch_angle, hard_hit_rate, barrel_rate
    Soccer: PPDA, high_press_success, set_piece_xG, buildup_xG, progressive_passes, team_xG
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus = None):
        super().__init__(config, event_bus)
        self._db = None
        self._nfl_config = NFLFeatureConfig()
        self._nba_config = NBAFeatureConfig()
        self._mlb_config = MLBFeatureConfig()
        self._compute_queue: asyncio.Queue = asyncio.Queue()
        self._worker_tasks: List[asyncio.Task] = []
        
    async def _on_start(self) -> None:
        """Initialize feature computation agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        await self._create_tables()
        
        # Start computation workers
        num_workers = self.config.config.get("max_concurrent_computations", 3)
        for i in range(num_workers):
            task = asyncio.create_task(self._computation_worker(i))
            self._worker_tasks.append(task)
        
        # Subscribe to events
        if self.event_bus:
            self.event_bus.subscribe("game.final", self._on_game_final)
            self.event_bus.subscribe("weekly.refresh", self._on_weekly_refresh)
            self.event_bus.subscribe("seasonal.refresh", self._on_seasonal_refresh)
            self.event_bus.subscribe("feature.compute_request", self._on_compute_request)
            self.event_bus.subscribe("player.updated", self._on_player_updated)
            self.event_bus.subscribe("features.pre_game_request", self._on_pre_game_request)
        
        print(f"[FeatureComputationAgent] Started with {num_workers} workers")
    
    async def _on_pre_game_request(self, event: Event) -> None:
        """Fetch all pre-game features for scheduled run (replaces main.py fetch logic)."""
        data = event.data
        request_id = data.get("request_id")
        sports = data.get("sports", [])
        budget = data.get("budget", 100)
        
        print(f"[FeatureComputationAgent] Fetching pre-game features for {sports} (budget={budget})")
        
        try:
            # Use unified feature fetch module
            results = await fetch_all_pre_game_features(
                db=self._db,
                config=self.config.config,
                sports=sports,
                budget=budget
            )
            
            if self.event_bus:
                await self.event_bus.publish("features.pre_game_response", {
                    "request_id": request_id,
                    "results": results,
                })
        except Exception as e:
            print(f"[FeatureComputationAgent] Pre-game fetch error: {e}")
            if self.event_bus:
                await self.event_bus.publish("features.pre_game_response", {
                    "request_id": request_id,
                    "error": str(e),
                })
        
        print(f"[FeatureComputationAgent] Started with {num_workers} workers")
        
    async def _on_stop(self) -> None:
        """Stop computation workers."""
        for task in self._worker_tasks:
            task.cancel()
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        if self._db:
            self._db.close()
        print("[FeatureComputationAgent] Stopped")
        
    async def _run_once(self) -> None:
        """Periodic check for stale features."""
        await self._check_stale_features()
        
    async def _create_tables(self) -> None:
        """Create tables for feature computation tracking."""
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS feature_computation_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_id TEXT NOT NULL,
                entity_type TEXT NOT NULL,  -- player, team
                sport TEXT NOT NULL,
                schedule TEXT NOT NULL,     -- post_game, weekly, seasonal
                features_computed TEXT,     -- JSON list of feature names
                records_processed INTEGER,
                compute_time_ms INTEGER,
                status TEXT,                -- success, failed, partial
                error_message TEXT,
                created_at REAL DEFAULT (strftime('%s', 'now'))
            );
            
            CREATE INDEX IF NOT EXISTS idx_feature_log_entity 
                ON feature_computation_log(entity_id, entity_type, sport);
                
            CREATE INDEX IF NOT EXISTS idx_feature_log_schedule 
                ON feature_computation_log(schedule, created_at);
                
            CREATE TABLE IF NOT EXISTS raw_data_sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sport TEXT NOT NULL,
                source_type TEXT NOT NULL,  -- nflverse, nba_tracking, statcast, soccer_tracking
                data_date TEXT NOT NULL,
                records_count INTEGER,
                file_path TEXT,
                checksum TEXT,
                loaded_at REAL DEFAULT (strftime('%s', 'now'))
            );
            
            CREATE INDEX IF NOT EXISTS idx_raw_data_sport_date 
                ON raw_data_sources(sport, data_date);
        """)
        
    async def _check_stale_features(self) -> None:
        """Check for features that haven't been updated recently."""
        now = datetime.utcnow().timestamp()
        
        # Check player features staleness
        stale_players = self._db.execute("""
            SELECT p.entity_id, p.entity_type, p.sport,
                   MAX(l.created_at) as last_computed
            FROM player_tracking_profiles p
            LEFT JOIN feature_computation_log l
                ON l.entity_id = p.entity_id
                AND l.entity_type = p.entity_type
                AND l.sport = p.sport
            GROUP BY p.entity_id, p.entity_type, p.sport
            HAVING last_computed IS NULL 
                OR (last_computed < ? AND p.updated_at > last_computed)
        """, (now - 86400 * 7,)).fetchall()  # 7 days stale
        
        for row in stale_players:
            await self._queue_computation(
                entity_id=row["entity_id"],
                entity_type=row["entity_type"],
                sport=row["sport"],
                schedule=ComputeSchedule.WEEKLY.value,
                reason="stale_features"
            )
            
    async def _queue_computation(self, entity_id: str, entity_type: str, sport: str, 
                                  schedule: str, reason: str = "scheduled") -> None:
        """Queue a feature computation task."""
        await self._compute_queue.put({
            "entity_id": entity_id,
            "entity_type": entity_type,
            "sport": sport,
            "schedule": schedule,
            "reason": reason,
            "queued_at": datetime.utcnow().timestamp()
        })
        
    async def _computation_worker(self, worker_id: int) -> None:
        """Background worker to process computation tasks."""
        while True:
            try:
                task = await self._compute_queue.get()
                await self._process_computation(task)
                self._compute_queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[FeatureComputationAgent] Worker {worker_id} error: {e}")
                
    async def _process_computation(self, task: Dict) -> None:
        """Process a single computation task."""
        entity_id = task["entity_id"]
        entity_type = task["entity_type"]
        sport = task["sport"]
        schedule = task["schedule"]
        reason = task["reason"]
        
        start_time = datetime.utcnow()
        features_computed = []
        records_processed = 0
        status = "success"
        error_message = None
        
        try:
            if sport == "americanfootball_nfl":
                features_computed, records_processed = await self._compute_nfl_features(
                    entity_id, entity_type, schedule
                )
            elif sport == "basketball_nba":
                features_computed, records_processed = await self._compute_nba_features(
                    entity_id, entity_type, schedule
                )
            elif sport == "baseball_mlb":
                features_computed, records_processed = await self._compute_mlb_features(
                    entity_id, entity_type, schedule
                )
            elif sport == "soccer":
                features_computed, records_processed = await self._compute_soccer_features(
                    entity_id, entity_type, schedule
                )
            else:
                raise ValueError(f"Unknown sport: {sport}")
                
        except Exception as e:
            status = "failed"
            error_message = str(e)
            print(f"[FeatureComputationAgent] Computation failed for {entity_id}: {e}")
            
        compute_time_ms = int((datetime.utcnow() - start_time).total_seconds() * 1000)
        
        # Log computation
        self._db.execute("""
            INSERT INTO feature_computation_log 
            (entity_id, entity_type, sport, schedule, features_computed, records_processed, 
             compute_time_ms, status, error_message)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            entity_id, entity_type, sport, schedule,
            json.dumps(features_computed),
            records_processed,
            compute_time_ms,
            status,
            error_message
        ))
        self._db.commit()
        
        # Publish completion event
        if self.event_bus:
            await self.event_bus.publish("feature.computation_complete", {
                "entity_id": entity_id,
                "entity_type": entity_type,
                "sport": sport,
                "schedule": schedule,
                "features": features_computed,
                "records": records_processed,
                "status": status
            })
            
    # ============================================================
    # NFL Feature Computation
    # ============================================================
    
    async def _compute_nfl_features(self, entity_id: str, entity_type: str, schedule: str) -> Tuple[List[str], int]:
        """Compute NFL features for a player or team."""
        features = []
        records = 0
        
        if entity_type == "player":
            # Get raw data from nflverse-style tables
            raw_data = self._db.execute("""
                SELECT * FROM nfl_player_weekly
                WHERE player_id = ? AND season >= ?
                ORDER BY season DESC, week DESC
            """, (entity_id, self._get_current_season() - 2)).fetchall()
            
            if not raw_data:
                return features, records
                
            records = len(raw_data)
            
            # Compute air_yards
            air_yards_data = [r["air_yards"] for r in raw_data if r["air_yards"] is not None]
            if air_yards_data:
                features.append("air_yards")
                self._update_profile_metric(entity_id, "air_yards", {
                    "mean": statistics.mean(air_yards_data),
                    "total": sum(air_yards_data),
                    "per_target": statistics.mean(air_yards_data) / max(1, sum(1 for r in raw_data if r["targets"])),
                    "games": len(air_yards_data)
                })
                
            # Compute air_yards_share
            team_air_yards = self._db.execute("""
                SELECT SUM(air_yards) as total FROM nfl_player_weekly
                WHERE team = (SELECT team FROM nfl_player_weekly WHERE player_id = ? LIMIT 1)
                AND season = ? AND week = ?
            """, (entity_id, raw_data[0]["season"], raw_data[0]["week"])).fetchone()
            
            if team_air_yards and team_air_yards["total"]:
                player_air = sum(r["air_yards"] for r in raw_data if r["air_yards"])
                share = player_air / team_air_yards["total"] if team_air_yards["total"] > 0 else 0
                features.append("air_yards_share")
                self._update_profile_metric(entity_id, "air_yards_share", share)
                
            # Compute target_share
            team_targets = self._db.execute("""
                SELECT SUM(targets) as total FROM nfl_player_weekly
                WHERE team = (SELECT team FROM nfl_player_weekly WHERE player_id = ? LIMIT 1)
                AND season = ? AND week = ?
            """, (entity_id, raw_data[0]["season"], raw_data[0]["week"])).fetchone()
            
            if team_targets and team_targets["total"]:
                player_targets = sum(r["targets"] for r in raw_data if r["targets"])
                share = player_targets / team_targets["total"] if team_targets["total"] > 0 else 0
                features.append("target_share")
                self._update_profile_metric(entity_id, "target_share", share)
                
            # Compute WOPR (Weighted Opportunity Rating)
            # WOPR = 1.5 * target_share + 0.7 * air_yards_share
            if "target_share" in features and "air_yards_share" in features:
                # Get the values we just computed
                profile = self._db.execute(
                    "SELECT metrics_json FROM player_tracking_profiles WHERE player_id = ?",
                    (entity_id,)
                ).fetchone()
                if profile and profile["metrics_json"]:
                    metrics = json.loads(profile["metrics_json"])
                    ts = metrics.get("target_share", {}).get("value", 0) if isinstance(metrics.get("target_share"), dict) else metrics.get("target_share", 0)
                    ays = metrics.get("air_yards_share", {}).get("value", 0) if isinstance(metrics.get("air_yards_share"), dict) else metrics.get("air_yards_share", 0)
                    wopr = 1.5 * ts + 0.7 * ays
                    features.append("wopr")
                    self._update_profile_metric(entity_id, "wopr", wopr)
                    
            # Compute red_zone_target_share
            rz_targets = [r["rz_targets"] for r in raw_data if r["rz_targets"] is not None]
            team_rz_targets = self._db.execute("""
                SELECT SUM(rz_targets) as total FROM nfl_player_weekly
                WHERE team = (SELECT team FROM nfl_player_weekly WHERE player_id = ? LIMIT 1)
                AND season = ? AND week = ?
            """, (entity_id, raw_data[0]["season"], raw_data[0]["week"])).fetchone()
            
            if team_rz_targets and team_rz_targets["total"] and rz_targets:
                player_rz = sum(rz_targets)
                share = player_rz / team_rz_targets["total"] if team_rz_targets["total"] > 0 else 0
                features.append("rz_target_share")
                self._update_profile_metric(entity_id, "rz_target_share", share)
                
            # Compute EPA (Expected Points Added) per play
            epa_data = [r["epa"] for r in raw_data if r["epa"] is not None]
            if epa_data:
                features.append("epa_per_play")
                self._update_profile_metric(entity_id, "epa_per_play", {
                    "mean": statistics.mean(epa_data),
                    "total": sum(epa_data),
                    "plays": len(epa_data)
                })
                
            # Compute pressure_rate_allowed (for OL)
            pressures = [r["pressures_allowed"] for r in raw_data if r["pressures_allowed"] is not None]
            pass_blocks = [r["pass_blocks"] for r in raw_data if r["pass_blocks"] is not None]
            if pressures and pass_blocks:
                total_pressures = sum(pressures)
                total_blocks = sum(pass_blocks)
                if total_blocks > 0:
                    features.append("pressure_rate_allowed")
                    self._update_profile_metric(entity_id, "pressure_rate_allowed", total_pressures / total_blocks)
                    
            # Compute snap rates by alignment
            for alignment in ["slot", "outside", "inline"]:
                snaps = [r.get(f"snaps_{alignment}") for r in raw_data if r.get(f"snaps_{alignment}") is not None]
                total_snaps = [r["total_snaps"] for r in raw_data if r["total_snaps"]]
                if snaps and total_snaps:
                    avg_snaps = statistics.mean(snaps)
                    avg_total = statistics.mean(total_snaps)
                    if avg_total > 0:
                        features.append(f"snap_rate_{alignment}")
                        self._update_profile_metric(entity_id, f"snap_rate_{alignment}", avg_snaps / avg_total)
                        
            # Compute separation (for receivers)
            sep_data = [r["separation"] for r in raw_data if r["separation"] is not None]
            if sep_data:
                features.append("separation")
                self._update_profile_metric(entity_id, "separation", {
                    "mean": statistics.mean(sep_data),
                    "p90": sorted(sep_data)[int(0.9 * len(sep_data))]
                })
                
            # Compute YAC (Yards After Catch)
            yac_data = [r["yac"] for r in raw_data if r["yac"] is not None]
            if yac_data:
                features.append("yac")
                self._update_profile_metric(entity_id, "yac", {
                    "mean": statistics.mean(yac_data),
                    "total": sum(yac_data),
                    "per_reception": statistics.mean(yac_data) / max(1, sum(1 for r in raw_data if r["receptions"]))
                })
                
            # Compute speed (max speed in mph)
            speed_data = [r["max_speed"] for r in raw_data if r["max_speed"] is not None]
            if speed_data:
                features.append("speed")
                self._update_profile_metric(entity_id, "speed", {
                    "max": max(speed_data),
                    "mean": statistics.mean(speed_data)
                })
                
        elif entity_type == "team":
            # Team-level NFL features
            # Get team game logs for play-type frequencies
            raw_data = self._db.execute("""
                SELECT * FROM nfl_team_game_logs
                WHERE team_id = ? AND season >= ?
                ORDER BY game_date DESC
            """, (entity_id, self._get_current_season() - 1)).fetchall()
            
            if raw_data:
                records = len(raw_data)
                
                # Play-type frequencies (RPO%, play-action%, motion%)
                play_types = ["rpo_pct", "play_action_pct", "motion_pct", "shotgun_pct", "under_center_pct"]
                for pt in play_types:
                    freq_data = [r.get(pt) for r in raw_data if r.get(pt) is not None]
                    if freq_data:
                        features.append(f"team_{pt}")
                        self._update_profile_metric(entity_id, f"team_{pt}", statistics.mean(freq_data))
                        
                # Pass/run ratio
                pass_plays = [r.get("pass_plays", 0) for r in raw_data]
                rush_plays = [r.get("rush_plays", 0) for r in raw_data]
                if pass_plays and rush_plays:
                    total_pass = sum(p for p in pass_plays if p)
                    total_rush = sum(r for r in rush_plays if r)
                    if total_pass + total_rush > 0:
                        features.append("team_pass_rate")
                        self._update_profile_metric(entity_id, "team_pass_rate", total_pass / (total_pass + total_rush))
                        
                # Red zone play-type frequencies
                rz_play_types = ["rz_pass_pct", "rz_rush_pct", "rz_play_action_pct"]
                for pt in rz_play_types:
                    freq_data = [r.get(pt) for r in raw_data if r.get(pt) is not None]
                    if freq_data:
                        features.append(f"team_{pt}")
                        self._update_profile_metric(entity_id, f"team_{pt}", statistics.mean(freq_data))
                        
                # Down-distance tendencies
                dd_tendencies = ["first_down_pass_pct", "second_down_pass_pct", "third_down_pass_pct"]
                for pt in dd_tendencies:
                    freq_data = [r.get(pt) for r in raw_data if r.get(pt) is not None]
                    if freq_data:
                        features.append(f"team_{pt}")
                        self._update_profile_metric(entity_id, f"team_{pt}", statistics.mean(freq_data))
                        
                # Coordinator change detection: compare recent vs season average
                if len(raw_data) >= 4:
                    recent_games = raw_data[:3]
                    season_games = raw_data
                    
                    for pt in ["rpo_pct", "play_action_pct", "motion_pct", "pass_rate"]:
                        recent_vals = [r.get(pt) for r in recent_games if r.get(pt) is not None]
                        season_vals = [r.get(pt) for r in season_games if r.get(pt) is not None]
                        if recent_vals and season_vals:
                            recent_avg = statistics.mean(recent_vals)
                            season_avg = statistics.mean(season_vals)
                            delta = recent_avg - season_avg
                            features.append(f"team_{pt}_delta")
                            self._update_profile_metric(entity_id, f"team_{pt}_delta", delta)
                            
            return features, records
        
    # ============================================================
    # NBA Feature Computation
    # ============================================================
    
    async def _compute_nba_features(self, entity_id: str, entity_type: str, schedule: str) -> Tuple[List[str], int]:
        """Compute NBA features for a player or team."""
        features = []
        records = 0
        
        if entity_type == "player":
            raw_data = self._db.execute("""
                SELECT * FROM nba_player_game_logs
                WHERE player_id = ? AND season >= ?
                ORDER BY game_date DESC
            """, (entity_id, self._get_current_season() - 1)).fetchall()
            
            if not raw_data:
                return features, records
                
            records = len(raw_data)
            
            # Gravity score (defensive attention)
            gravity_data = [r["gravity_score"] for r in raw_data if r["gravity_score"] is not None]
            if gravity_data:
                features.append("gravity_score")
                self._update_profile_metric(entity_id, "gravity_score", statistics.mean(gravity_data))
                
            # Spacing score
            spacing_data = [r["spacing_score"] for r in raw_data if r["spacing_score"] is not None]
            if spacing_data:
                features.append("spacing_score")
                self._update_profile_metric(entity_id, "spacing_score", statistics.mean(spacing_data))
                
            # Shot contest rate
            contested = [r["contested_shots"] for r in raw_data if r["contested_shots"] is not None]
            total_shots = [r["total_shots"] for r in raw_data if r["total_shots"] is not None]
            if contested and total_shots:
                total_c = sum(contested)
                total_s = sum(total_shots)
                if total_s > 0:
                    features.append("shot_contest_rate")
                    self._update_profile_metric(entity_id, "shot_contest_rate", total_c / total_s)
                    
            # Play-type frequency (PnR, isolation, catch-and-shoot, etc.)
            play_types = ["pnr_ball_handler", "pnr_roll_man", "isolation", "catch_shoot", "handoff", "post_up", "off_screen"]
            for pt in play_types:
                freq_data = [r.get(f"{pt}_freq") for r in raw_data if r.get(f"{pt}_freq") is not None]
                if freq_data:
                    features.append(f"play_type_{pt}")
                    self._update_profile_metric(entity_id, f"play_type_{pt}", statistics.mean(freq_data))
                    
            # Rim protection (for bigs)
            rim_contests = [r["rim_contests"] for r in raw_data if r["rim_contests"] is not None]
            rim_attempts = [r["rim_attempts_against"] for r in raw_data if r["rim_attempts_against"] is not None]
            if rim_contests and rim_attempts:
                total_c = sum(rim_contests)
                total_a = sum(rim_attempts)
                if total_a > 0:
                    features.append("rim_protection")
                    self._update_profile_metric(entity_id, "rim_protection", total_c / total_a)
                    
            # PnR defense
            pnr_def = [r["pnr_defense_rating"] for r in raw_data if r["pnr_defense_rating"] is not None]
            if pnr_def:
                features.append("pnr_defense")
                self._update_profile_metric(entity_id, "pnr_defense", statistics.mean(pnr_def))
                
            # Distance covered, speed
            dist_data = [r["distance_covered"] for r in raw_data if r["distance_covered"] is not None]
            if dist_data:
                features.append("distance_covered")
                self._update_profile_metric(entity_id, "distance_covered", statistics.mean(dist_data))
                
            speed_data = [r["avg_speed"] for r in raw_data if r["avg_speed"] is not None]
            if speed_data:
                features.append("speed")
                self._update_profile_metric(entity_id, "speed", statistics.mean(speed_data))
                
        elif entity_type == "team":
            # Team defensive versatility, scheme metrics
            raw_data = self._db.execute("""
                SELECT * FROM nba_team_game_logs
                WHERE team_id = ? AND season >= ?
                ORDER BY game_date DESC
            """, (entity_id, self._get_current_season() - 1)).fetchall()
            
            if raw_data:
                records = len(raw_data)
                
                # Team play-type frequencies
                play_types = ["pnr_freq", "isolation_freq", "catch_shoot_freq", "handoff_freq", "post_up_freq", "off_screen_freq", "transition_freq"]
                for pt in play_types:
                    freq_data = [r.get(pt) for r in raw_data if r.get(pt) is not None]
                    if freq_data:
                        features.append(f"team_{pt}")
                        self._update_profile_metric(entity_id, f"team_{pt}", statistics.mean(freq_data))
                        
                # Defensive metrics
                def_metrics = ["defensive_versatility", "rim_protection_team", "perimeter_defense", "pnc_defense_team"]
                for metric in def_metrics:
                    data = [r.get(metric) for r in raw_data if r.get(metric) is not None]
                    if data:
                        features.append(f"team_{metric}")
                        self._update_profile_metric(entity_id, f"team_{metric}", statistics.mean(data))
                        
                # Pace and spacing
                pace_data = [r.get("pace") for r in raw_data if r.get("pace") is not None]
                if pace_data:
                    features.append("team_pace")
                    self._update_profile_metric(entity_id, "team_pace", statistics.mean(pace_data))
                    
                spacing_data = [r.get("spacing") for r in raw_data if r.get("spacing") is not None]
                if spacing_data:
                    features.append("team_spacing")
                    self._update_profile_metric(entity_id, "team_spacing", statistics.mean(spacing_data))
                    
                # Coordinator change detection: compare recent vs season average
                if len(raw_data) >= 4:
                    recent_games = raw_data[:3]
                    season_games = raw_data
                    
                    for pt in ["pnr_freq", "isolation_freq", "transition_freq", "pace"]:
                        recent_vals = [r.get(pt) for r in recent_games if r.get(pt) is not None]
                        season_vals = [r.get(pt) for r in season_games if r.get(pt) is not None]
                        if recent_vals and season_vals:
                            recent_avg = statistics.mean(recent_vals)
                            season_avg = statistics.mean(season_vals)
                            delta = recent_avg - season_avg
                            features.append(f"team_{pt}_delta")
                            self._update_profile_metric(entity_id, f"team_{pt}_delta", delta)
                            
            return features, records
        
    # ============================================================
    # MLB Feature Computation
    # ============================================================
    
    async def _compute_mlb_features(self, entity_id: str, entity_type: str, schedule: str) -> Tuple[List[str], int]:
        """Compute MLB features for a player or team."""
        features = []
        records = 0
        
        if entity_type == "player":
            # Statcast data
            raw_data = self._db.execute("""
                SELECT * FROM mlb_statcast
                WHERE batter_id = ? OR pitcher_id = ?
                AND game_date >= date('now', '-2 years')
                ORDER BY game_date DESC
            """, (entity_id, entity_id)).fetchall()
            
            if not raw_data:
                return features, records
                
            records = len(raw_data)
            
            # Separate batter vs pitcher data
            batter_data = [r for r in raw_data if r["batter_id"] == entity_id]
            pitcher_data = [r for r in raw_data if r["pitcher_id"] == entity_id]
            
            if batter_data:
                # xBA, xSLG, xwOBA
                xba_data = [r["est_ba"] for r in batter_data if r["est_ba"] is not None]
                if xba_data:
                    features.append("xba")
                    self._update_profile_metric(entity_id, "xba", statistics.mean(xba_data))
                    
                xslg_data = [r["est_slg"] for r in batter_data if r["est_slg"] is not None]
                if xslg_data:
                    features.append("xslg")
                    self._update_profile_metric(entity_id, "xslg", statistics.mean(xslg_data))
                    
                # Exit velocity, launch angle
                ev_data = [r["launch_speed"] for r in batter_data if r["launch_speed"] is not None]
                if ev_data:
                    features.append("exit_velo")
                    self._update_profile_metric(entity_id, "exit_velo", {
                        "mean": statistics.mean(ev_data),
                        "max": max(ev_data),
                        "hard_hit_pct": sum(1 for v in ev_data if v >= 95) / len(ev_data)
                    })
                    
                la_data = [r["launch_angle"] for r in batter_data if r["launch_angle"] is not None]
                if la_data:
                    features.append("launch_angle")
                    self._update_profile_metric(entity_id, "launch_angle", statistics.mean(la_data))
                    
                # Hard hit rate, barrel rate
                hard_hit = [r["is_hard_hit"] for r in batter_data if r["is_hard_hit"] is not None]
                if hard_hit:
                    features.append("hard_hit_rate")
                    self._update_profile_metric(entity_id, "hard_hit_rate", sum(hard_hit) / len(hard_hit))
                    
                barrels = [r["is_barrel"] for r in batter_data if r["is_barrel"] is not None]
                if barrels:
                    features.append("barrel_rate")
                    self._update_profile_metric(entity_id, "barrel_rate", sum(barrels) / len(barrels))
                    
                # Platoon splits (vs LHP vs RHP)
                vs_lhp = [r for r in batter_data if r["pitcher_hand"] == "L"]
                vs_rhp = [r for r in batter_data if r["pitcher_hand"] == "R"]
                
                if vs_lhp:
                    xba_l = [r["est_ba"] for r in vs_lhp if r["est_ba"] is not None]
                    if xba_l:
                        features.append("xba_vs_lhp")
                        self._update_profile_metric(entity_id, "xba_vs_lhp", statistics.mean(xba_l))
                        
                if vs_rhp:
                    xba_r = [r["est_ba"] for r in vs_rhp if r["est_ba"] is not None]
                    if xba_r:
                        features.append("xba_vs_rhp")
                        self._update_profile_metric(entity_id, "xba_vs_rhp", statistics.mean(xba_r))
                        
            if pitcher_data:
                # Spin rate, movement
                spin_data = [r["spin_rate"] for r in pitcher_data if r["spin_rate"] is not None]
                if spin_data:
                    features.append("spin_rate")
                    self._update_profile_metric(entity_id, "spin_rate", statistics.mean(spin_data))
                    
                h_break = [r["horizontal_break"] for r in pitcher_data if r["horizontal_break"] is not None]
                if h_break:
                    features.append("horizontal_break")
                    self._update_profile_metric(entity_id, "horizontal_break", statistics.mean(h_break))
                    
                v_break = [r["vertical_break"] for r in pitcher_data if r["vertical_break"] is not None]
                if v_break:
                    features.append("vertical_break")
                    self._update_profile_metric(entity_id, "vertical_break", statistics.mean(v_break))
                    
                # Platoon splits for pitcher
                vs_lhb = [r for r in pitcher_data if r["batter_hand"] == "L"]
                vs_rhb = [r for r in pitcher_data if r["batter_hand"] == "R"]
                
                # Park factors (team-level, but associate with player)
                team = batter_data[0]["batter_team"] if batter_data else (pitcher_data[0]["pitcher_team"] if pitcher_data else None)
                if team:
                    pf = self._db.execute(
                        "SELECT park_factor FROM mlb_park_factors WHERE team = ? ORDER BY season DESC LIMIT 1",
                        (team,)
                    ).fetchone()
                    if pf:
                        features.append("park_factor")
                        self._update_profile_metric(entity_id, "park_factor", pf["park_factor"])
                        
        elif entity_type == "team":
            # Team-level MLB features
            raw_data = self._db.execute("""
                SELECT * FROM mlb_team_game_logs
                WHERE team_id = ? AND season >= ?
                ORDER BY game_date DESC
            """, (entity_id, self._get_current_season() - 1)).fetchall()
            
            if raw_data:
                records = len(raw_data)
                
                # Team park factor (already in mlb_park_factors)
                pf = self._db.execute(
                    "SELECT park_factor FROM mlb_park_factors WHERE team = ? ORDER BY season DESC LIMIT 1",
                    (entity_id,)
                ).fetchone()
                if pf:
                    features.append("team_park_factor")
                    self._update_profile_metric(entity_id, "team_park_factor", pf["park_factor"])
                    
                # Team platoon splits
                vs_lhp_data = [r for r in raw_data if r.get("opponent_starter_hand") == "L"]
                vs_rhp_data = [r for r in raw_data if r.get("opponent_starter_hand") == "R"]
                
                if vs_lhp_data:
                    runs_l = [r.get("runs_scored", 0) for r in vs_lhp_data]
                    if runs_l:
                        features.append("team_runs_vs_lhp")
                        self._update_profile_metric(entity_id, "team_runs_vs_lhp", statistics.mean(runs_l))
                        
                if vs_rhp_data:
                    runs_r = [r.get("runs_scored", 0) for r in vs_rhp_data]
                    if runs_r:
                        features.append("team_runs_vs_rhp")
                        self._update_profile_metric(entity_id, "team_runs_vs_rhp", statistics.mean(runs_r))
                        
                # Team defensive efficiency
                runs_allowed = [r.get("runs_allowed", 0) for r in raw_data]
                if runs_allowed:
                    features.append("team_runs_allowed_per_game")
                    self._update_profile_metric(entity_id, "team_runs_allowed_per_game", statistics.mean(runs_allowed))
                    
            return features, records
        
    # ============================================================
    # Soccer Feature Computation
    # ============================================================
    
    async def _compute_soccer_features(self, entity_id: str, entity_type: str, schedule: str) -> Tuple[List[str], int]:
        """Compute Soccer features for a player or team."""
        features = []
        records = 0
        
        if entity_type == "player":
            raw_data = self._db.execute("""
                SELECT * FROM soccer_player_match_logs
                WHERE player_id = ? AND match_date >= date('now', '-1 year')
                ORDER BY match_date DESC
            """, (entity_id,)).fetchall()
            
            if not raw_data:
                return features, records
                
            records = len(raw_data)
            
            # xG per 90, xA per 90
            xg_data = [r["xg"] for r in raw_data if r["xg"] is not None]
            minutes = [r["minutes"] for r in raw_data if r["minutes"] > 0]
            
            if xg_data and minutes:
                total_xg = sum(xg_data)
                total_min = sum(minutes)
                if total_min > 0:
                    features.append("xg_per_90")
                    self._update_profile_metric(entity_id, "xg_per_90", total_xg * 90 / total_min)
                    
            xa_data = [r["xa"] for r in raw_data if r["xa"] is not None]
            if xa_data and minutes:
                total_xa = sum(xa_data)
                total_min = sum(minutes)
                if total_min > 0:
                    features.append("xa_per_90")
                    self._update_profile_metric(entity_id, "xa_per_90", total_xa * 90 / total_min)
                    
            # Progressive passes, carries
            prog_passes = [r["progressive_passes"] for r in raw_data if r["progressive_passes"] is not None]
            if prog_passes:
                features.append("progressive_passes_per_90")
                self._update_profile_metric(entity_id, "progressive_passes_per_90", 
                    sum(prog_passes) * 90 / sum(minutes) if minutes else 0)
                
            prog_carries = [r["progressive_carries"] for r in raw_data if r["progressive_carries"] is not None]
            if prog_carries:
                features.append("progressive_carries_per_90")
                self._update_profile_metric(entity_id, "progressive_carries_per_90",
                    sum(prog_carries) * 90 / sum(minutes) if minutes else 0)
                    
        elif entity_type == "team":
            raw_data = self._db.execute("""
                SELECT * FROM soccer_team_match_logs
                WHERE team_id = ? AND match_date >= date('now', '-1 year')
                ORDER BY match_date DESC
            """, (entity_id,)).fetchall()
            
            if not raw_data:
                return features, records
                
            records = len(raw_data)
            
            # PPDA (Passes Per Defensive Action)
            ppdas = []
            for r in raw_data:
                passes_allowed = r.get("passes_allowed", 0)
                defensive_actions = r.get("defensive_actions", 0)
                if defensive_actions > 0:
                    ppdas.append(passes_allowed / defensive_actions)
                    
            if ppdas:
                features.append("ppda")
                self._update_profile_metric(entity_id, "ppda", statistics.mean(ppdas))
                
            # High press success rate
            presses = [r["high_presses"] for r in raw_data if r["high_presses"] is not None]
            press_success = [r["high_press_success"] for r in raw_data if r["high_press_success"] is not None]
            if presses and press_success:
                total_p = sum(presses)
                total_s = sum(press_success)
                if total_p > 0:
                    features.append("high_press_success_rate")
                    self._update_profile_metric(entity_id, "high_press_success_rate", total_s / total_p)
                    
            # Set piece xG
            sp_xg = [r["set_piece_xg"] for r in raw_data if r["set_piece_xg"] is not None]
            if sp_xg:
                features.append("set_piece_xg")
                self._update_profile_metric(entity_id, "set_piece_xg", statistics.mean(sp_xg))
                
            # Build-up xG
            bu_xg = [r["buildup_xg"] for r in raw_data if r["buildup_xg"] is not None]
            if bu_xg:
                features.append("buildup_xg")
                self._update_profile_metric(entity_id, "buildup_xg", statistics.mean(bu_xg))
                
            # Team xG for/against per game
            xg_for = [r["xg_for"] for r in raw_data if r["xg_for"] is not None]
            xg_against = [r["xg_against"] for r in raw_data if r["xg_against"] is not None]
            if xg_for:
                features.append("team_xg_for_per_game")
                self._update_profile_metric(entity_id, "team_xg_for_per_game", statistics.mean(xg_for))
            if xg_against:
                features.append("team_xg_against_per_game")
                self._update_profile_metric(entity_id, "team_xg_against_per_game", statistics.mean(xg_against))
                
        return features, records
        
    # ============================================================
    # Helpers
    # ============================================================
    
    def _get_current_season(self) -> int:
        """Get current season year."""
        now = datetime.utcnow()
        # NFL season starts in September
        if now.month >= 9:
            return now.year
        return now.year - 1
        
    def _update_profile_metric(self, player_id: str, metric_name: str, value: Any) -> None:
        """Update a metric in player_tracking_profiles.metrics_json."""
        # Get current profile
        row = self._db.execute(
            "SELECT metrics_json FROM player_tracking_profiles WHERE player_id = ?",
            (player_id,)
        ).fetchone()
        
        if row and row["metrics_json"]:
            metrics = json.loads(row["metrics_json"])
        else:
            metrics = {}
            
        # Store with timestamp
        if isinstance(value, dict):
            metrics[metric_name] = {"value": value, "updated_at": datetime.utcnow().isoformat()}
        else:
            metrics[metric_name] = {"value": value, "updated_at": datetime.utcnow().isoformat()}
            
        self._db.execute(
            "UPDATE player_tracking_profiles SET metrics_json = ?, updated_at = ? WHERE player_id = ?",
            (json.dumps(metrics), datetime.utcnow().timestamp(), player_id)
        )
        self._db.commit()
        
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_game_final(self, event: Event) -> None:
        """Trigger post-game feature computation."""
        game = event.data
        entity_ids = game.get("entity_ids", [])  # player/team IDs involved
        
        for entity_id in entity_ids:
            entity_type = game.get("entity_type", "player")
            sport = game.get("sport", "")
            if sport:
                await self._queue_computation(entity_id, entity_type, sport, 
                                            ComputeSchedule.POST_GAME.value, "game_final")
                
    async def _on_weekly_refresh(self, event: Event) -> None:
        """Trigger weekly feature refresh for all active entities."""
        sport = event.data.get("sport", "")
        if not sport:
            return
            
        entities = self._db.execute(
            "SELECT entity_id, entity_type FROM player_tracking_profiles WHERE sport = ? AND updated_at > ?",
            (sport, datetime.utcnow().timestamp() - 86400 * 30)
        ).fetchall()
        
        for row in entities:
            await self._queue_computation(row["entity_id"], row["entity_type"], sport,
                                        ComputeSchedule.WEEKLY.value, "weekly_refresh")
            
    async def _on_seasonal_refresh(self, event: Event) -> None:
        """Trigger seasonal feature refresh."""
        sport = event.data.get("sport", "")
        if not sport:
            return
            
        entities = self._db.execute(
            "SELECT entity_id, entity_type FROM player_tracking_profiles WHERE sport = ?",
            (sport,)
        ).fetchall()
        
        for row in entities:
            await self._queue_computation(row["entity_id"], row["entity_type"], sport,
                                        ComputeSchedule.SEASONAL.value, "seasonal_refresh")
            
    async def _on_compute_request(self, event: Event) -> None:
        """Handle manual computation request."""
        data = event.data
        await self._queue_computation(
            data["entity_id"],
            data["entity_type"],
            data["sport"],
            data.get("schedule", ComputeSchedule.POST_GAME.value),
            data.get("reason", "manual")
        )
        
    async def _on_player_updated(self, event: Event) -> None:
        """Trigger computation when player data is updated."""
        data = event.data
        await self._queue_computation(
            data["entity_id"],
            data["entity_type"],
            data["sport"],
            ComputeSchedule.POST_GAME.value,
            "player_updated"
        )


async def create_feature_computation_agent(
    config: AgentConfig = None,
    event_bus: EventBus = None
) -> FeatureComputationAgent:
    """Create and start Feature Computation agent."""
    if config is None:
        config = AgentConfig(
            name="FeatureComputationAgent",
            interval_seconds=3600,  # Check for stale features hourly
            enabled=True,
            config={
                "max_concurrent_computations": 3,
                "stale_threshold_days": 7
            }
        )
    agent = FeatureComputationAgent(config, event_bus)
    await agent._on_start()
    return agent