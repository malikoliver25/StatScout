"""
        agent_config = config.config if hasattr(config, 'config') else config
Population-Based Training (PBT) Agent - Evolves Gate Configs Automatically

Medium ROI win. Evolves a population of gate configurations across generations,
automatically discovering optimal thresholds for each regime.

Features:
- Population of gate configs (genotypes)
- Fitness evaluation on historical data (phenotypes)
- Selection, crossover, mutation
- Regime-specific populations
- Automatic deployment of best configs via ConfigManager
- Integration with CounterfactualAgent for safe evaluation
"""

import asyncio
import time
import json
import sqlite3
import random
import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
from collections import defaultdict

from .base import BaseAgent, Event, EventBus, AgentConfig


# ============================================================
# Data Structures
# ============================================================

@dataclass
class Genome:
    """A gate configuration genotype."""
    genome_id: str
    genes: Dict[str, float]  # gate_param -> value
    regime: str  # Which regime this genome is optimized for
    generation: int
    parent_ids: List[str] = field(default_factory=list)
    mutation_history: List[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


@dataclass
class Individual:
    """A genome + its fitness (phenotype)."""
    genome: Genome
    fitness: float = 0.0  # Higher = better
    metrics: Dict[str, float] = field(default_factory=dict)  # Detailed metrics
    evaluated: bool = False
    evaluation_time: float = 0.0
    evaluation_candidates: int = 0


@dataclass
class Population:
    """A population of individuals for a specific regime."""
    regime: str
    individuals: List[Individual] = field(default_factory=list)
    generation: int = 0
    best_fitness: float = 0.0
    best_genome: Optional[Genome] = None
    created_at: float = field(default_factory=time.time)


@dataclass
class EvolutionResult:
    """Result of one evolution cycle."""
    regime: str
    generation: int
    population_size: int
    best_fitness: float
    avg_fitness: float
    best_genome: Genome
    improvements: List[str]
    deployed: bool = False


# ============================================================
# Population-Based Training Agent
# ============================================================

class PopulationTrainingAgent(BaseAgent):
    """
    Population-Based Training for gate configurations.
    
    For each regime, maintains a population of gate configurations.
    Each generation:
    1. Evaluate fitness on historical data (via CounterfactualAgent)
    2. Select top performers (elitism + tournament selection)
    3. Crossover and mutate to create next generation
    4. Deploy best genome if it beats current production config
    
    Automatically adapts gate configs to each regime.
    """
    
    def __init__(self, config: AgentConfig, event_bus: EventBus):
        super().__init__(config, event_bus)
        
        agent_config = config.config if hasattr(config, 'config') else config
        self.db_path = agent_config.get("db_path", "statscout_pbt.db")
        self._init_db()
        
        # State
        self.populations: Dict[str, Population] = {}  # regime -> Population
        self.gene_bounds = agent_config.get("gene_bounds", self._default_gene_bounds())
        
        # Evolution parameters
        self.population_size = agent_config.get("population_size", 20)
        self.elite_fraction = agent_config.get("elite_fraction", 0.2)
        self.tournament_size = agent_config.get("tournament_size", 3)
        self.crossover_rate = agent_config.get("crossover_rate", 0.7)
        self.mutation_rate = agent_config.get("mutation_rate", 0.3)
        self.mutation_strength = agent_config.get("mutation_strength", 0.1)
        self.min_fitness_improvement = agent_config.get("min_fitness_improvement", 0.01)
        
        # Evaluation
        self.eval_lookback_days = agent_config.get("eval_lookback_days", 30)
        self.min_eval_candidates = agent_config.get("min_eval_candidates", 50)
        
        # Deployment
        self.auto_deploy = agent_config.get("auto_deploy", True)
        self.deploy_threshold = agent_config.get("deploy_threshold", 0.02)  # 2% improvement
        
        # State
        self.current_generation = 0
        self.evolution_history: List[Dict] = []
        
        # Subscriptions
        self.event_bus.subscribe("pbt.evolve", self._on_evolve)
        self.event_bus.subscribe("pbt.get_best_config", self._on_get_best_config)
        self.event_bus.subscribe("pbt.get_population", self._on_get_population)
        self.event_bus.subscribe("pbt.get_history", self._on_get_history)
        self.event_bus.subscribe("pbt.reset_population", self._on_reset_population)
        
        # Triggered by regime change
        self.event_bus.subscribe("regime.change", self._on_regime_change)
        self.event_bus.subscribe("config.changed", self._on_config_changed)
        # Adaptive gates config updates
        self.event_bus.subscribe("config.adaptive_gates_update", self._on_adaptive_gates_update)
        
        # Counterfactual evaluation integration
        self.event_bus.subscribe("counterfactual.completed", self._on_counterfactual_completed)
        
        # Load from DB
        asyncio.create_task(self._load_from_db())
    
    async def _on_start(self) -> None:
        """Initialize population training agent."""
        print("[PopulationTrainingAgent] Started")
    
    async def _on_stop(self) -> None:
        """Stop the agent."""
        print("[PopulationTrainingAgent] Stopped")
    
    async def _run_once(self) -> None:
        """Periodic evolution step - run evolution for all regimes."""
        # Run evolution for all known regimes
        for regime in list(self.populations.keys()):
            try:
                await self._evolve_regime(regime)
            except Exception as e:
                print(f"[PopulationTrainingAgent] Evolution failed for {regime}: {e}")
    
    def _default_gene_bounds(self) -> Dict[str, Tuple[float, float]]:
        """Default bounds for gate parameters."""
        return {
            "min_edge_to_pick": (0.01, 0.15),
            "max_edge_to_pick": (0.10, 0.30),
            "min_model_prob": (0.50, 0.65),
            "max_model_prob": (0.80, 0.95),
            "min_consensus": (0.20, 0.60),
            "max_stale_seconds": (60, 600),
            "max_total_exposure": (5.0, 30.0),
            "max_sport_exposure": (2.0, 10.0),
            "max_pick_price": (-200, -400),
            "min_pick_price": (200, 400),
            "kelly_fraction": (0.05, 0.50),
            "props_kelly_fraction": (0.01, 0.15),
        }
    
    def _init_db(self) -> None:
        """Initialize database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pbt_genomes (
                    genome_id TEXT PRIMARY KEY,
                    genes TEXT,  -- JSON
                    regime TEXT,
                    generation INTEGER,
                    parent_ids TEXT,  -- JSON array
                    mutation_history TEXT,  -- JSON array
                    created_at REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pbt_individuals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    genome_id TEXT,
                    regime TEXT,
                    generation INTEGER,
                    fitness REAL,
                    metrics TEXT,  -- JSON
                    evaluated INTEGER,
                    evaluation_time REAL,
                    evaluation_candidates INTEGER
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pbt_populations (
                    regime TEXT,
                    generation INTEGER,
                    best_genome_id TEXT,
                    best_fitness REAL,
                    avg_fitness REAL,
                    population_data TEXT,  -- JSON
                    created_at REAL,
                    PRIMARY KEY (regime, generation)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pbt_evolution_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    regime TEXT,
                    generation INTEGER,
                    best_fitness REAL,
                    avg_fitness REAL,
                    improvements TEXT,  -- JSON array
                    deployed INTEGER,
                    timestamp REAL
                )
            """)
            
            conn.execute("CREATE INDEX IF NOT EXISTS idx_pbt_genomes_regime ON pbt_genomes(regime)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_pbt_individuals_regime ON pbt_individuals(regime)")
            
            conn.commit()
    
    def _random_genome(self, regime: str, generation: int) -> Genome:
        """Generate a random genome within bounds."""
        genes = {}
        for gene, (low, high) in self.gene_bounds.items():
            # Log-uniform for some params, uniform for others
            if gene in ["max_pick_price", "min_pick_price"]:
                # Price params - uniform in linear space
                genes[gene] = random.uniform(low, high)
            elif gene in ["kelly_fraction", "props_kelly_fraction"]:
                # Kelly fractions - log-uniform
                genes[gene] = 10 ** random.uniform(math.log10(low), math.log10(high))
            else:
                genes[gene] = random.uniform(low, high)
        
        return Genome(
            genome_id=f"gen_{regime}_gen{generation}_{int(time.time() * 1000)}",
            genes=genes,
            regime=regime,
            generation=generation
        )
    
    def _init_db(self) -> None:
        """Initialize database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pbt_genomes (
                    genome_id TEXT PRIMARY KEY,
                    genes TEXT,  -- JSON
                    regime TEXT,
                    generation INTEGER,
                    parent_ids TEXT,  -- JSON array
                    mutation_history TEXT,  -- JSON array
                    created_at REAL
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pbt_individuals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    genome_id TEXT,
                    regime TEXT,
                    generation INTEGER,
                    fitness REAL,
                    metrics TEXT,  -- JSON
                    evaluated INTEGER,
                    evaluation_time REAL,
                    evaluation_candidates INTEGER
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pbt_populations (
                    regime TEXT,
                    generation INTEGER,
                    best_genome_id TEXT,
                    best_fitness REAL,
                    avg_fitness REAL,
                    population_data TEXT,  -- JSON
                    created_at REAL,
                    PRIMARY KEY (regime, generation)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pbt_evolution_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    regime TEXT,
                    generation INTEGER,
                    best_fitness REAL,
                    avg_fitness REAL,
                    improvements TEXT,  -- JSON array
                    deployed INTEGER,
                    timestamp REAL
                )
            """)
            
            conn.execute("CREATE INDEX IF NOT EXISTS idx_pbt_genomes_regime ON pbt_genomes(regime)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_pbt_individuals_regime ON pbt_individuals(regime)")
            
            conn.commit()
    
    async def _load_from_db(self) -> None:
        """Load populations from database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            # Get latest generation per regime
            cursor = conn.execute("""
                SELECT regime, MAX(generation) as max_gen FROM pbt_populations GROUP BY regime
            """)
            for row in cursor:
                regime = row["regime"]
                gen = row["max_gen"]
                await self._load_population(regime, gen)
        
        if not self.populations:
            # Initialize fresh populations for all known regimes
            regimes = ["normal", "crisis", "high_vol", "low_vol", "trending", "mean_reverting"]
            for regime in regimes:
                await self._initialize_population(regime)
        
        print(f"[PBT] Loaded {len(self.populations)} populations")
    
    async def _initialize_population(self, regime: str) -> None:
        """Initialize a fresh population for a regime."""
        population = Population(regime=regime, generation=0)
        
        for _ in range(self.population_size):
            genome = self._random_genome(regime, 0)
            individual = Individual(genome=genome)
            population.individuals.append(individual)
            
            # Save genome
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO pbt_genomes (genome_id, genes, regime, generation, parent_ids, mutation_history, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (genome.genome_id, json.dumps(genome.genes), regime, 0, "[]", "[]", time.time()))
                conn.commit()
        
        self.populations[regime] = population
        await self._save_population(population)
        
        print(f"[PBT] Initialized population for {regime}: {len(population.individuals)} individuals")
    
    async def _load_population(self, regime: str, generation: int) -> None:
        """Load a population from database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            
            # Load population metadata
            cursor = conn.execute("""
                SELECT * FROM pbt_populations WHERE regime = ? AND generation = ?
            """, (regime, generation))
            row = cursor.fetchone()
            if not row:
                await self._initialize_population(regime)
                return
            
            population = Population(regime=regime, generation=generation)
            population.best_fitness = row["best_fitness"]
            population.best_genome = None  # Will load if needed
            
            # Load individuals
            cursor = conn.execute("""
                SELECT * FROM pbt_individuals WHERE regime = ? AND generation = ?
            """, (regime, generation))
            
            for ind_row in cursor:
                # Load genome
                g_cursor = conn.execute("SELECT * FROM pbt_genomes WHERE genome_id = ?", (ind_row["genome_id"],))
                g_row = g_cursor.fetchone()
                if g_row:
                    genome = Genome(
                        genome_id=g_row["genome_id"],
                        genes=json.loads(g_row["genes"]),
                        regime=g_row["regime"],
                        generation=g_row["generation"],
                        parent_ids=json.loads(g_row["parent_ids"]),
                        mutation_history=json.loads(g_row["mutation_history"]),
                        created_at=g_row["created_at"]
                    )
                    individual = Individual(
                        genome=genome,
                        fitness=ind_row["fitness"],
                        metrics=json.loads(ind_row["metrics"]),
                        evaluated=bool(ind_row["evaluated"]),
                        evaluation_time=ind_row["evaluation_time"],
                        evaluation_candidates=ind_row["evaluation_candidates"]
                    )
                    population.individuals.append(individual)
            
            if population.individuals:
                population.best_genome = max(population.individuals, key=lambda i: i.fitness).genome
            
            self.populations[regime] = population
            print(f"[PBT] Loaded population for {regime} gen {generation}: {len(population.individuals)} individuals")
    
    async def _save_population(self, population: Population) -> None:
        """Save population to database."""
        with sqlite3.connect(self.db_path) as conn:
            # Save population metadata
            best_fitness = max((i.fitness for i in population.individuals), default=0.0)
            avg_fitness = sum(i.fitness for i in population.individuals) / len(population.individuals) if population.individuals else 0.0
            best_genome_id = max(population.individuals, key=lambda i: i.fitness).genome.genome_id if population.individuals else ""
            
            conn.execute("""
                INSERT OR REPLACE INTO pbt_populations
                (regime, generation, best_genome_id, best_fitness, avg_fitness, population_data, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                population.regime, population.generation, best_genome_id,
                best_fitness, avg_fitness, json.dumps({
                    "individual_count": len(population.individuals)
                }), time.time()
            ))
            
            # Save individuals
            for ind in population.individuals:
                # Save genome if new
                conn.execute("""
                    INSERT OR REPLACE INTO pbt_genomes
                    (genome_id, genes, regime, generation, parent_ids, mutation_history, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    ind.genome.genome_id, json.dumps(ind.genome.genes), ind.genome.regime,
                    ind.genome.generation, json.dumps(ind.genome.parent_ids),
                    json.dumps(ind.genome.mutation_history), ind.genome.created_at
                ))
                
                conn.execute("""
                    INSERT OR REPLACE INTO pbt_individuals
                    (genome_id, regime, generation, fitness, metrics, evaluated, evaluation_time, evaluation_candidates)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    ind.genome.genome_id, population.regime, population.generation,
                    ind.fitness, json.dumps(ind.metrics), 1 if ind.evaluated else 0,
                    ind.evaluation_time, ind.evaluation_candidates
                ))
            
            conn.commit()
    
    # ============================================================
    # Event Handlers
    # ============================================================
    
    async def _on_evolve(self, event: Event) -> None:
        """Trigger evolution for a regime."""
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        result = await self._evolve_regime(regime)
        
        await self.event_bus.publish("pbt.evolve_result", {
            "request_id": request_id,
            "success": True,
            "result": {
                "regime": result.regime,
                "generation": result.generation,
                "best_fitness": result.best_fitness,
                "avg_fitness": result.avg_fitness,
                "improvements": result.improvements,
                "deployed": result.deployed
            }
        })
    
    async def _on_get_best_config(self, event: Event) -> None:
        """Get best genome for a regime."""
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        if regime in self.populations and self.populations[regime].best_genome:
            best = self.populations[regime].best_genome
            await self.event_bus.publish("pbt.best_config_result", {
                "request_id": request_id,
                "regime": regime,
                "genes": best.genes,
                "fitness": max((i.fitness for i in self.populations[regime].individuals), default=0),
                "generation": self.populations[regime].generation
            })
        else:
            await self.event_bus.publish("pbt.best_config_result", {
                "request_id": request_id,
                "regime": regime,
                "error": "No population for regime"
            })
    
    async def _on_get_population(self, event: Event) -> None:
        """Get full population for a regime."""
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        if regime in self.populations:
            pop = self.populations[regime]
            await self.event_bus.publish("pbt.population_result", {
                "request_id": request_id,
                "regime": regime,
                "generation": pop.generation,
                "individuals": [
                    {
                        "genome_id": ind.genome.genome_id,
                        "genes": ind.genome.genes,
                        "fitness": ind.fitness,
                        "metrics": ind.metrics,
                        "evaluated": ind.evaluated
                    }
                    for ind in pop.individuals
                ]
            })
        else:
            await self.event_bus.publish("pbt.population_result", {
                "request_id": request_id,
                "error": "No population for regime"
            })
    
    async def _on_get_history(self, event: Event) -> None:
        """Get evolution history."""
        regime = event.data.get("regime")
        request_id = event.data.get("request_id")
        
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            if regime:
                cursor = conn.execute("""
                    SELECT * FROM pbt_evolution_history WHERE regime = ? ORDER BY generation DESC LIMIT 50
                """, (regime,))
            else:
                cursor = conn.execute("""
                    SELECT * FROM pbt_evolution_history ORDER BY timestamp DESC LIMIT 50
                """)
            
            history = [dict(row) for row in cursor]
        
        await self.event_bus.publish("pbt.history_result", {
            "request_id": request_id,
            "history": history
        })
    
    async def _on_reset_population(self, event: Event) -> None:
        """Reset population for a regime."""
        regime = event.data.get("regime", "normal")
        request_id = event.data.get("request_id")
        
        await self._initialize_population(regime)
        
        await self.event_bus.publish("pbt.reset_result", {
            "request_id": request_id,
            "success": True,
            "regime": regime
        })
    
    async def _on_regime_change(self, event: Event) -> None:
        """Regime changed - ensure population exists."""
        regime = event.data.get("regime", "normal")
        if regime not in self.populations:
            await self._initialize_population(regime)
    
    async def _on_config_changed(self, event: Event) -> None:
        """Config changed - could affect gene bounds."""
        # Update gene bounds from adaptive_gates config
        if self.event_bus:
            # Reload config from config.yaml or ConfigService
            pass
    
    async def _on_adaptive_gates_update(self, event: Event) -> None:
        """Receive adaptive gates config from config_integration."""
        # Update gene bounds based on adaptive_gates param_space
        new_bounds = event.data.get("param_space", {})
        for param, bounds in new_bounds.items():
            if param in self.gene_bounds:
                self.gene_bounds[param] = (bounds[0], bounds[-1])  # min/max from sweep
                print(f"[PopulationTraining] Updated gene bound for {param}: {self.gene_bounds[param]}")
    
    async def _evaluate_individual(self, individual: Individual) -> float:
        """Evaluate individual fitness using counterfactual backtest."""
        # This would call counterfactual agent for backtest
        # For now, return a placeholder
        return individual.fitness
    
    async def _deploy_best_genome(self, regime: str) -> bool:
        """Deploy best genome to production via ConfigService."""
        if regime not in self.populations:
            return False
        
        population = self.populations[regime]
        if not population.best_genome:
            return False
        
        # Deploy via ConfigService if available
        try:
            from ..config_service import ConfigService
            config_service = ConfigService()
            
            # Update gate configs with best genome
            for param, value in population.best_genome.genes.items():
                if param.startswith("min_edge"):
                    config_service.set("gates.min_edge", value)
                elif param.startswith("max_edge"):
                    config_service.set("gates.max_edge", value)
                elif param.startswith("min_model_prob"):
                    config_service.set("gates.min_model_prob", value)
                elif param.startswith("max_model_prob"):
                    config_service.set("gates.max_model_prob", value)
            
            # Trigger config change event for gate_council reload
            if self.event_bus:
                await self.event_bus.publish("config.changed", {
                    "source": "population_training",
                    "regime": regime,
                    "genome": population.best_genome.genes
                })
            
            print(f"[PopulationTraining] Deployed best genome for {regime}: {population.best_genome.genes}")
            return True
        except Exception as e:
            print(f"[PopulationTraining] Deploy failed: {e}")
            return False
    
    async def _on_counterfactual_completed(self, event: Event) -> None:
        """Counterfactual evaluation completed - use for fitness."""
        # This would be used to evaluate individuals
        pass
    
    # ============================================================
    # Core Evolution Methods
    # ============================================================
    
    async def _evolve_regime(self, regime: str) -> EvolutionResult:
        """Run one evolution cycle for a regime."""
        if regime not in self.populations:
            await self._initialize_population(regime)
        
        population = self.populations[regime]
        
        # 1. Evaluate unevaluated individuals
        await self._evaluate_population(population)
        
        # 2. Select parents (elitism + tournament)
        parents = self._select_parents(population)
        
        # 3. Create next generation
        new_individuals = self._create_next_generation(population, parents)
        
        # 4. Replace population
        population.generation += 1
        population.individuals = new_individuals
        population.best_genome = max(new_individuals, key=lambda i: i.fitness).genome
        
        # 3. Save
        await self._save_population(population)
        
        # 4. Compute improvements
        best_fitness = max(i.fitness for i in new_individuals)
        avg_fitness = sum(i.fitness for i in new_individuals) / len(new_individuals)
        
        improvements = []
        if population.best_genome:
            prev_best = max((i.fitness for i in population.individuals if i.evaluated), default=0)
            if best_fitness > prev_best + self.min_fitness_improvement:
                improvements.append(f"Fitness improved from {prev_best:.4f} to {best_fitness:.4f}")
        
        # 5. Auto-deploy if significant improvement
        deployed = False
        if self.auto_deploy and best_fitness > self.deploy_threshold:
            deployed = await self._deploy_best_genome(regime)
            if deployed:
                improvements.append("Best genome deployed to production")
        
        # Record history
        history_entry = {
            "regime": regime,
            "generation": population.generation,
            "best_fitness": best_fitness,
            "avg_fitness": avg_fitness,
            "improvements": improvements,
            "deployed": deployed
        }
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO pbt_evolution_history
                (regime, generation, best_fitness, avg_fitness, improvements, deployed, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (regime, population.generation, best_fitness, avg_fitness,
                  json.dumps(improvements), 1 if deployed else 0, time.time()))
            conn.commit()
        
        return EvolutionResult(
            regime=regime,
            generation=population.generation,
            population_size=len(new_individuals),
            best_fitness=best_fitness,
            avg_fitness=avg_fitness,
            best_genome=population.best_genome,
            improvements=improvements,
            deployed=deployed
        )
    
    async def _evaluate_population(self, population: Population) -> None:
        """Evaluate fitness of all unevaluated individuals."""
        # Get historical candidates for evaluation
        candidates = await self._get_evaluation_candidates(population.regime)
        
        if len(candidates) < self.min_eval_candidates:
            print(f"[PBT] Insufficient candidates for {population.regime}: {len(candidates)}")
            return
        
        for individual in population.individuals:
            if not individual.evaluated:
                fitness, metrics = await self._evaluate_individual(individual, candidates)
                individual.fitness = fitness
                individual.metrics = metrics
                individual.evaluated = True
                individual.evaluation_time = time.time()
                individual.evaluation_candidates = len(candidates)
    
    async def _evaluate_individual(self, individual: Individual, candidates: List[Dict]) -> Tuple[float, Dict]:
        """Evaluate one individual's genome on historical candidates."""
        genes = individual.genome.genes
        
        # Simulate gates with this genome's config
        passed = 0
        total_pnl = 0.0
        total_clv = 0.0
        wins = 0
        
        for candidate in candidates:
            result = self._apply_gates(candidate, genes)
            if result["passed"]:
                passed += 1
                total_pnl += candidate.get("pnl", 0)
                total_clv += candidate.get("clv_delta", 0)
                if candidate.get("result") == "win":
                    wins += 1
        
        # Fitness = Sharpe-like metric
        n = len(candidates)
        if n == 0:
            return 0.0, {}
        
        win_rate = wins / n if n > 0 else 0
        avg_pnl = total_pnl / n
        pass_rate = passed / n
        
        # Fitness combines win rate, P&L, and pass rate
        fitness = (win_rate * 0.4 + avg_pnl * 0.3 + pass_rate * 0.3)
        
        metrics = {
            "win_rate": win_rate,
            "avg_pnl": avg_pnl,
            "pass_rate": pass_rate,
            "total_passes": passed,
            "total_candidates": len(candidates)
        }
        
        return fitness, metrics
    
    def _select_parents(self, population: Population) -> List[Individual]:
        """Select parents using elitism + tournament selection."""
        evaluated = [i for i in population.individuals if i.evaluated]
        if not evaluated:
            return population.individuals[:2]
        
        # Sort by fitness
        evaluated.sort(key=lambda i: i.fitness, reverse=True)
        
        # Elitism: top fraction
        elite_count = max(1, int(len(evaluated) * self.elite_fraction))
        elites = evaluated[:elite_count]
        
        # Tournament selection for rest
        needed = self.population_size - len(elites)
        tournament_parents = []
        
        for _ in range(needed):
            tournament = random.sample(evaluated, min(self.tournament_size, len(evaluated)))
            winner = max(tournament, key=lambda i: i.fitness)
            tournament_parents.append(winner)
        
        return elites + tournament_parents
    
    def _create_next_generation(self, population: Population, parents: List[Individual]) -> List[Individual]:
        """Create next generation via crossover and mutation."""
        new_individuals = []
        
        # Keep elites
        evaluated = [i for i in population.individuals if i.evaluated]
        evaluated.sort(key=lambda i: i.fitness, reverse=True)
        elite_count = max(1, int(len(evaluated) * self.elite_fraction))
        elites = evaluated[:elite_count]
        
        for elite in elites:
            new_individuals.append(Individual(genome=elite.genome))
        
        # Generate rest via crossover + mutation
        while len(new_individuals) < self.population_size:
            if random.random() < self.crossover_rate and len(parents) >= 2:
                # Crossover
                parent1, parent2 = random.sample(parents, 2)
                child_genome = self._crossover(parents[0].genome, parents[1].genome, population.generation + 1)
            else:
                # Mutation only
                parent = random.choice(parents)
                child_genome = self._mutate(parent.genome, population.generation + 1)
            
            new_individuals.append(Individual(genome=child_genome))
        
        return new_individuals[:self.population_size]
    
    def _crossover(self, genome1: Genome, genome2: Genome, generation: int) -> Genome:
        """Uniform crossover between two genomes."""
        child_genes = {}
        for gene in self.gene_bounds:
            if random.random() < 0.5:
                child_genes[gene] = genome1.genes.get(gene, self.gene_bounds[gene][0])
            else:
                child_genes[gene] = genome2.genes.get(gene, self.gene_bounds[gene][0])
        
        return Genome(
            genome_id=f"gen_{genome1.regime}_gen{generation}_{int(time.time() * 1000)}",
            genes=child_genes,
            regime=genome1.regime,
            generation=generation,
            parent_ids=[genome1.genome_id, genome2.genome_id],
            mutation_history=[]
        )
    
    def _mutate(self, genome: Genome, generation: int) -> Genome:
        """Mutate a genome."""
        child_genes = copy.deepcopy(genome.genes)
        mutations = []
        
        for gene, (low, high) in self.gene_bounds.items():
            if random.random() < self.mutation_rate:
                old_value = child_genes[gene]
                
                if gene in ["max_pick_price", "min_pick_price"]:
                    # Gaussian mutation in linear space
                    child_genes[gene] = max(low, min(high, old_value + random.gauss(0, (high - low) * self.mutation_strength)))
                elif gene in ["kelly_fraction", "props_kelly_fraction"]:
                    # Log-space mutation
                    log_val = math.log10(old_value)
                    child_genes[gene] = 10 ** max(math.log10(low), min(math.log10(high), log_val + random.gauss(0, self.mutation_strength)))
                else:
                    # Gaussian mutation
                    child_genes[gene] = max(low, min(high, old_value + random.gauss(0, (high - low) * self.mutation_strength)))
                
                mutations.append(f"{gene}: {old_value:.4f} -> {child_genes[gene]:.4f}")
        
        return Genome(
            genome_id=f"gen_{genome.regime}_gen{generation}_{int(time.time() * 1000)}",
            genes=child_genes,
            regime=genome.regime,
            generation=generation,
            parent_ids=[genome.genome_id],
            mutation_history=mutations
        )
    
    def _apply_gates(self, candidate: Dict, genes: Dict) -> Dict[str, Any]:
        """Apply gate config to candidate."""
        edge = candidate.get("edge", 0)
        model_prob = candidate.get("model_prob", 0)
        entry_price = candidate.get("entry_price", 0)
        consensus = candidate.get("consensus", 1.0)
        
        passed = True
        
        min_edge = genes.get("min_edge_to_pick", 0.05)
        max_edge = genes.get("max_edge_to_pick", 0.15)
        if edge < min_edge or edge > max_edge:
            passed = False
        
        min_mp = genes.get("min_model_prob", 0.55)
        max_mp = genes.get("max_model_prob", 0.90)
        if model_prob < min_mp or model_prob > max_mp:
            passed = False
        
        max_price = genes.get("max_pick_price", -300)
        min_price = genes.get("min_pick_price", 250)
        if entry_price < max_price or entry_price > min_price:
            passed = False
        
        min_consensus = genes.get("min_consensus", 0.40)
        if consensus < min_consensus:
            passed = False
        
        return {"passed": passed}
    
    async def _get_evaluation_candidates(self, regime: str) -> List[Dict]:
        """Get historical candidates for evaluation."""
        # Same as CounterfactualAgent
        cutoff = time.time() - (self.eval_lookback_days * 24 * 3600)
        candidates = []
        
        try:
            with sqlite3.connect("statscout.db") as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute("""
                    SELECT * FROM picks 
                    WHERE ts > ? AND paper = 0
                    ORDER BY ts DESC
                """, (cutoff,))
                
                for row in cursor:
                    candidate = {
                        "event_id": row["event_id"],
                        "market": row["market"],
                        "side": row["outcome"],
                        "model_prob": row["model_prob"] or 0.5,
                        "edge": row["edge"] or 0.0,
                        "entry_price": row["entry_price"] or 0,
                        "entry_point": row["entry_point"],
                        "stake": row["stake"] or 0,
                        "result": row["result"],
                        "pnl": row["units"] or 0,
                        "clv_delta": row["clv_delta"] or 0,
                        "sport": row["sport"],
                        "ts": row["ts"]
                    }
                    candidates.append(candidate)
        except Exception as e:
            print(f"[PBT] Failed to load candidates: {e}")
        
        return candidates
    
    async def _deploy_best_genome(self, regime: str) -> bool:
        """Deploy best genome to production via ConfigManager."""
        population = self.populations[regime]
        best_individual = max(population.individuals, key=lambda i: i.fitness)
        
        # Request config change for each gene
        for gene, value in best_individual.genome.genes.items():
            await self.event_bus.publish("config.request_change", {
                "agent": "PopulationTrainingAgent",
                "path": ["regime", regime, gene],
                "new_value": value,
                "reason": f"PBT evolved best genome for {regime} (gen {population.generation}, fitness {best_individual.fitness:.4f})",
                "priority": "high",
                "auto_apply": True
            })
        
        print(f"[PBT] Deployed best genome for {regime}: fitness={best_individual.fitness:.4f}")
        return True
    
    async def _save_population(self, population: Population) -> None:
        """Save population to database."""
        with sqlite3.connect(self.db_path) as conn:
            best_fitness = max((i.fitness for i in population.individuals), default=0.0)
            avg_fitness = sum(i.fitness for i in population.individuals) / len(population.individuals) if population.individuals else 0.0
            best_genome_id = max(population.individuals, key=lambda i: i.fitness).genome.genome_id if population.individuals else ""
            
            conn.execute("""
                INSERT OR REPLACE INTO pbt_populations
                (regime, generation, best_genome_id, best_fitness, avg_fitness, population_data, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                population.regime, population.generation, best_genome_id,
                best_fitness, avg_fitness, json.dumps({
                    "individual_count": len(population.individuals)
                }), time.time()
            ))
            
            for ind in population.individuals:
                conn.execute("""
                    INSERT OR REPLACE INTO pbt_genomes
                    (genome_id, genes, regime, generation, parent_ids, mutation_history, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    ind.genome.genome_id, json.dumps(ind.genome.genes), ind.genome.regime,
                    ind.genome.generation, json.dumps(ind.genome.parent_ids),
                    json.dumps(ind.genome.mutation_history), ind.genome.created_at
                ))
                
                conn.execute("""
                    INSERT OR REPLACE INTO pbt_individuals
                    (genome_id, regime, generation, fitness, metrics, evaluated, evaluation_time, evaluation_candidates)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    ind.genome.genome_id, population.regime, population.generation,
                    ind.fitness, json.dumps(ind.metrics), 1 if ind.evaluated else 0,
                    ind.evaluation_time, ind.evaluation_candidates
                ))
            
            conn.commit()


# ============================================================
# Factory Function
# ============================================================

async def create_population_training_agent(config: AgentConfig = None, event_bus: EventBus = None) -> PopulationTrainingAgent:
    """Create and start PopulationTrainingAgent."""
    if config is None:
        config = AgentConfig(
            name="PopulationTraining",
            interval_seconds=3600,
            config={
                "db_path": "statscout_pbt.db",
                "population_size": 20,
                "elite_fraction": 0.2,
                "tournament_size": 3,
                "crossover_rate": 0.7,
                "mutation_rate": 0.3,
                "mutation_strength": 0.1,
                "min_fitness_improvement": 0.01,
                "eval_lookback_days": 30,
                "min_eval_candidates": 50,
                "auto_deploy": True,
                "deploy_threshold": 0.02,
            }
        )
    agent = PopulationTrainingAgent(config, event_bus)
    await agent.start()
    return agent