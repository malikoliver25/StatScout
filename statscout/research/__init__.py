"""Research Agent Module - Deep research on games to find overlooked factors and iteratively adjust model parameters until markets win."""

from .agent import ResearchAgent
from .adjustments import AdjustmentEngine
from .detectors import QBChangeDetector, InjuryImpactDetector, WeatherImpactDetector

__all__ = [
    "ResearchAgent",
    "AdjustmentEngine",
    "QBChangeDetector",
    "InjuryImpactDetector",
    "WeatherImpactDetector",
]