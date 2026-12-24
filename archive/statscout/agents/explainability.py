"""
Explainability Dashboard Agent - "Why this pick?" for trust/debugging.
"""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
from enum import Enum
import asyncio
import json

from .base import BaseAgent, AgentConfig
from .event_bus import EventBus, Event, get_event_bus
from ..domain.models import Pick, Market, MarketType, BetType
from ..notify import send_agent_alert
from .. import db as dbmod


class ExplanationFormat(str, Enum):
    """Format for explanations."""
    TEXT = "text"
    HTML = "html"
    JSON = "json"
    MARKDOWN = "markdown"


@dataclass
class ExplanationComponent:
    """A single component of an explanation."""
    factor: str
    value: Any
    contribution: float  # -1 to 1, how much this contributed to decision
    description: str
    confidence: float = 1.0
    category: str = "general"  # matchup, context, roster, market, trend


@dataclass
class PickExplanation:
    """Complete explanation for a pick."""
    pick_id: str
    event_id: str
    sport: str
    market: str
    side: str
    line: float
    price: int
    
    # Decision
    decision: str  # "bet", "pass", "reduce"
    confidence: float
    
    # Components
    positive_factors: List[ExplanationComponent] = field(default_factory=list)
    negative_factors: List[ExplanationComponent] = field(default_factory=list)
    neutral_factors: List[ExplanationComponent] = field(default_factory=list)
    
    # Summary
    summary: str = ""
    key_reason: str = ""
    
    # Risk
    risk_level: str = "medium"  # low, medium, high
    risk_factors: List[str] = field(default_factory=list)
    
    # Metadata
    generated_at: datetime = field(default_factory=datetime.utcnow)
    format: ExplanationFormat = ExplanationFormat.TEXT


@dataclass
class ExplainabilityConfig:
    """Configuration for Explainability Dashboard."""
    # Output formats
    default_format: str = "text"
    supported_formats: List[str] = field(default_factory=lambda: ["text", "html", "json", "markdown"])
    
    # Detail level
    max_factors: int = 10
    min_contribution_threshold: float = 0.02
    include_neutral: bool = True
    
    # Templates
    templates: Dict[str, str] = field(default_factory=lambda: {
        "text": """
{bold}PICK EXPLANATION{/bold}
{sport} | {market} | {side} {line} @ {price}
Decision: {decision} ({confidence:.0%} confidence)

{green}POSITIVE FACTORS:{/green}
{positive_factors}

{red}NEGATIVE FACTORS:{/red}
{negative_factors}

{yellow}NEUTRAL FACTORS:{/yellow}
{neutral_factors}

SUMMARY: {summary}
KEY REASON: {key_reason}
RISK: {risk_level} - {risk_factors}
""",
        "html": """
<div class="pick-explanation">
  <h3>{sport} | {market} | {side} {line} @ {price}</h3>
  <div class="decision">Decision: <strong>{decision}</strong> ({confidence:.0%} confidence)</div>
  
  <div class="factors">
    <h4 class="positive">✓ Positive Factors</h4>
    <ul>{positive_factors_html}</ul>
    
    <h4 class="negative">✗ Negative Factors</h4>
    <ul>{negative_factors_html}</ul>
    
    <h4 class="neutral">◐ Neutral Factors</h4>
    <ul>{neutral_factors_html}</ul>
  </div>
  
  <div class="summary">
    <p><strong>Summary:</strong> {summary}</p>
    <p><strong>Key Reason:</strong> {key_reason}</p>
    <p><strong>Risk:</strong> <span class="risk-{risk_level}">{risk_level.upper()}</span> - {risk_factors}</p>
  </div>
</div>
""",
    })
    
    # Alerting
    alert_on_high_risk: bool = True
    alert_on_low_confidence: float = 0.5


class ExplainabilityAgent(BaseAgent):
    """
    Explainability Dashboard Agent - "Why this pick?" for trust/debugging.
    
    Provides:
    - Human-readable explanations for every pick
    - Factor attribution (matchup, context, roster, market, trend)
    - Risk assessment
    - Multiple output formats (text, HTML, JSON, Markdown)
    - Template-based formatting
    """
    
    def __init__(self, config: AgentConfig, event_bus=None):
        super().__init__(config, event_bus)
        self.ex_config = ExplainabilityConfig(**config.config.get("explainability", {}))
        self._db = None
        self._templates = self.ex_config.templates
    
    async def _on_start(self) -> None:
        """Initialize explainability agent."""
        self._db = dbmod.connect()
        dbmod.migrate(self._db)
        
        if self.event_bus:
            self.event_bus.subscribe("explain.pick", self._on_explain_pick)
            self.event_bus.subscribe("explain.batch", self._on_explain_batch)
            self.event_bus.subscribe("explain.template", self._on_template_request)
        
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "started",
        #     "Explainability Dashboard started",
        #     priority=2
        # )
    
    async def _on_stop(self) -> None:
        # Disabled: agent start/stop notifications burned GitHub Actions quota
        # send_agent_alert(
        #     self.config.name, "stopped",
        #     "Explainability Dashboard stopped",
        #     priority=2
        # )
        pass
    
    async def _run_once(self) -> None:
        """Periodic explanation generation for recent picks."""
        pass
    
    async def _on_explain_pick(self, event: Event) -> None:
        """Handle single pick explanation request."""
        pick_data = event.data
        pick = self._dict_to_pick(pick_data)
        
        explanation = await self.explain_pick(pick)
        
        await self.event_bus.publish("explain.pick_response", {
            "request_id": event.correlation_id,
            "explanation": self._explanation_to_dict(explanation),
        })
    
    async def _on_explain_batch(self, event: Event) -> None:
        """Handle batch explanation request."""
        picks_data = event.data.get("picks", [])
        format_type = event.data.get("format", "text")
        
        explanations = []
        for pick_data in picks_data:
            pick = self._dict_to_pick(pick_data)
            exp = await self.explain_pick(pick, format_type=format_type)
            explanations.append(self._explanation_to_dict(exp))
        
        await self.event_bus.publish("explain.batch_response", {
            "request_id": event.correlation_id,
            "explanations": explanations,
        })
    
    async def _on_template_request(self, event: Event) -> None:
        """Handle template request."""
        format_type = event.data.get("format", "text")
        template = self._templates.get(format_type, self._templates["text"])
        
        await self.event_bus.publish("explain.template_response", {
            "request_id": event.correlation_id,
            "format": format_type,
            "template": template,
        })
    
    # ============================================================
    # Core Explanation Logic
    # ============================================================
    
    async def explain_pick(
        self,
        pick: 'Pick',
        format_type: str = "text"
    ) -> PickExplanation:
        """Generate explanation for a pick."""
        # Analyze all factors
        positive = []
        negative = []
        neutral = []
        
        # 1. Matchup factors
        matchup_factors = await self._analyze_matchup(pick)
        positive.extend([f for f in matchup_factors if f.contribution > 0])
        negative.extend([f for f in matchup_factors if f.contribution < 0])
        neutral.extend([f for f in matchup_factors if f.contribution == 0])
        
        # 2. Context factors
        context_factors = await self._analyze_context(pick)
        positive.extend([f for f in context_factors if f.contribution > 0])
        negative.extend([f for f in context_factors if f.contribution < 0])
        neutral.extend([f for f in context_factors if f.contribution == 0])
        
        # 3. Roster/News factors
        roster_factors = await self._analyze_roster(pick)
        positive.extend([f for f in roster_factors if f.contribution > 0])
        negative.extend([f for f in roster_factors if f.contribution < 0])
        neutral.extend([f for f in roster_factors if f.contribution == 0])
        
        # 4. Market factors
        market_factors = await self._analyze_market(pick)
        positive.extend([f for f in market_factors if f.contribution > 0])
        negative.extend([f for f in market_factors if f.contribution < 0])
        neutral.extend([f for f in market_factors if f.contribution == 0])
        
        # 5. Trend factors
        trend_factors = await self._analyze_trends(pick)
        positive.extend([f for f in trend_factors if f.contribution > 0])
        negative.extend([f for f in trend_factors if f.contribution < 0])
        neutral.extend([f for f in trend_factors if f.contribution == 0])
        
        # Filter by threshold
        threshold = self.ex_config.min_contribution_threshold
        positive = [f for f in positive if abs(f.contribution) >= threshold]
        negative = [f for f in negative if abs(f.contribution) >= threshold]
        neutral = [f for f in neutral if abs(f.contribution) >= threshold]
        
        # Limit factors
        max_factors = self.ex_config.max_factors
        positive = sorted(positive, key=lambda f: -f.contribution)[:max_factors]
        negative = sorted(negative, key=lambda f: f.contribution)[:max_factors]
        neutral = neutral[:max_factors] if self.ex_config.include_neutral else []
        
        # Generate summary
        summary = self._generate_summary(pick, positive, negative, neutral)
        key_reason = self._get_key_reason(positive, negative)
        risk_level, risk_factors = self._assess_risk(pick, positive, negative)
        
        # Decision
        decision = "bet" if pick.edge > 0 and len(positive) > len(negative) else "pass"
        confidence = pick.confidence
        
        explanation = PickExplanation(
            pick_id=pick.metadata.get("pick_id", ""),
            event_id=pick.event_id,
            sport=pick.sport,
            market=pick.market.key,
            side=pick.side,
            line=pick.line,
            price=pick.price,
            decision=decision,
            confidence=confidence,
            positive_factors=positive,
            negative_factors=negative,
            neutral_factors=neutral,
            summary=summary,
            key_reason=key_reason,
            risk_level=risk_level,
            risk_factors=risk_factors,
            format=ExplanationFormat(format_type),
        )
        
        # Alert on high risk/low confidence
        if self.ex_config.alert_on_high_risk and risk_level == "high":
            from ..notify import send_agent_alert
            send_agent_alert(
                self.config.name, "alert",
                f"HIGH RISK PICK: {pick.sport} {pick.market.key} - {risk_factors[0] if risk_factors else 'Multiple factors'}",
                priority=3,
            )
        
        if self.ex_config.alert_on_low_confidence and confidence < self.ex_config.alert_on_low_confidence:
            from ..notify import send_agent_alert
            send_agent_alert(
                self.config.name, "warning",
                f"LOW CONFIDENCE PICK: {pick.sport} {pick.market.key} - {confidence:.0%}",
                priority=2,
            )
        
        return explanation
    
    # ============================================================
    # Factor Analysis Methods
    # ============================================================
    
    async def _analyze_matchup(self, pick: 'Pick') -> List[ExplanationComponent]:
        """Analyze matchup factors."""
        factors = []
        
        # Home/away advantage
        if pick.side == "home":
            factors.append(ExplanationComponent(
                factor="home_field_advantage",
                value="Home team",
                contribution=0.08,
                description="Home teams win ~57% in NFL, ~60% in NBA",
                confidence=0.9,
                category="matchup",
            ))
        else:
            factors.append(ExplanationComponent(
                factor="road_underdog",
                value="Away team",
                contribution=-0.05,
                description="Road teams face travel and crowd disadvantages",
                confidence=0.8,
                category="matchup",
            ))
        
        # Divisional matchup
        if pick.metadata.get("is_divisional", False):
            factors.append(ExplanationComponent(
                factor="divisional_game",
                value="Divisional matchup",
                contribution=0.03,
                description="Divisional dogs cover 52%+ historically",
                confidence=0.75,
                category="matchup",
            ))
        
        # Head-to-head
        h2h_record = pick.metadata.get("h2h_record", "")
        if h2h_record:
            factors.append(ExplanationComponent(
                factor="head_to_head",
                value=h2h_record,
                contribution=0.04 if "winning" in h2h_record.lower() else -0.04,
                description=f"Historical H2H: {h2h_record}",
                confidence=0.7,
                category="matchup",
            ))
        
        return factors
    
    async def _analyze_context(self, pick: 'Pick') -> List[ExplanationComponent]:
        """Analyze situational context factors."""
        factors = []
        
        # Rest
        rest_days = pick.metadata.get("rest_days", 0)
        if rest_days >= 7:
            factors.append(ExplanationComponent(
                factor="extended_rest",
                value=f"{rest_days} days rest",
                contribution=0.05,
                description="Extended rest (>7 days) correlates with better performance",
                confidence=0.8,
                category="context",
            ))
        elif rest_days == 0:
            factors.append(ExplanationComponent(
                factor="back_to_back",
                value="Back-to-back",
                contribution=-0.08,
                description="Teams on B2B underperform by ~3 pts",
                confidence=0.85,
                category="context",
            ))
        elif rest_days == 1:
            factors.append(ExplanationComponent(
                factor="short_rest",
                value="1 day rest",
                contribution=-0.04,
                description="Short rest correlates with fatigue",
                confidence=0.75,
                category="context",
            ))
        
        # Travel
        travel_miles = pick.metadata.get("travel_miles", 0)
        if travel_miles > 2000:
            factors.append(ExplanationComponent(
                factor="long_travel",
                value=f"{travel_miles} miles travel",
                contribution=-0.04,
                description="Cross-country travel reduces performance",
                confidence=0.7,
                category="context",
            ))
        elif travel_miles == 0:
            factors.append(ExplanationComponent(
                factor="no_travel",
                value="Home game",
                contribution=0.02,
                description="No travel fatigue",
                confidence=0.8,
                category="context",
            ))
        
        # Situational flags
        if pick.metadata.get("revenge_game", False):
            factors.append(ExplanationComponent(
                factor="revenge_game",
                value="Revenge game",
                contribution=0.03,
                description="Teams motivated after previous loss to same opponent",
                confidence=0.65,
                category="context",
            ))
        
        if pick.metadata.get("lookahead_game", False):
            factors.append(ExplanationComponent(
                factor="lookahead_game",
                value="Lookahead game",
                contribution=-0.03,
                description="Teams may overlook current opponent looking ahead to bigger game",
                confidence=0.6,
                category="context",
            ))
        
        if pick.metadata.get("trap_game", False):
            factors.append(ExplanationComponent(
                factor="trap_game",
                value="Trap game",
                contribution=-0.04,
                description="Heavy favorite vs weak opponent before big game",
                confidence=0.6,
                category="context",
            ))
        
        return factors
    
    async def _analyze_roster(self, pick: 'Pick') -> List[ExplanationComponent]:
        """Analyze roster/news factors."""
        factors = []
        
        # Key injuries
        injuries = pick.metadata.get("key_injuries", [])
        for inj in injuries:
            player = inj.get("player", "")
            position = inj.get("position", "")
            status = inj.get("status", "")
            impact = inj.get("impact", 0)
            
            factors.append(ExplanationComponent(
                factor=f"injury_{player.replace(' ', '_')}",
                value=f"{player} ({position}) - {status}",
                contribution=-abs(impact) * 0.1,
                description=f"Key {position} {player} is {status}",
                confidence=0.8,
                category="roster",
            ))
        
        # Suspensions
        suspensions = pick.metadata.get("suspensions", [])
        for susp in suspensions:
            factors.append(ExplanationComponent(
                factor=f"suspension_{susp.get('player', '')}",
                value=f"{susp.get('player', '')} suspended",
                contribution=-0.05,
                description="Suspension removes key contributor",
                confidence=0.9,
                category="roster",
            ))
        
        # QB change
        qb_change = pick.metadata.get("qb_change")
        if qb_change:
            factors.append(ExplanationComponent(
                factor="qb_change",
                value=f"QB change: {qb_change.get('old_qb', '')} → {qb_change.get('new_qb', '')}",
                contribution=-0.08 if qb_change.get("downgrade", True) else 0.05,
                description="Starting QB change significantly impacts offense",
                confidence=0.85,
                category="roster",
            ))
        
        return factors
    
    async def _analyze_market(self, pick: 'Pick') -> List[ExplanationComponent]:
        """Analyze market factors."""
        factors = []
        
        # Edge
        if pick.edge > 0.10:
            factors.append(ExplanationComponent(
                factor="large_edge",
                value=f"{pick.edge:.1%} edge",
                contribution=0.15,
                description="Significant model edge over market",
                confidence=0.9,
                category="market",
            ))
        elif pick.edge > 0.05:
            factors.append(ExplanationComponent(
                factor="moderate_edge",
                value=f"{pick.edge:.1%} edge",
                contribution=0.08,
                description="Moderate model edge",
                confidence=0.8,
                category="market",
            ))
        elif pick.edge > 0:
            factors.append(ExplanationComponent(
                factor="small_edge",
                value=f"{pick.edge:.1%} edge",
                contribution=0.03,
                description="Small but positive edge",
                confidence=0.7,
                category="market",
            ))
        else:
            factors.append(ExplanationComponent(
                factor="negative_edge",
                value=f"{pick.edge:.1%} edge",
                contribution=-0.2,
                description="Model disagrees with market - negative edge",
                confidence=0.9,
                category="market",
            ))
        
        # CLV
        clv = pick.metadata.get("clv", 0)
        if clv > 0.02:
            factors.append(ExplanationComponent(
                factor="positive_clv",
                value=f"+{clv:.1%} CLV",
                contribution=0.05,
                description="Beating closing line consistently",
                confidence=0.8,
                category="market",
            ))
        elif clv < -0.02:
            factors.append(ExplanationComponent(
                factor="negative_clv",
                value=f"{clv:.1%} CLV",
                contribution=-0.05,
                description="Losing to closing line",
                confidence=0.8,
                category="market",
            ))
        
        # Line movement
        line_move = pick.metadata.get("line_move", 0)
        if abs(line_move) > 1:
            direction = "toward us" if (line_move > 0 and pick.side == "home") or (line_move < 0 and pick.side == "away") else "against us"
            contrib = 0.05 if direction == "toward us" else -0.05
            factors.append(ExplanationComponent(
                factor="line_movement",
                value=f"Line moved {line_move:+.1f} pts ({direction})",
                contribution=contrib,
                description=f"Sharp money moved line {direction}",
                confidence=0.75,
                category="market",
            ))
        
        # Steam/RLM
        if pick.metadata.get("steam_detected", False):
            factors.append(ExplanationComponent(
                factor="steam_move",
                value="Steam detected",
                contribution=0.06,
                description="Sharp money moved line significantly",
                confidence=0.8,
                category="market",
            ))
        
        if pick.metadata.get("rlm_detected", False):
            factors.append(ExplanationComponent(
                factor="rlm_detected",
                value="Reverse line movement",
                contribution=0.08,
                description="Line moved against public betting %",
                confidence=0.85,
                category="market",
            ))
        
        return factors
    
    async def _analyze_trends(self, pick: 'Pick') -> List[ExplanationComponent]:
        """Analyze trend factors."""
        factors = []
        
        # Team trends
        ats_trend = pick.metadata.get("ats_trend", "")
        if ats_trend:
            factors.append(ExplanationComponent(
                factor="ats_trend",
                value=f"ATS trend: {ats_trend}",
                contribution=0.04 if "winning" in ats_trend.lower() else -0.04,
                description=f"Against the spread trend: {ats_trend}",
                confidence=0.7,
                category="trend",
            ))
        
        # Over/under trends
        ou_trend = pick.metadata.get("ou_trend", "")
        if ou_trend and "total" in pick.market.key.lower():
            factors.append(ExplanationComponent(
                factor="ou_trend",
                value=f"O/U trend: {ou_trend}",
                contribution=0.04 if "over" in ou_trend.lower() and pick.side == "over" else -0.04,
                description=f"Over/Under trend: {ou_trend}",
                confidence=0.7,
                category="trend",
            ))
        
        # Recent form
        recent_form = pick.metadata.get("recent_form", "")
        if recent_form:
            factors.append(ExplanationComponent(
                factor="recent_form",
                value=f"Recent form: {recent_form}",
                contribution=0.03 if "winning" in recent_form.lower() else -0.03,
                description=f"Last 5 games: {recent_form}",
                confidence=0.65,
                category="trend",
            ))
        
        return factors
    
    # ============================================================
    # Summary & Risk Assessment
    # ============================================================
    
    def _generate_summary(
        self,
        pick: 'Pick',
        positive: List[ExplanationComponent],
        negative: List[ExplanationComponent],
        neutral: List[ExplanationComponent]
    ) -> str:
        """Generate human-readable summary."""
        parts = []
        
        if positive:
            top_pos = positive[0]
            parts.append(f"Primary driver: {top_pos.description}")
        
        if negative:
            top_neg = negative[0]
            parts.append(f"Main concern: {top_neg.description}")
        
        if not parts:
            parts.append("No strong factors either way")
        
        # Add edge context
        if pick.edge > 0:
            parts.append(f"Model shows {pick.edge:.1%} edge at {pick.price:+d}")
        else:
            parts.append(f"Negative edge ({pick.edge:.1%}) - model prefers other side")
        
        return ". ".join(parts) + "."
    
    def _get_key_reason(
        self,
        positive: List[ExplanationComponent],
        negative: List[ExplanationComponent]
    ) -> str:
        """Get the single most important reason."""
        if positive and positive[0].contribution > abs(negative[0].contribution if negative else 0):
            return positive[0].description
        elif negative:
            return f"Concern: {negative[0].description}"
        return "No clear edge"
    
    def _assess_risk(
        self,
        pick: 'Pick',
        positive: List[ExplanationComponent],
        negative: List[ExplanationComponent]
    ) -> Tuple[str, List[str]]:
        """Assess risk level and factors."""
        risk_factors = []
        
        # Negative factors
        for neg in negative:
            if neg.contribution < -0.05:
                risk_factors.append(neg.description)
        
        # Low edge
        if pick.edge < 0.03:
            risk_factors.append(f"Small edge ({pick.edge:.1%})")
        
        # Low confidence
        if pick.confidence < 0.55:
            risk_factors.append(f"Low model confidence ({pick.confidence:.0%})")
        
        # Negative edge
        if pick.edge < 0:
            risk_factors.append("Negative model edge")
        
        # Injury risk
        injuries = pick.metadata.get("key_injuries", [])
        if injuries:
            risk_factors.append(f"{len(injuries)} key injury(s)")
        
        # Weather
        if pick.metadata.get("bad_weather", False):
            risk_factors.append("Adverse weather conditions")
        
        # Determine level
        if len(risk_factors) >= 3 or pick.edge < 0:
            return "high", risk_factors
        elif len(risk_factors) >= 1 or pick.edge < 0.03:
            return "medium", risk_factors
        else:
            return "low", risk_factors
    
    # ============================================================
    # Formatting
    # ============================================================
    
    def format_explanation(
        self,
        explanation: PickExplanation,
        format_type: str = None
    ) -> str:
        """Format explanation in specified format."""
        fmt = format_type or explanation.format.value
        
        if fmt == "json":
            return self._format_json(explanation)
        elif fmt == "html":
            return self._format_html(explanation)
        elif fmt == "markdown":
            return self._format_markdown(explanation)
        else:
            return self._format_text(explanation)
    
    def _format_text(self, exp: PickExplanation) -> str:
        """Format as plain text."""
        template = self._templates.get("text", "")
        
        pos_text = "\n".join(f"  • {f.description} ({f.contribution:+.1%})" for f in exp.positive_factors)
        neg_text = "\n".join(f"  • {f.description} ({f.contribution:+.1%})" for f in exp.negative_factors)
        neu_text = "\n".join(f"  • {f.description} ({f.contribution:+.1%})" for f in exp.neutral_factors)
        
        return template.format(
            bold="",
            green="",
            red="",
            yellow="",
            sport=exp.sport,
            market=exp.market,
            side=exp.side,
            line=f"{exp.line:+.1f}" if exp.line else "N/A",
            price=f"{exp.price:+d}",
            decision=exp.decision.upper(),
            confidence=exp.confidence,
            positive_factors=pos_text or "  (none)",
            negative_factors=neg_text or "  (none)",
            neutral_factors=neu_text or "  (none)",
            summary=exp.summary,
            key_reason=exp.key_reason,
            risk_level=exp.risk_level.upper(),
            risk_factors=", ".join(exp.risk_factors) if exp.risk_factors else "None",
        )
    
    def _format_html(self, exp: PickExplanation) -> str:
        """Format as HTML."""
        template = self._templates.get("html", "")
        
        pos_html = "".join(f"<li>{f.description} <span class='contrib'>({f.contribution:+.1%})</span></li>" for f in exp.positive_factors)
        neg_html = "".join(f"<li>{f.description} <span class='contrib'>({f.contribution:+.1%})</span></li>" for f in exp.negative_factors)
        neu_html = "".join(f"<li>{f.description} <span class='contrib'>({f.contribution:+.1%})</span></li>" for f in exp.neutral_factors)
        
        return template.format(
            sport=exp.sport,
            market=exp.market,
            side=exp.side,
            line=f"{exp.line:+.1f}" if exp.line else "N/A",
            price=f"{exp.price:+d}",
            decision=exp.decision.upper(),
            confidence=exp.confidence,
            positive_factors_html=pos_html or "<li>None</li>",
            negative_factors_html=neg_html or "<li>None</li>",
            neutral_factors_html=neu_html or "<li>None</li>",
            summary=exp.summary,
            key_reason=exp.key_reason,
            risk_level=exp.risk_level,
            risk_factors=", ".join(exp.risk_factors) if exp.risk_factors else "None",
        )
    
    def _format_markdown(self, exp: PickExplanation) -> str:
        """Format as Markdown."""
        lines = [
            f"# {exp.sport} | {exp.market} | {exp.side} {exp.line:+.1f} @ {exp.price:+d}",
            f"**Decision:** {exp.decision.upper()} ({exp.confidence:.0%} confidence)",
            "",
            "## ✓ Positive Factors",
        ]
        lines.extend(f"- {f.description} (`{f.contribution:+.1%}`)" for f in exp.positive_factors)
        
        lines.extend([
            "",
            "## ✗ Negative Factors",
        ])
        lines.extend(f"- {f.description} (`{f.contribution:+.1%}`)" for f in exp.negative_factors)
        
        if exp.neutral_factors:
            lines.extend([
                "",
                "## ◐ Neutral Factors",
            ])
            lines.extend(f"- {f.description} (`{f.contribution:+.1%}`)" for f in exp.neutral_factors)
        
        lines.extend([
            "",
            f"**Summary:** {exp.summary}",
            f"**Key Reason:** {exp.key_reason}",
            f"**Risk:** {exp.risk_level.upper()} - {', '.join(exp.risk_factors) if exp.risk_factors else 'None'}",
        ])
        
        return "\n".join(lines)
    
    def _format_json(self, exp: PickExplanation) -> str:
        """Format as JSON."""
        return json.dumps(self._explanation_to_dict(exp), indent=2)
    
    def _explanation_to_dict(self, exp: PickExplanation) -> Dict:
        return {
            "pick_id": exp.pick_id,
            "event_id": exp.event_id,
            "sport": exp.sport,
            "market": exp.market,
            "side": exp.side,
            "line": exp.line,
            "price": exp.price,
            "decision": exp.decision,
            "confidence": exp.confidence,
            "positive_factors": [
                {
                    "factor": f.factor,
                    "value": f.value,
                    "contribution": f.contribution,
                    "description": f.description,
                    "confidence": f.confidence,
                    "category": f.category,
                }
                for f in exp.positive_factors
            ],
            "negative_factors": [
                {
                    "factor": f.factor,
                    "value": f.value,
                    "contribution": f.contribution,
                    "description": f.description,
                    "confidence": f.confidence,
                    "category": f.category,
                }
                for f in exp.negative_factors
            ],
            "neutral_factors": [
                {
                    "factor": f.factor,
                    "value": f.value,
                    "contribution": f.contribution,
                    "description": f.description,
                    "confidence": f.confidence,
                    "category": f.category,
                }
                for f in exp.neutral_factors
            ],
            "summary": exp.summary,
            "key_reason": exp.key_reason,
            "risk_level": exp.risk_level,
            "risk_factors": exp.risk_factors,
            "format": exp.format.value,
            "generated_at": exp.generated_at.isoformat(),
        }
    
    def _dict_to_pick(self, data: Dict) -> 'Pick':
        from ..domain.models import Pick, Market, MarketType, BetType
        
        market_data = data.get("market", {})
        market = Market(
            key=market_data.get("key", ""),
            type=MarketType(market_data.get("type", "spreads")),
            sport=market_data.get("sport", ""),
            line=market_data.get("line"),
        )
        
        return Pick(
            event_id=data.get("event_id", ""),
            sport=data.get("sport", ""),
            market=market,
            side=data.get("side", ""),
            line=data.get("line", 0),
            price=data.get("price", -110),
            book=data.get("book", ""),
            edge=data.get("edge", 0),
            confidence=data.get("confidence", 0.55),
            kelly_units=data.get("kelly_units", 1.0),
            bet_type=BetType(data.get("bet_type", "spread")),
            metadata=data.get("metadata", {}),
        )


async def create_explainability_dashboard(
    config: AgentConfig = None,
    event_bus: EventBus = None,
    ex_config: Dict = None
) -> 'ExplainabilityAgent':
    """Create and start Explainability Dashboard agent."""
    if config is None:
        config = AgentConfig(
            name="ExplainabilityDashboard",
            interval_seconds=300,
            config={"explainability": ex_config or {}}
        )
    
    agent = ExplainabilityAgent(config, event_bus)
    await agent.start()
    return agent