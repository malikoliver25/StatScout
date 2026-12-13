"""
Metrics Collection - Prometheus-compatible metrics with custom collectors.
"""
import asyncio
import time
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Callable, Union
from enum import Enum
from collections import defaultdict
from abc import ABC, abstractmethod
import asyncio


class MetricType(str, Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


class MetricLabel(str, Enum):
    """Standard label names."""
    SERVICE = "service"
    INSTANCE = "instance"
    JOB = "job"
    LE = "le"  # for histogram buckets


@dataclass
class MetricLabel:
    """Metric label."""
    name: str
    value: str


@dataclass
class MetricSample:
    """A single metric sample."""
    name: str
    value: float
    labels: Dict[str, str] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)


class Metric(ABC):
    """Base metric class."""
    
    def __init__(self, name: str, description: str = "", labels: Dict[str, str] = None):
        self.name = name
        self.description = description
        self.labels = labels or {}
        self._lock = threading.Lock()
    
    @abstractmethod
    def collect(self) -> List[Dict]:
        """Collect metric samples."""
        pass
    
    def _add_labels(self, labels: Dict[str, str]) -> Dict[str, str]:
        """Merge default labels with provided labels."""
        result = self.labels.copy()
        result.update(labels or {})
        return labels


class Counter(Metric):
    """Monotonically increasing counter."""
    
    def __init__(self, name: str, description: str = "", labels: Dict[str, str] = None):
        super().__init__(name, description, labels)
        self._value = 0.0
        self._lock = threading.Lock()
    
    def inc(self, value: float = 1.0, labels: Dict[str, str] = None) -> None:
        """Increment counter."""
        with self._lock:
            self._value += value
    
    def dec(self, value: float = 1.0, labels: Dict[str, str] = None) -> None:
        """Decrement counter (if allowed)."""
        with self._lock:
            self._value -= value
    
    def get(self, labels: Dict[str, str] = None) -> float:
        """Get current value."""
        with self._lock:
            return self._value
    
    def reset(self) -> None:
        """Reset counter to zero."""
        with self._lock:
            self._value = 0.0
    
    def collect(self) -> List[Dict]:
        with self._lock:
            return [{
                "name": self.name,
                "type": "counter",
                "value": self._value,
                "labels": self.labels,
                "description": self.description,
            }]


class Gauge(Metric):
    """Gauge - value that can go up and down."""
    
    def __init__(self, name: str, description: str = "", labels: Dict[str, str] = None):
        super().__init__(name, description, labels)
        self._value = 0.0
        self._lock = threading.Lock()
    
    def set(self, value: float, labels: Dict[str, str] = None) -> None:
        """Set gauge value."""
        with self._lock:
            self._value = value
    
    def inc(self, value: float = 1.0, labels: Dict[str, str] = None) -> None:
        """Increment gauge."""
        with self._lock:
            self._value += value
    
    def dec(self, value: float = 1.0, labels: Dict[str, str] = None) -> None:
        """Decrement gauge."""
        with self._lock:
            self._value -= value
    
    def set_to_current_time(self, labels: Dict[str, str] = None) -> None:
        """Set gauge to current Unix timestamp."""
        self.set(time.time())
    
    def get(self, labels: Dict[str, str] = None) -> float:
        """Get current value."""
        with self._lock:
            return self._value
    
    def collect(self) -> List[Dict]:
        with self._lock:
            return [{
                "name": self.name,
                "type": "gauge",
                "value": self._value,
                "labels": self.labels,
                "description": self.description,
            }]


class Histogram(Metric):
    """Histogram - samples observations and counts them in buckets."""
    
    def __init__(self, name: str, description: str = "", 
                 buckets: List[float] = None, labels: Dict[str, str] = None):
        super().__init__(name, description, labels)
        self.buckets = buckets or [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, float('inf')]
        self._counts = [0] * len(self.buckets)
        self._sum = 0.0
        self._count = 0
        self._lock = threading.Lock()
    
    def observe(self, value: float, labels: Dict[str, str] = None) -> None:
        """Record an observation."""
        with self._lock:
            self._sum += value
            self._count += 1
            for i, bucket in enumerate(self.buckets):
                if value <= bucket:
                    self._counts[i] += 1
    
    def collect(self) -> List[Dict]:
        with self._lock:
            result = []
            # Bucket counts
            for i, (bucket, count) in enumerate(zip(self.buckets, self._counts)):
                result.append({
                    "name": f"{self.name}_bucket",
                    "type": "histogram_bucket",
                    "value": count,
                    "labels": {**self.labels, "le": str(self.buckets[i])},
                })
            
            # Sum and count
            result.append({
                "name": f"{self.name}_sum",
                "type": "counter",
                "value": self._sum,
                "labels": self.labels,
            })
            result.append({
                "name": f"{self.name}_count",
                "type": "counter",
                "value": self._count,
                "labels": self.labels,
            })
            return result
    
    def quantile(self, q: float) -> float:
        """Estimate quantile from histogram."""
        # Simplified quantile estimation
        if self._count == 0:
            return 0.0
        target = q * self._count
        cumulative = 0
        for i, count in enumerate(self._counts):
            cumulative += count
            if cumulative >= q * self._count:
                if self.buckets[i] == float('inf'):
                    return self.buckets[i-1] * 2 if i > 0 else 0
                return self.buckets[i]
        return self.buckets[-1] if self.buckets[-1] != float('inf') else 0


class Summary(Metric):
    """Summary - similar to histogram but calculates quantiles on the client side."""
    
    def __init__(self, name: str, description: str = "", 
                 quantiles: List[float] = None, labels: Dict[str, str] = None,
                 max_age_seconds: int = 600, max_size: int = 500):
        super().__init__(name, description, labels)
        self.quantiles = quantiles or [0.5, 0.9, 0.95, 0.99]
        self.max_age_seconds = max_age_seconds
        self.max_size = max_size
        self._observations = []
        self._lock = threading.Lock()
    
    def observe(self, value: float, labels: Dict[str, str] = None) -> None:
        """Observe a value."""
        with self._lock:
            now = time.time()
            self._observations.append((time.time(), value))
            # Clean old observations
            cutoff = time.time() - self.max_age_seconds
            self._observations = [(t, v) for t, v in self._observations if t > cutoff]
            # Limit size
            if len(self._observations) > self.max_size:
                self._observations = self._observations[-self.max_size:]
    
    def collect(self) -> List[Dict]:
        with self._lock:
            result = []
            if not self._observations:
                return result
            
            values = [v for _, v in self._observations]
            sorted_values = sorted([v for _, v in self._observations])
            
            # Sum and count
            result.append({
                "name": f"{self.name}_sum",
                "type": "counter",
                "value": sum(v for _, v in self._observations),
                "labels": self.labels,
            })
            result.append({
                "name": f"{self.name}_count",
                "type": "counter",
                "value": len(self._observations),
                "labels": self.labels,
            })
            
            # Quantiles
            for q in self.quantiles:
                idx = int(q * (len(self._observations) - 1))
                idx = min(idx, len(self._observations) - 1)
                sorted_vals = sorted([v for _, v in self._observations])
                value = sorted_vals[int(q * (len(sorted_values) - 1))]
                result.append({
                    "name": self.name,
                    "type": "summary",
                    "value": value,
                    "labels": {**self.labels, "quantile": str(q)},
                })
            return result


class MetricCollector:
    """Central metric registry and collection."""
    
    def __init__(self):
        self._metrics: Dict[str, Metric] = {}
        self._lock = threading.Lock()
    
    def register(self, metric: Metric) -> Metric:
        """Register a metric."""
        with self._lock:
            if metric.name in self._metrics:
                raise ValueError(f"Metric {metric.name} already registered")
            self._metrics[metric.name] = metric
            return metric
    
    def get(self, name: str) -> Optional[Metric]:
        """Get metric by name."""
        return self._metrics.get(name)
    
    def unregister(self, name: str) -> bool:
        """Unregister a metric."""
        with self._lock:
            if name in self._metrics:
                del self._metrics[name]
                return True
            return False
    
    def counter(self, name: str, description: str = "", labels: Dict = None) -> Counter:
        """Create and register a counter."""
        counter = Counter(name, description, labels)
        return self.register(counter)
    
    def gauge(self, name: str, description: str = "", labels: Dict = None) -> Gauge:
        """Create and register a gauge."""
        gauge = Gauge(name, description, labels)
        return self.register(gauge)
    
    def histogram(self, name: str, description: str = "", 
                 buckets: List[float] = None, labels: Dict = None) -> Histogram:
        """Create and register a histogram."""
        hist = Histogram(name, description, buckets, labels)
        return self.register(hist)
    
    def summary(self, name: str, description: str = "",
               quantiles: List[float] = None, labels: Dict = None) -> Summary:
        """Create and register a summary."""
        summary = Summary(name, description, labels)
        return self.register(summary)
    
    def collect_all(self) -> List[Dict]:
        """Collect all metrics."""
        with self._lock:
            result = []
            for metric in self._metrics.values():
                result.extend(metric.collect())
            return result
    
    def get_metric(self, name: str) -> Optional[Metric]:
        """Get metric by name."""
        return self._metrics.get(name)
    
    def export_prometheus(self) -> str:
        """Export metrics in Prometheus text format."""
        lines = []
        for metric in self._metrics.values():
            samples = metric.collect()
            for sample in samples:
                name = sample["name"]
                value = sample["value"]
                labels = sample.get("labels", {})
                label_str = ""
                if sample.get("labels"):
                    label_parts = [f'{k}="{v}"' for k, v in sample["labels"].items()]
                    label_str = "{" + ",".join(label_parts) + "}"
                lines.append(f"{name}{label_str} {value}")
        return "\n".join(lines)


class MetricExporter(ABC):
    """Abstract metric exporter."""
    
    @abstractmethod
    async def export(self, metrics: List[Dict]) -> None:
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        pass


class PrometheusExporter(MetricExporter):
    """Prometheus pushgateway exporter."""
    
    def __init__(self, pushgateway_url: str, job: str = "statscout"):
        self.pushgateway_url = pushgateway_url
        self.job = job
    
    async def export(self, metrics: List[Dict]) -> None:
        # Would push to Prometheus pushgateway
        pass
    
    async def shutdown(self) -> None:
        pass


class PrometheusPullExporter(MetricExporter):
    """Prometheus pull exporter - exposes /metrics endpoint."""
    
    def __init__(self, port: int = 9090, path: str = "/metrics"):
        self.port = port
        self.path = path
        self._server = None
    
    async def start(self, collector: MetricCollector):
        """Start HTTP server for metrics."""
        from aiohttp import web
        
        async def metrics_handler(request):
            metrics_text = self._format_metrics(collector.collect_all())
            return web.Response(text=metrics_text, content_type="text/plain")
        
        app = web.Application()
        app.router.add_get("/metrics", metrics_handler)
        
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, '0.0.0.0', self.port)
        await site.start()
        self._runner = runner
    
    def _format_metrics(self, metrics: List[Dict]) -> str:
        lines = []
        for sample in metrics:
            name = sample["name"]
            value = sample["value"]
            labels = sample.get("labels", {})
            label_str = ""
            if labels:
                label_parts = [f'{k}="{v}"' for k, v in labels.items()]
                label_str = "{" + ",".join(label_parts) + "}"
            lines.append(f"{name}{{{label_str}}} {value}")
        return "\n".join(lines)
    
    async def export(self, metrics: List[Dict]) -> None:
        pass  # Pull model
    
    async def shutdown(self) -> None:
        if self._server:
            await self._server.close()


# Global metric collector
_global_collector: Optional[MetricCollector] = None


def get_metric_collector() -> MetricCollector:
    """Get or create global metric collector."""
    global _global_collector
    if _global_collector is None:
        _global_collector = MetricCollector()
    return _global_collector


def create_counter(name: str, description: str = "", labels: Dict = None) -> Counter:
    """Create and register a counter."""
    collector = get_metric_collector()
    return collector.counter(name, description, labels)


def create_gauge(name: str, description: str = "", labels: Dict = None) -> Gauge:
    """Create and register a gauge."""
    collector = get_metric_collector()
    return collector.gauge(name, description, labels)


def create_histogram(name: str, description: str = "", 
                    buckets: List[float] = None, labels: Dict = None) -> Histogram:
    """Create and register a histogram."""
    collector = get_metric_collector()
    return collector.histogram(name, description, labels)


def create_summary(name: str, description: str = "",
                  quantiles: List[float] = None, labels: Dict = None) -> Summary:
    """Create and register a summary."""
    collector = get_metric_collector()
    return collector.summary(name, description, labels)


# Convenience functions
def increment_counter(name: str, value: float = 1.0, labels: Dict = None):
    """Increment a counter."""
    counter = get_metric_collector().get(name)
    if counter and isinstance(counter, Counter):
        counter.inc(value)


def set_gauge(name: str, value: float, labels: Dict = None):
    """Set gauge value."""
    gauge = get_metric_collector().get(name)
    if gauge and isinstance(gauge, Gauge):
        gauge.set(value)


def observe_histogram(name: str, value: float, labels: Dict = None):
    """Observe a histogram value."""
    hist = get_metric_collector().get(name)
    if hist and isinstance(hist, Histogram):
        hist.observe(value)


def observe_summary(name: str, value: float, labels: Dict = None):
    """Observe a summary value."""
    summary = get_metric_collector().get(name)
    if summary and isinstance(summary, Summary):
        summary.observe(value)


# Default metrics for StatScout
def setup_default_metrics():
    """Set up default StatScout metrics."""
    collector = get_metric_collector()
    
    # HTTP metrics
    collector.counter("http_requests_total", "Total HTTP requests", 
                     {"service": "statscout"})
    collector.histogram("http_request_duration_seconds", 
                       "HTTP request latency in seconds",
                       buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0])
    
    # Database metrics
    collector.histogram("db_query_duration_seconds",
                       "Database query latency",
                       buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0])
    collector.counter("db_queries_total", "Total database queries")
    collector.counter("db_errors_total", "Total database errors")
    
    # Cache metrics
    collector.counter("cache_hits_total", "Cache hits")
    collector.counter("cache_misses_total", "Cache misses")
    collector.gauge("cache_size_bytes", "Cache size in bytes")
    
    # Business metrics
    collector.counter("bets_placed_total", "Total bets placed")
    collector.counter("bets_won_total", "Total bets won")
    collector.counter("bets_lost_total", "Total bets lost")
    collector.gauge("active_bets", "Currently active bets")
    collector.histogram("bet_edge", "Bet edge percentage")
    collector.histogram("kelly_fraction", "Kelly fraction used")
    
    # Model metrics
    collector.counter("model_predictions_total", "Total model predictions")
    collector.histogram("model_inference_duration_seconds",
                       "Model inference latency",
                       buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0])
    collector.gauge("model_accuracy", "Model accuracy")
    collector.gauge("model_drift_score", "Model drift score")
    
    # Streaming metrics
    collector.counter("stream_messages_received_total", "Stream messages received")
    collector.counter("stream_messages_processed_total", "Stream messages processed")
    collector.counter("stream_errors_total", "Stream processing errors")
    collector.histogram("stream_processing_latency_seconds",
                       "Stream processing latency",
                       buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0])
    
    # Feature store metrics
    collector.counter("feature_store_reads_total", "Feature store reads")
    collector.counter("feature_store_writes_total", "Feature store writes")
    collector.histogram("feature_store_latency_seconds", "Feature store latency")
    collector.gauge("feature_store_online_features", "Online feature count")
    collector.gauge("feature_store_offline_features", "Offline feature count")


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import threading