"""
监控模块 - Prometheus集成
监控模型预测延迟、请求指标、系统健康状态
"""

import os
import time
import threading
from typing import Dict, Any, Optional, Callable, List
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from contextlib import contextmanager
import functools

from src.core.settings import get_settings, MonitoringSettings
from src.core.logging import get_logger


try:
    from prometheus_client import (
        Counter,
        Gauge,
        Histogram,
        Summary,
        generate_latest,
        CONTENT_TYPE_LATEST,
        start_http_server,
    )
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False


class MetricType(Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


@dataclass
class MetricDefinition:
    name: str
    description: str
    type: MetricType
    labels: List[str] = field(default_factory=list)
    buckets: Optional[List[float]] = None


class MetricsRegistry:
    def __init__(self):
        self._metrics: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self.logger = get_logger("metrics_registry")
    
    def register(self, definition: MetricDefinition) -> Any:
        with self._lock:
            if definition.name in self._metrics:
                return self._metrics[definition.name]
            
            if not PROMETHEUS_AVAILABLE:
                self.logger.warning(
                    f"Prometheus not installed. Creating mock metric: {definition.name}"
                )
                metric = MockMetric(definition)
                self._metrics[definition.name] = metric
                return metric
            
            if definition.type == MetricType.COUNTER:
                metric = Counter(
                    definition.name,
                    definition.description,
                    definition.labels,
                )
            elif definition.type == MetricType.GAUGE:
                metric = Gauge(
                    definition.name,
                    definition.description,
                    definition.labels,
                )
            elif definition.type == MetricType.HISTOGRAM:
                kwargs = {}
                if definition.buckets:
                    kwargs["buckets"] = definition.buckets
                metric = Histogram(
                    definition.name,
                    definition.description,
                    definition.labels,
                    **kwargs,
                )
            elif definition.type == MetricType.SUMMARY:
                metric = Summary(
                    definition.name,
                    definition.description,
                    definition.labels,
                )
            else:
                raise ValueError(f"Unknown metric type: {definition.type}")
            
            self._metrics[definition.name] = metric
            self.logger.info(f"Registered metric: {definition.name}")
            
            return metric
    
    def get(self, name: str) -> Optional[Any]:
        return self._metrics.get(name)


class MockMetric:
    def __init__(self, definition: MetricDefinition):
        self.name = definition.name
        self.type = definition.type
        self.labels = definition.labels
        self._values: Dict[tuple, float] = {}
        self._lock = threading.Lock()
    
    def labels(self, *label_values, **kwargs):
        key = label_values or tuple(kwargs.values())
        return MockLabeledMetric(self, key)
    
    def inc(self, amount: float = 1.0):
        with self._lock:
            self._values[()] = self._values.get((), 0.0) + amount
    
    def dec(self, amount: float = 1.0):
        with self._lock:
            self._values[()] = self._values.get((), 0.0) - amount
    
    def set(self, value: float):
        with self._lock:
            self._values[()] = value
    
    def observe(self, value: float):
        with self._lock:
            self._values[("last",)] = value


class MockLabeledMetric:
    def __init__(self, parent: MockMetric, labels: tuple):
        self.parent = parent
        self.labels = labels
    
    def inc(self, amount: float = 1.0):
        with self.parent._lock:
            self.parent._values[self.labels] = self.parent._values.get(self.labels, 0.0) + amount
    
    def dec(self, amount: float = 1.0):
        with self.parent._lock:
            self.parent._values[self.labels] = self.parent._values.get(self.labels, 0.0) - amount
    
    def set(self, value: float):
        with self.parent._lock:
            self.parent._values[self.labels] = value
    
    def observe(self, value: float):
        with self.parent._lock:
            self.parent._values[self.labels] = value


METRIC_DEFINITIONS: List[MetricDefinition] = [
    MetricDefinition(
        name="http_requests_total",
        description="Total number of HTTP requests",
        type=MetricType.COUNTER,
        labels=["endpoint", "method", "status_code"],
    ),
    MetricDefinition(
        name="http_request_duration_seconds",
        description="HTTP request duration in seconds",
        type=MetricType.HISTOGRAM,
        labels=["endpoint", "method"],
        buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
    ),
    MetricDefinition(
        name="http_requests_in_progress",
        description="Number of HTTP requests in progress",
        type=MetricType.GAUGE,
        labels=["endpoint"],
    ),
    MetricDefinition(
        name="model_predictions_total",
        description="Total number of model predictions",
        type=MetricType.COUNTER,
        labels=["model_id", "model_type", "status"],
    ),
    MetricDefinition(
        name="model_prediction_duration_seconds",
        description="Model prediction duration in seconds",
        type=MetricType.HISTOGRAM,
        labels=["model_id", "model_type"],
        buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
    ),
    MetricDefinition(
        name="model_loaded",
        description="Whether a model is loaded (1) or not (0)",
        type=MetricType.GAUGE,
        labels=["model_id", "model_type", "version"],
    ),
    MetricDefinition(
        name="audio_processing_total",
        description="Total number of audio processing operations",
        type=MetricType.COUNTER,
        labels=["operation", "status"],
    ),
    MetricDefinition(
        name="audio_processing_duration_seconds",
        description="Audio processing duration in seconds",
        type=MetricType.HISTOGRAM,
        labels=["operation"],
        buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
    ),
    MetricDefinition(
        name="task_queue_size",
        description="Number of tasks in queue",
        type=MetricType.GAUGE,
        labels=["queue_name"],
    ),
    MetricDefinition(
        name="task_execution_total",
        description="Total number of task executions",
        type=MetricType.COUNTER,
        labels=["task_name", "status"],
    ),
    MetricDefinition(
        name="task_execution_duration_seconds",
        description="Task execution duration in seconds",
        type=MetricType.HISTOGRAM,
        labels=["task_name"],
        buckets=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
    ),
    MetricDefinition(
        name="noise_level_db",
        description="Current noise level in dB",
        type=MetricType.GAUGE,
        labels=["sensor_id", "location_x", "location_y", "noise_type"],
    ),
    MetricDefinition(
        name="stress_score",
        description="Current stress score (0-1)",
        type=MetricType.GAUGE,
        labels=["sensor_id", "location_x", "location_y"],
    ),
    MetricDefinition(
        name="system_memory_usage_bytes",
        description="System memory usage in bytes",
        type=MetricType.GAUGE,
    ),
    MetricDefinition(
        name="system_cpu_usage_percent",
        description="System CPU usage percentage",
        type=MetricType.GAUGE,
    ),
    MetricDefinition(
        name="system_disk_usage_bytes",
        description="System disk usage in bytes",
        type=MetricType.GAUGE,
    ),
    MetricDefinition(
        name="health_check_status",
        description="Health check status (1=healthy, 0=unhealthy)",
        type=MetricType.GAUGE,
        labels=["component"],
    ),
]


class MetricsManager:
    _instance: Optional["MetricsManager"] = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, "_initialized") and self._initialized:
            return
        
        self.settings = get_settings().monitoring
        self.logger = get_logger("metrics_manager")
        self._registry = MetricsRegistry()
        self._http_server_started = False
        self._initialized = False
        
        if self.settings.enabled:
            self._initialize_metrics()
            self._initialized = True
    
    def _initialize_metrics(self):
        for definition in METRIC_DEFINITIONS:
            self._registry.register(definition)
        
        self.logger.info(
            f"Metrics manager initialized with {len(METRIC_DEFINITIONS)} metrics"
        )
        
        if PROMETHEUS_AVAILABLE and not self._http_server_started:
            try:
                start_http_server(self.settings.prometheus_port)
                self._http_server_started = True
                self.logger.info(
                    f"Prometheus metrics server started on port {self.settings.prometheus_port}"
                )
            except Exception as e:
                self.logger.warning(f"Failed to start Prometheus server: {e}")
    
    def get_metric(self, name: str) -> Optional[Any]:
        return self._registry.get(name)
    
    def increment_counter(
        self,
        name: str,
        amount: float = 1.0,
        labels: Optional[Dict[str, str]] = None,
    ):
        metric = self.get_metric(name)
        if metric is None:
            return
        
        if labels:
            metric.labels(**labels).inc(amount)
        else:
            metric.inc(amount)
    
    def set_gauge(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None,
    ):
        metric = self.get_metric(name)
        if metric is None:
            return
        
        if labels:
            metric.labels(**labels).set(value)
        else:
            metric.set(value)
    
    def observe_histogram(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None,
    ):
        metric = self.get_metric(name)
        if metric is None:
            return
        
        if labels:
            metric.labels(**labels).observe(value)
        else:
            metric.observe(value)
    
    @contextmanager
    def track_duration(
        self,
        metric_name: str,
        labels: Optional[Dict[str, str]] = None,
    ):
        start_time = time.time()
        try:
            yield
        finally:
            duration = time.time() - start_time
            self.observe_histogram(metric_name, duration, labels)
    
    def count_request(
        self,
        endpoint: str,
        method: str,
        status_code: int,
    ):
        self.increment_counter(
            "http_requests_total",
            labels={
                "endpoint": endpoint,
                "method": method,
                "status_code": str(status_code),
            },
        )
    
    def count_prediction(
        self,
        model_id: str,
        model_type: str,
        success: bool = True,
    ):
        status = "success" if success else "failure"
        self.increment_counter(
            "model_predictions_total",
            labels={
                "model_id": model_id,
                "model_type": model_type,
                "status": status,
            },
        )
    
    def record_noise_level(
        self,
        sensor_id: str,
        location_x: float,
        location_y: float,
        noise_type: str,
        db_level: float,
    ):
        self.set_gauge(
            "noise_level_db",
            db_level,
            labels={
                "sensor_id": sensor_id,
                "location_x": str(location_x),
                "location_y": str(location_y),
                "noise_type": noise_type,
            },
        )
    
    def record_stress_score(
        self,
        sensor_id: str,
        location_x: float,
        location_y: float,
        stress_score: float,
    ):
        self.set_gauge(
            "stress_score",
            stress_score,
            labels={
                "sensor_id": sensor_id,
                "location_x": str(location_x),
                "location_y": str(location_y),
            },
        )
    
    def set_health_status(
        self,
        component: str,
        healthy: bool,
    ):
        self.set_gauge(
            "health_check_status",
            1.0 if healthy else 0.0,
            labels={"component": component},
        )
    
    def update_system_metrics(self):
        try:
            import psutil
            
            memory = psutil.virtual_memory()
            self.set_gauge("system_memory_usage_bytes", memory.used)
            
            cpu_percent = psutil.cpu_percent(interval=0.1)
            self.set_gauge("system_cpu_usage_percent", cpu_percent)
            
            disk = psutil.disk_usage("/")
            self.set_gauge("system_disk_usage_bytes", disk.used)
            
        except ImportError:
            self.logger.debug("psutil not installed, skipping system metrics")
        except Exception as e:
            self.logger.warning(f"Failed to update system metrics: {e}")
    
    def generate_metrics(self) -> bytes:
        if PROMETHEUS_AVAILABLE:
            return generate_latest()
        return b""


metrics_manager = MetricsManager()


def monitor_duration(metric_name: str, labels: Optional[Dict[str, str]] = None):
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if not metrics_manager._initialized:
                return func(*args, **kwargs)
            
            with metrics_manager.track_duration(metric_name, labels):
                return func(*args, **kwargs)
        
        return wrapper
    
    return decorator


def count_operation(metric_name: str, status: str = "success"):
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                result = func(*args, **kwargs)
                if metrics_manager._initialized:
                    metrics_manager.increment_counter(
                        metric_name,
                        labels={"status": status},
                    )
                return result
            except Exception as e:
                if metrics_manager._initialized:
                    metrics_manager.increment_counter(
                        metric_name,
                        labels={"status": "failure"},
                    )
                raise
        
        return wrapper
    
    return decorator
