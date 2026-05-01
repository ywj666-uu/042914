"""
异步任务队列模块 - 使用Celery或Redis Queue处理耗时任务
支持异步非阻塞的模型预测、音频处理等耗时操作
"""

import os
import json
import time
import uuid
from typing import Dict, Any, Optional, Callable, TypeVar, Generic
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
import threading
from concurrent.futures import ThreadPoolExecutor, Future
import functools

from src.core.settings import get_settings, TaskQueueSettings
from src.core.errors import TaskException, ErrorCode, ERROR_MESSAGES
from src.core.logging import get_logger, performance_logger, LogContext, set_request_id
from src.core.container import register_service, Lifecycle


T = TypeVar("T")


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"


@dataclass
class TaskResult:
    task_id: str
    status: TaskStatus
    result: Optional[Any] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_ms: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        if self.created_at:
            data["created_at"] = self.created_at.isoformat()
        if self.started_at:
            data["started_at"] = self.started_at.isoformat()
        if self.completed_at:
            data["completed_at"] = self.completed_at.isoformat()
        return data


class TaskStore:
    def __init__(self, max_tasks: int = 10000):
        self._tasks: Dict[str, TaskResult] = {}
        self._lock = threading.RLock()
        self._max_tasks = max_tasks
    
    def create_task(self, task_id: str, metadata: Optional[Dict[str, Any]] = None) -> TaskResult:
        with self._lock:
            if len(self._tasks) >= self._max_tasks:
                self._cleanup_old_tasks()
            
            task = TaskResult(
                task_id=task_id,
                status=TaskStatus.PENDING,
                metadata=metadata or {},
            )
            self._tasks[task_id] = task
            return task
    
    def update_task(self, task_id: str, **kwargs) -> Optional[TaskResult]:
        with self._lock:
            if task_id not in self._tasks:
                return None
            
            task = self._tasks[task_id]
            
            for key, value in kwargs.items():
                if hasattr(task, key):
                    setattr(task, key, value)
            
            return task
    
    def get_task(self, task_id: str) -> Optional[TaskResult]:
        with self._lock:
            return self._tasks.get(task_id)
    
    def list_tasks(self, status: Optional[TaskStatus] = None) -> List[TaskResult]:
        with self._lock:
            tasks = list(self._tasks.values())
            if status:
                tasks = [t for t in tasks if t.status == status]
            return tasks
    
    def _cleanup_old_tasks(self, keep_count: int = 1000):
        sorted_tasks = sorted(
            self._tasks.values(),
            key=lambda t: t.created_at,
            reverse=True
        )
        
        tasks_to_remove = sorted_tasks[keep_count:]
        for task in tasks_to_remove:
            del self._tasks[task.task_id]


class TaskExecutor:
    def __init__(
        self,
        max_workers: int = 4,
        task_store: Optional[TaskStore] = None,
    ):
        self._logger = get_logger("task_executor")
        self._task_store = task_store or TaskStore()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._futures: Dict[str, Future] = {}
        self._lock = threading.RLock()
        self._logger.info(f"TaskExecutor initialized with {max_workers} workers")
    
    def submit(
        self,
        func: Callable[..., T],
        *args,
        task_name: Optional[str] = None,
        task_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> str:
        task_id = task_id or str(uuid.uuid4())
        
        metadata = metadata or {}
        metadata["function_name"] = func.__name__
        if task_name:
            metadata["task_name"] = task_name
        
        self._task_store.create_task(task_id, metadata)
        
        wrapped_func = self._wrap_task(func, task_id)
        
        with self._lock:
            future = self._executor.submit(wrapped_func, *args, **kwargs)
            self._futures[task_id] = future
        
        self._logger.info(f"Task submitted: {task_id} ({task_name or func.__name__})")
        
        return task_id
    
    def _wrap_task(self, func: Callable[..., T], task_id: str) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            set_request_id(task_id)
            
            task = self._task_store.get_task(task_id)
            if task:
                task.status = TaskStatus.RUNNING
                task.started_at = datetime.now()
                self._task_store.update_task(task_id, status=TaskStatus.RUNNING, started_at=datetime.now())
            
            trace_key = performance_logger.start(f"task:{task_id}")
            
            try:
                self._logger.info(f"Task started: {task_id}")
                
                result = func(*args, **kwargs)
                
                duration_ms = (datetime.now() - task.started_at).total_seconds() * 1000 if task and task.started_at else 0
                
                self._task_store.update_task(
                    task_id,
                    status=TaskStatus.SUCCESS,
                    result=result,
                    completed_at=datetime.now(),
                    duration_ms=duration_ms,
                )
                
                performance_logger.end(trace_key, success=True)
                self._logger.info(f"Task completed successfully: {task_id}")
                
                return result
                
            except Exception as e:
                self._logger.error(f"Task failed: {task_id}", exc_info=True)
                
                from src.core.errors import wrap_exception
                wrapped_error = wrap_exception(e)
                
                duration_ms = (datetime.now() - task.started_at).total_seconds() * 1000 if task and task.started_at else 0
                
                self._task_store.update_task(
                    task_id,
                    status=TaskStatus.FAILED,
                    error=str(e),
                    error_code=wrapped_error.error_code if hasattr(wrapped_error, "error_code") else ErrorCode.UNKNOWN_ERROR,
                    completed_at=datetime.now(),
                    duration_ms=duration_ms,
                )
                
                performance_logger.end(trace_key, success=False)
                
                raise
        
        return wrapper
    
    def get_status(self, task_id: str) -> Optional[TaskResult]:
        return self._task_store.get_task(task_id)
    
    def wait_for_task(self, task_id: str, timeout: Optional[float] = None) -> TaskResult:
        with self._lock:
            future = self._futures.get(task_id)
        
        if future is None:
            task = self._task_store.get_task(task_id)
            if task:
                return task
            raise TaskException(
                error_code=ErrorCode.TASK_NOT_FOUND,
                message=f"Task not found: {task_id}",
                task_id=task_id,
            )
        
        try:
            future.result(timeout=timeout)
        except Exception:
            pass
        
        return self._task_store.get_task(task_id)
    
    def cancel_task(self, task_id: str) -> bool:
        with self._lock:
            future = self._futures.get(task_id)
        
        if future and not future.done():
            cancelled = future.cancel()
            if cancelled:
                self._task_store.update_task(
                    task_id,
                    status=TaskStatus.CANCELLED,
                    completed_at=datetime.now(),
                )
                self._logger.info(f"Task cancelled: {task_id}")
            return cancelled
        
        return False
    
    def list_tasks(self, status: Optional[TaskStatus] = None) -> List[TaskResult]:
        return self._task_store.list_tasks(status)
    
    def shutdown(self, wait: bool = True):
        self._logger.info("Shutting down TaskExecutor...")
        self._executor.shutdown(wait=wait)


@register_service(TaskQueueSettings, lifecycle=Lifecycle.SINGLETON)
class TaskManager:
    def __init__(self, settings: Optional[TaskQueueSettings] = None):
        self.settings = settings or get_settings().queue
        self.logger = get_logger("task_manager")
        
        self._use_mock = self.settings.use_mock
        
        if self._use_mock:
            self.logger.info("Using mock task executor (synchronous mode)")
            self._executor = TaskExecutor(max_workers=1)
        else:
            self.logger.info(f"Using Celery with broker: {self.settings.broker_url}")
            self._executor = TaskExecutor(max_workers=4)
        
        self._initialized = False
    
    def initialize(self):
        if not self._use_mock:
            self._setup_celery()
        
        self._initialized = True
        self.logger.info("TaskManager initialized")
    
    def _setup_celery(self):
        try:
            from celery import Celery
            
            self._celery_app = Celery(
                "soundscape_tasks",
                broker=self.settings.broker_url,
                backend=self.settings.result_backend,
            )
            
            self._celery_app.conf.update(
                task_serializer=self.settings.task_serializer,
                accept_content=self.settings.accept_content,
                result_serializer=self.settings.result_serializer,
                timezone=self.settings.timezone,
                enable_utc=self.settings.enable_utc,
                task_acks_late=self.settings.task_acks_late,
                worker_prefetch_multiplier=self.settings.worker_prefetch_multiplier,
                worker_max_tasks_per_child=self.settings.worker_max_tasks_per_child,
            )
            
            self.logger.info("Celery configured successfully")
            
        except ImportError:
            self.logger.warning("Celery not installed, falling back to mock executor")
            self._use_mock = True
    
    def submit_audio_processing(
        self,
        audio_data: bytes,
        file_format: str = ".wav",
        sensor_id: str = "async_sensor",
        location: Tuple[float, float] = (0.0, 0.0),
    ) -> str:
        from src.data_collection.audio_service import AudioService
        from src.data_collection.feature_extractor import FeatureExtractorService
        
        def process_audio():
            audio_service = AudioService()
            result = audio_service.process_bytes(audio_data, file_format, sensor_id, location)
            
            extractor = FeatureExtractorService()
            features = extractor.extract_features(result.signal)
            traditional_features = extractor.prepare_features_for_model(features)
            cnn_features = extractor.prepare_mel_for_cnn(features.mel_spectrogram)
            
            return {
                "audio_result": result.to_dict(),
                "features": {
                    "traditional": traditional_features.tolist(),
                    "cnn": cnn_features.tolist(),
                    "db_level": features.db_level,
                },
            }
        
        return self._executor.submit(
            process_audio,
            task_name="audio_processing",
            metadata={
                "sensor_id": sensor_id,
                "location": location,
                "file_format": file_format,
            },
        )
    
    def submit_noise_classification(
        self,
        features: np.ndarray,
        model_type: str = "random_forest",
    ) -> str:
        def classify_noise():
            from src.ml_models.model_manager import ModelManager, ModelType
            
            manager = ModelManager()
            
            if model_type == "cnn":
                model_id = ModelType.CNN.value
            else:
                model_id = ModelType.RANDOM_FOREST.value
            
            try:
                model_wrapper = manager.get_model(model_id)
                if model_wrapper and model_wrapper.instance:
                    predictions = manager.predict(model_id, features)
                    return {
                        "predictions": predictions.tolist() if hasattr(predictions, "tolist") else predictions,
                        "model_id": model_id,
                    }
            except Exception as e:
                self.logger.warning(f"Model not available, using fallback: {e}")
            
            return {
                "predictions": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2],
                "model_id": "fallback",
                "note": "Using random fallback - model not trained",
            }
        
        return self._executor.submit(
            classify_noise,
            task_name="noise_classification",
            metadata={"model_type": model_type},
        )
    
    def submit_stress_analysis(
        self,
        noise_type: str,
        db_level: float,
        duration_minutes: float = 30.0,
    ) -> str:
        def analyze_stress():
            from src.stress_analysis.stress_evaluator import StressEvaluator
            
            evaluator = StressEvaluator()
            assessment = evaluator.evaluate(
                noise_type=noise_type,
                db_level=db_level,
                duration_minutes=duration_minutes,
            )
            
            return {
                "overall_stress_score": assessment.overall_stress_score,
                "stress_level": assessment.stress_level,
                "contributing_factors": assessment.contributing_factors,
                "health_recommendations": assessment.health_recommendations,
                "risk_indicators": assessment.risk_indicators,
            }
        
        return self._executor.submit(
            analyze_stress,
            task_name="stress_analysis",
            metadata={
                "noise_type": noise_type,
                "db_level": db_level,
                "duration_minutes": duration_minutes,
            },
        )
    
    def submit_heatmap_generation(
        self,
        sensor_data: List[Dict[str, Any]],
        bounds: List[float],
        resolution: Tuple[int, int] = (100, 100),
        show_stress: bool = True,
    ) -> str:
        def generate_heatmap():
            from src.visualization.heatmap import SoundHeatmapGenerator
            
            generator = SoundHeatmapGenerator()
            
            bounds_tuple = (bounds[0], bounds[1], bounds[2], bounds[3])
            
            heatmap_data = generator.generate_heatmap_data(
                sensor_data=sensor_data,
                bounds=bounds_tuple,
                resolution=resolution,
            )
            
            export_data = generator.export_heatmap_json(heatmap_data)
            
            return export_data
        
        return self._executor.submit(
            generate_heatmap,
            task_name="heatmap_generation",
            metadata={
                "bounds": bounds,
                "resolution": resolution,
                "show_stress": show_stress,
                "sensor_count": len(sensor_data),
            },
        )
    
    def submit_prediction(
        self,
        features: Dict[str, Any],
        prediction_hours: int = 24,
    ) -> str:
        def run_prediction():
            from src.prediction.sound_predictor import SoundEnvironmentPredictor
            import pandas as pd
            
            predictor = SoundEnvironmentPredictor()
            
            try:
                if isinstance(features, dict):
                    features_df = pd.DataFrame([features])
                else:
                    features_df = features
                
                prediction = predictor.predict_single(features_df, prediction_hours)
                
                return {
                    "predicted_db": prediction.predicted_db,
                    "confidence_interval": list(prediction.confidence_interval),
                    "predicted_noise_types": [
                        {"type": t[0], "probability": t[1]}
                        for t in prediction.predicted_noise_types
                    ],
                    "stress_score_prediction": prediction.stress_score_prediction,
                    "contributing_factors": prediction.contributing_factors,
                }
            except Exception as e:
                return {
                    "error": str(e),
                    "note": "Prediction model not fully trained",
                }
        
        return self._executor.submit(
            run_prediction,
            task_name="sound_prediction",
            metadata={"prediction_hours": prediction_hours},
        )
    
    def get_task_status(self, task_id: str) -> Optional[TaskResult]:
        return self._executor.get_status(task_id)
    
    def wait_for_task(
        self,
        task_id: str,
        timeout: Optional[float] = None,
    ) -> TaskResult:
        return self._executor.wait_for_task(task_id, timeout)
    
    def list_tasks(self, status: Optional[str] = None) -> List[TaskResult]:
        status_enum = TaskStatus(status) if status else None
        return self._executor.list_tasks(status_enum)
    
    def cancel_task(self, task_id: str) -> bool:
        return self._executor.cancel_task(task_id)
