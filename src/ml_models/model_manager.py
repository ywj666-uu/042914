"""
模型管理服务 - 预训练模型加载与版本管理
支持模型懒加载、热更新、GPU/CPU自动检测、版本控制
"""

import os
import json
import threading
import hashlib
from typing import (
    Dict,
    Any,
    Optional,
    Type,
    Callable,
    Tuple,
    List,
    Generic,
    TypeVar,
)
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from enum import Enum
import warnings

import numpy as np

from src.core.settings import get_settings, ModelSettings
from src.core.errors import ModelException, ErrorCode, ERROR_MESSAGES
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")
warnings.filterwarnings("ignore", category=DeprecationWarning)


T = TypeVar("T")


class ModelType(Enum):
    RANDOM_FOREST = "random_forest"
    GRADIENT_BOOSTING = "gradient_boosting"
    CNN = "cnn"
    HYBRID = "hybrid"
    PREDICTOR = "predictor"
    FINGERPRINT = "fingerprint"


class ModelStatus(Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"


@dataclass
class ModelMetadata:
    model_id: str
    model_type: ModelType
    version: str
    created_at: datetime
    description: str = ""
    accuracy: Optional[float] = None
    training_dataset: str = ""
    features_used: List[str] = field(default_factory=list)
    dependencies: Dict[str, str] = field(default_factory=dict)
    checksum: str = ""
    size_bytes: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["model_type"] = self.model_type.value
        data["created_at"] = self.created_at.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelMetadata":
        data["model_type"] = ModelType(data["model_type"])
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        return cls(**data)


@dataclass
class ModelVersion:
    version: str
    path: str
    metadata: ModelMetadata
    is_default: bool = False
    loaded_at: Optional[datetime] = None


class ModelWrapper(Generic[T]):
    def __init__(
        self,
        model_id: str,
        model_type: ModelType,
        version: str,
        instance: Optional[T] = None,
    ):
        self.model_id = model_id
        self.model_type = model_type
        self.version = version
        self._instance: Optional[T] = instance
        self._status = ModelStatus.UNLOADED
        self._lock = threading.RLock()
        self._load_count = 0
        self._last_used: Optional[datetime] = None
        self._prediction_count = 0
        self._total_prediction_time_ms: float = 0.0
    
    @property
    def instance(self) -> Optional[T]:
        self._last_used = datetime.now()
        return self._instance
    
    @instance.setter
    def instance(self, value: Optional[T]):
        self._instance = value
        if value is not None:
            self._status = ModelStatus.LOADED
            self._load_count += 1
        else:
            self._status = ModelStatus.UNLOADED
    
    @property
    def status(self) -> ModelStatus:
        return self._status
    
    @property
    def is_loaded(self) -> bool:
        return self._status == ModelStatus.LOADED
    
    @property
    def avg_prediction_time_ms(self) -> float:
        if self._prediction_count == 0:
            return 0.0
        return self._total_prediction_time_ms / self._prediction_count
    
    def record_prediction(self, duration_ms: float):
        self._prediction_count += 1
        self._total_prediction_time_ms += duration_ms
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_type": self.model_type.value,
            "version": self.version,
            "status": self._status.value,
            "load_count": self._load_count,
            "prediction_count": self._prediction_count,
            "avg_prediction_time_ms": self.avg_prediction_time_ms,
            "last_used": self._last_used.isoformat() if self._last_used else None,
        }


class LazyModelLoader:
    def __init__(
        self,
        model_path: str,
        loader_func: Callable[[str], Any],
        model_id: str,
        model_type: ModelType,
        version: str,
    ):
        self.model_path = model_path
        self.loader_func = loader_func
        self.model_id = model_id
        self.model_type = model_type
        self.version = version
        self._wrapper: Optional[ModelWrapper[Any]] = None
        self._lock = threading.RLock()
    
    def get(self) -> ModelWrapper[Any]:
        with self._lock:
            if self._wrapper is None or not self._wrapper.is_loaded:
                self._load()
            return self._wrapper
    
    def _load(self):
        logger = get_logger("model_loader")
        trace_key = performance_logger.start(f"load_model:{self.model_id}")
        
        try:
            logger.info(f"Loading model: {self.model_id} (version: {self.version})")
            
            if self._wrapper is None:
                self._wrapper = ModelWrapper(
                    model_id=self.model_id,
                    model_type=self.model_type,
                    version=self.version,
                )
            
            self._wrapper._status = ModelStatus.LOADING
            
            instance = self.loader_func(self.model_path)
            self._wrapper.instance = instance
            
            performance_logger.end(trace_key, success=True)
            logger.info(f"Model loaded successfully: {self.model_id}")
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            if self._wrapper:
                self._wrapper._status = ModelStatus.ERROR
            logger.error(f"Failed to load model {self.model_id}: {str(e)}")
            raise ModelException(
                error_code=ErrorCode.MODEL_LOAD_ERROR,
                message=f"Failed to load model {self.model_id}: {str(e)}",
                model_name=self.model_id,
                cause=e,
            )
    
    def unload(self):
        with self._lock:
            if self._wrapper:
                self._wrapper.instance = None
                self._wrapper._status = ModelStatus.UNLOADED


@register_service(ModelSettings, lifecycle=Lifecycle.SINGLETON)
class ModelManager:
    def __init__(self, settings: Optional[ModelSettings] = None):
        self.settings = settings or get_settings().model
        self.logger = get_logger("model_manager")
        
        self._models: Dict[str, LazyModelLoader] = {}
        self._model_versions: Dict[str, List[ModelVersion]] = {}
        self._default_versions: Dict[str, str] = {}
        self._lock = threading.RLock()
        
        self._gpu_available = self._check_gpu_availability()
        self._device = "GPU" if self._gpu_available else "CPU"
        
        self._initialized = False
        
        self.logger.info(
            f"ModelManager initialized. "
            f"Device: {self._device}, "
            f"Models directory: {self.settings.models_dir}"
        )
    
    def _check_gpu_availability(self) -> bool:
        if not self.settings.use_gpu:
            self.logger.info("GPU usage disabled in settings")
            return False
        
        try:
            import tensorflow as tf
            
            gpus = tf.config.list_physical_devices("GPU")
            if gpus:
                if self.settings.gpu_memory_growth:
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                
                self.logger.info(f"GPU available: {len(gpus)} device(s)")
                return True
            else:
                self.logger.info("No GPU devices found")
                return False
                
        except ImportError:
            self.logger.info("TensorFlow not installed, GPU unavailable")
            return False
        except Exception as e:
            self.logger.warning(f"GPU check failed: {str(e)}")
            return False
    
    def initialize(self, scan_models: bool = True):
        with self._lock:
            if self._initialized:
                return
            
            if scan_models:
                self._scan_model_directory()
            
            self._initialized = True
            self.logger.info("ModelManager initialized successfully")
    
    def _scan_model_directory(self):
        models_dir = Path(self.settings.models_dir)
        
        if not models_dir.exists():
            self.logger.warning(f"Models directory not found: {models_dir}")
            return
        
        metadata_file = models_dir / "model_registry.json"
        if metadata_file.exists():
            self._load_registry(metadata_file)
        else:
            self.logger.info("No model registry found, scanning for individual models")
            self._scan_individual_models(models_dir)
    
    def _load_registry(self, registry_path: Path):
        try:
            with open(registry_path, "r", encoding="utf-8") as f:
                registry_data = json.load(f)
            
            for model_id, model_info in registry_data.get("models", {}).items():
                versions = []
                for version_info in model_info.get("versions", []):
                    metadata = ModelMetadata.from_dict(version_info["metadata"])
                    version = ModelVersion(
                        version=version_info["version"],
                        path=version_info["path"],
                        metadata=metadata,
                        is_default=version_info.get("is_default", False),
                    )
                    versions.append(version)
                
                if versions:
                    self._model_versions[model_id] = versions
                    
                    default_version = next((v for v in versions if v.is_default), versions[0])
                    self._default_versions[model_id] = default_version.version
                    
                    self._register_model_loader(model_id, default_version)
            
            self.logger.info(f"Loaded {len(self._model_versions)} models from registry")
            
        except Exception as e:
            self.logger.error(f"Failed to load model registry: {str(e)}")
            raise ModelException(
                error_code=ErrorCode.MODEL_LOAD_ERROR,
                message=f"Failed to load model registry: {str(e)}",
                cause=e,
            )
    
    def _scan_individual_models(self, models_dir: Path):
        model_files = {
            ModelType.RANDOM_FOREST: self.settings.rf_model_path,
            ModelType.PREDICTOR: self.settings.predictor_model_path,
        }
        
        for model_type, model_path in model_files.items():
            full_path = Path(model_path)
            if not full_path.is_absolute():
                full_path = models_dir / model_path
            
            if full_path.exists():
                model_id = model_type.value
                version = "1.0.0"
                
                metadata = ModelMetadata(
                    model_id=model_id,
                    model_type=model_type,
                    version=version,
                    created_at=datetime.now(),
                    description=f"Auto-registered {model_type.value} model",
                )
                
                model_version = ModelVersion(
                    version=version,
                    path=str(full_path),
                    metadata=metadata,
                    is_default=True,
                )
                
                self._model_versions[model_id] = [model_version]
                self._default_versions[model_id] = version
                
                self._register_model_loader(model_id, model_version)
                
                self.logger.info(f"Auto-registered model: {model_id} from {full_path}")
    
    def _register_model_loader(
        self,
        model_id: str,
        model_version: ModelVersion,
    ):
        model_type = model_version.metadata.model_type
        
        loader_func = self._get_loader_for_type(model_type)
        
        lazy_loader = LazyModelLoader(
            model_path=model_version.path,
            loader_func=loader_func,
            model_id=model_id,
            model_type=model_type,
            version=model_version.version,
        )
        
        self._models[model_id] = lazy_loader
        self.logger.info(f"Registered lazy loader for model: {model_id}")
    
    def _get_loader_for_type(self, model_type: ModelType) -> Callable[[str], Any]:
        def load_joblib(path: str):
            import joblib
            return joblib.load(path)
        
        def load_keras(path: str):
            from tensorflow import keras
            return keras.models.load_model(path)
        
        def load_json(path: str):
            import json
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        
        loaders = {
            ModelType.RANDOM_FOREST: load_joblib,
            ModelType.GRADIENT_BOOSTING: load_joblib,
            ModelType.CNN: load_keras,
            ModelType.PREDICTOR: load_joblib,
            ModelType.FINGERPRINT: load_json,
        }
        
        return loaders.get(model_type, load_joblib)
    
    def get_model(self, model_id: str, version: Optional[str] = None) -> ModelWrapper[Any]:
        with self._lock:
            if model_id not in self._models:
                raise ModelException(
                    error_code=ErrorCode.MODEL_NOT_FOUND,
                    message=f"Model not found: {model_id}",
                    model_name=model_id,
                )
            
            if version is None:
                version = self._default_versions.get(model_id)
            
            lazy_loader = self._models[model_id]
            return lazy_loader.get()
    
    def predict(
        self,
        model_id: str,
        features: np.ndarray,
        version: Optional[str] = None,
        **kwargs,
    ) -> Any:
        trace_key = performance_logger.start(f"predict:{model_id}")
        
        try:
            model_wrapper = self.get_model(model_id, version)
            model = model_wrapper.instance
            
            if model is None:
                raise ModelException(
                    error_code=ErrorCode.MODEL_NOT_INITIALIZED,
                    message=f"Model {model_id} is not initialized",
                    model_name=model_id,
                )
            
            if features.ndim == 1:
                features = features.reshape(1, -1)
            
            if hasattr(model, "predict_proba"):
                result = model.predict_proba(features)
            elif hasattr(model, "predict"):
                result = model.predict(features, **kwargs)
            else:
                raise ModelException(
                    error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                    message=f"Model {model_id} does not support prediction",
                    model_name=model_id,
                )
            
            duration_ms = (datetime.now() - datetime.now()).total_seconds() * 1000
            model_wrapper.record_prediction(duration_ms)
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "model_id": model_id,
                    "features_shape": list(features.shape),
                },
            )
            
            return result
            
        except ModelException:
            performance_logger.end(trace_key, success=False)
            raise
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"Prediction failed for model {model_id}: {str(e)}",
                model_name=model_id,
                cause=e,
            )
    
    def register_model(
        self,
        model_id: str,
        model_path: str,
        model_type: ModelType,
        version: str = "1.0.0",
        is_default: bool = True,
        metadata: Optional[ModelMetadata] = None,
    ):
        with self._lock:
            if metadata is None:
                metadata = ModelMetadata(
                    model_id=model_id,
                    model_type=model_type,
                    version=version,
                    created_at=datetime.now(),
                )
            
            model_version = ModelVersion(
                version=version,
                path=model_path,
                metadata=metadata,
                is_default=is_default,
            )
            
            if model_id not in self._model_versions:
                self._model_versions[model_id] = []
            
            self._model_versions[model_id].append(model_version)
            
            if is_default or model_id not in self._default_versions:
                self._default_versions[model_id] = version
            
            self._register_model_loader(model_id, model_version)
            
            self.logger.info(
                f"Registered model: {model_id} (version: {version}, type: {model_type.value})"
            )
    
    def unload_model(self, model_id: str):
        with self._lock:
            if model_id in self._models:
                self._models[model_id].unload()
                self.logger.info(f"Unloaded model: {model_id}")
    
    def reload_model(self, model_id: str, version: Optional[str] = None):
        with self._lock:
            self.unload_model(model_id)
            
            if model_id in self._models:
                self._models[model_id].get()
                self.logger.info(f"Reloaded model: {model_id}")
    
    def get_model_stats(self) -> Dict[str, Any]:
        stats = {
            "device": self._device,
            "gpu_available": self._gpu_available,
            "models": {},
        }
        
        for model_id, lazy_loader in self._models.items():
            if lazy_loader._wrapper:
                stats["models"][model_id] = lazy_loader._wrapper.get_stats()
            else:
                stats["models"][model_id] = {
                    "status": ModelStatus.UNLOADED.value,
                    "model_id": model_id,
                }
        
        return stats
    
    def list_models(self) -> List[Dict[str, Any]]:
        result = []
        
        for model_id, versions in self._model_versions.items():
            default_version = self._default_versions.get(model_id)
            
            result.append({
                "model_id": model_id,
                "versions": [
                    {
                        "version": v.version,
                        "is_default": v.version == default_version,
                        "metadata": v.metadata.to_dict(),
                    }
                    for v in versions
                ],
                "default_version": default_version,
                "is_loaded": model_id in self._models 
                          and self._models[model_id]._wrapper 
                          and self._models[model_id]._wrapper.is_loaded,
            })
        
        return result
    
    def save_registry(self, registry_path: Optional[str] = None):
        if registry_path is None:
            registry_path = os.path.join(self.settings.models_dir, "model_registry.json")
        
        registry_data = {
            "created_at": datetime.now().isoformat(),
            "device": self._device,
            "models": {},
        }
        
        for model_id, versions in self._model_versions.items():
            registry_data["models"][model_id] = {
                "default_version": self._default_versions.get(model_id),
                "versions": [
                    {
                        "version": v.version,
                        "path": v.path,
                        "is_default": v.is_default,
                        "metadata": v.metadata.to_dict(),
                    }
                    for v in versions
                ],
            }
        
        os.makedirs(os.path.dirname(registry_path), exist_ok=True)
        
        with open(registry_path, "w", encoding="utf-8") as f:
            json.dump(registry_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Model registry saved to: {registry_path}")
    
    @property
    def device(self) -> str:
        return self._device
    
    @property
    def gpu_available(self) -> bool:
        return self._gpu_available
