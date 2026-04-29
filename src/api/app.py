"""
重构版API应用 - 整合所有改进
- 新配置系统
- 错误处理
- 日志追踪
- 异步任务队列
- Prometheus监控
"""

import os
import uuid
import time
from typing import List, Dict, Any, Optional, BinaryIO
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Depends, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.exception_handlers import RequestValidationError
from pydantic import BaseModel, Field
import numpy as np

from src.core.settings import get_settings, AppSettings
from src.core.errors import (
    BaseAppException,
    AudioException,
    ModelException,
    TaskException,
    ErrorCode,
    ERROR_MESSAGES,
)
from src.core.logging import (
    get_logger,
    set_request_id,
    clear_request_id,
    get_request_id,
    LogContext,
)
from src.core.monitoring import (
    metrics_manager,
    monitor_duration,
    count_operation,
)
from src.core.tasks import TaskManager, TaskStatus, TaskResult
from src.ml_models.model_manager import ModelManager, ModelType
from src.data_collection.audio_service import AudioService
from src.data_collection.feature_extractor import FeatureExtractorService
from src.stress_analysis.stress_evaluator import StressEvaluator
from src.data_integration.integration import DataIntegrator
from src.recommendation.strategy_recommender import StrategyRecommender
from src.visualization.heatmap import SoundHeatmapGenerator


logger = get_logger("api_app")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting application...")
    
    try:
        from src.core.container import get_container
        
        container = get_container()
        
        container.register_singleton(AppSettings, instance=settings)
        container.register_singleton(AudioService)
        container.register_singleton(FeatureExtractorService)
        container.register_singleton(ModelManager)
        container.register_singleton(TaskManager)
        container.register_singleton(StressEvaluator)
        container.register_singleton(DataIntegrator)
        container.register_singleton(StrategyRecommender)
        container.register_singleton(SoundHeatmapGenerator)
        
        logger.info("Dependency injection container initialized")
        
        if settings.monitoring.enabled:
            metrics_manager.set_health_status("api", True)
            metrics_manager.set_health_status("database", True)
            metrics_manager.set_health_status("models", True)
            logger.info(f"Prometheus metrics enabled on port {settings.monitoring.prometheus_port}")
        
        logger.info("Application started successfully")
        
        yield
        
        logger.info("Shutting down application...")
        
        metrics_manager.set_health_status("api", False)
        
        logger.info("Application shutdown complete")
        
    except Exception as e:
        logger.error(f"Startup failed: {e}", exc_info=True)
        raise


app = FastAPI(
    title="城市声景生态规划师 API",
    description="利用声学指纹识别和机器学习分析城市噪音，预测声环境质量并推荐干预策略",
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    set_request_id(request_id)
    
    start_time = time.time()
    endpoint = request.url.path
    method = request.method
    
    try:
        metrics_manager.increment_counter(
            "http_requests_in_progress",
            labels={"endpoint": endpoint},
        )
        
        response = await call_next(request)
        
        duration = time.time() - start_time
        metrics_manager.observe_histogram(
            "http_request_duration_seconds",
            duration,
            labels={"endpoint": endpoint, "method": method},
        )
        metrics_manager.count_request(endpoint, method, response.status_code)
        
        response.headers["X-Request-ID"] = request_id
        
        return response
        
    except Exception as e:
        duration = time.time() - start_time
        logger.error(f"Request failed: {endpoint}", exc_info=True)
        
        metrics_manager.count_request(endpoint, method, 500)
        
        raise
        
    finally:
        metrics_manager.increment_counter(
            "http_requests_in_progress",
            amount=-1.0,
            labels={"endpoint": endpoint},
        )
        clear_request_id()


@app.exception_handler(BaseAppException)
async def app_exception_handler(request: Request, exc: BaseAppException):
    logger.error(
        f"Application error: {exc.error_code} - {exc.message}",
        extra={"error_details": exc.to_dict()},
    )
    
    status_code = 500
    if exc.category.value in ["VALIDATION", "CONFIG", "DATA"]:
        status_code = 400
    elif exc.category.value == "MODEL" and exc.error_code == ErrorCode.MODEL_NOT_FOUND:
        status_code = 404
    elif exc.category.value == "TASK" and exc.error_code == ErrorCode.TASK_TIMEOUT:
        status_code = 408
    
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": exc.error_code,
                "message": exc.message,
                "category": exc.category.value,
                "details": exc.details,
                "retryable": exc.retryable,
                "request_id": get_request_id(),
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning(f"Validation error: {exc.errors()}")
    
    field_errors = {}
    for error in exc.errors():
        field = ".".join(str(loc) for loc in error["loc"] if loc != "body")
        if field not in field_errors:
            field_errors[field] = []
        field_errors[field].append(error["msg"])
    
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": ErrorCode.VALIDATION_FIELD_ERROR,
                "message": "请求参数验证失败",
                "category": "VALIDATION",
                "field_errors": field_errors,
                "request_id": get_request_id(),
            }
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    
    from src.core.errors import wrap_exception
    wrapped = wrap_exception(exc)
    
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": wrapped.error_code,
                "message": str(exc) if settings.debug else "服务器内部错误",
                "category": wrapped.category.value,
                "request_id": get_request_id(),
            }
        },
    )


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str
    environment: str
    components: Dict[str, bool]


class AudioAnalysisRequest(BaseModel):
    sensor_id: str = Field(default="sensor_001", description="传感器ID")
    location_x: float = Field(default=0.0, description="经度/X坐标")
    location_y: float = Field(default=0.0, description="纬度/Y坐标")


class PredictionRequest(BaseModel):
    location_x: float = Field(default=0.0, description="经度/X坐标")
    location_y: float = Field(default=0.0, description="纬度/Y坐标")
    area_type: str = Field(default="commercial", description="区域类型")
    prediction_hours: int = Field(default=24, ge=1, le=168, description="预测小时数")


class RecommendationRequest(BaseModel):
    location_x: float = Field(default=0.0, description="经度/X坐标")
    location_y: float = Field(default=0.0, description="纬度/Y坐标")
    db_level: float = Field(default=70.0, ge=0, le=120, description="分贝水平")
    noise_type: str = Field(default="traffic", description="噪音类型")
    area_type: str = Field(default="commercial", description="区域类型")
    noise_types: Optional[Dict[str, float]] = Field(default=None, description="噪音类型概率分布")


class HeatmapRequest(BaseModel):
    sensor_data: List[Dict[str, Any]] = Field(description="传感器数据列表")
    bounds: List[float] = Field(
        default=[0.0, 0.0, 10.0, 10.0],
        description="边界 [min_x, min_y, max_x, max_y]",
    )
    resolution_x: int = Field(default=100, ge=50, le=500, description="X分辨率")
    resolution_y: int = Field(default=100, ge=50, le=500, description="Y分辨率")
    show_stress: bool = Field(default=True, description="是否显示压力热力图")
    title: str = Field(default="城市声景热力图", description="热力图标题")


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    result: Optional[Any] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_ms: Optional[float] = None


@app.get("/", response_model=Dict[str, Any])
async def root():
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "status": "running",
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "health": "/api/health",
            "metrics": "/metrics",
            "noise_analysis": "/api/noise/analyze",
            "async_analysis": "/api/noise/analyze/async",
            "prediction": "/api/predict/future",
            "recommendation": "/api/recommend/strategies",
            "heatmap": "/api/visualization/heatmap",
            "tasks": "/api/tasks",
        },
    }


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    components = {
        "api": True,
    }
    
    try:
        from src.ml_models.model_manager import ModelManager
        manager = ModelManager()
        components["models"] = True
    except Exception:
        components["models"] = False
    
    if settings.monitoring.enabled:
        for component, healthy in components.items():
            metrics_manager.set_health_status(component, healthy)
    
    return HealthResponse(
        status="healthy" if all(components.values()) else "degraded",
        timestamp=datetime.now().isoformat(),
        version=settings.app_version,
        environment=settings.environment,
        components=components,
    )


@app.get("/metrics")
async def get_metrics():
    if not PROMETHEUS_AVAILABLE:
        return PlainTextResponse(
            content="# Prometheus client not installed",
            media_type="text/plain",
        )
    
    metrics = metrics_manager.generate_metrics()
    return PlainTextResponse(
        content=metrics,
        media_type="text/plain",
    )


@app.post("/api/noise/analyze")
@monitor_duration("http_request_duration_seconds", {"endpoint": "/api/noise/analyze"})
async def analyze_noise(
    request: AudioAnalysisRequest,
    audio_file: Optional[UploadFile] = File(None, description="音频文件"),
):
    try:
        audio_service = AudioService()
        feature_extractor = FeatureExtractorService()
        stress_evaluator = StressEvaluator()
        model_manager = ModelManager()
        
        if audio_file:
            audio_bytes = await audio_file.read()
            file_ext = os.path.splitext(audio_file.filename)[1].lower() if audio_file.filename else ".wav"
            
            result = audio_service.process_bytes(
                audio_bytes=audio_bytes,
                file_format=file_ext,
                sensor_id=request.sensor_id,
                location=(request.location_x, request.location_y),
            )
        else:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "code": ErrorCode.VALIDATION_REQUIRED,
                        "message": "请提供音频文件",
                        "category": "VALIDATION",
                    }
                },
            )
        
        features = feature_extractor.extract_features(result.signal)
        traditional_features = feature_extractor.prepare_features_for_model(features)
        
        try:
            predictions = model_manager.predict(
                ModelType.RANDOM_FOREST.value,
                traditional_features,
            )
            
            if hasattr(predictions, "shape") and len(predictions.shape) > 1:
                predicted_idx = np.argmax(predictions[0])
                confidence = float(predictions[0][predicted_idx])
                all_probs = {
                    cls: float(prob)
                    for cls, prob in zip(settings.model.noise_classes, predictions[0])
                }
            else:
                predicted_idx = int(predictions[0]) if hasattr(predictions, "__getitem__") else 0
                confidence = 0.7
                all_probs = {cls: 1.0 / len(settings.model.noise_classes) for cls in settings.model.noise_classes}
                all_probs[settings.model.noise_classes[predicted_idx]] = confidence
            
            predicted_class = settings.model.noise_classes[predicted_idx]
            
        except Exception as e:
            logger.warning(f"Model prediction failed, using fallback: {e}")
            predicted_class = result.quality.quality_score > 0.5 and "traffic" or "other"
            confidence = 0.5
            all_probs = {cls: 1.0 / len(settings.model.noise_classes) for cls in settings.model.noise_classes}
        
        stress_assessment = stress_evaluator.evaluate(
            noise_type=predicted_class,
            db_level=result.quality.db_level,
            duration_minutes=30.0,
        )
        
        metrics_manager.record_noise_level(
            sensor_id=request.sensor_id,
            location_x=request.location_x,
            location_y=request.location_y,
            noise_type=predicted_class,
            db_level=result.quality.db_level,
        )
        metrics_manager.record_stress_score(
            sensor_id=request.sensor_id,
            location_x=request.location_x,
            location_y=request.location_y,
            stress_score=stress_assessment.overall_stress_score,
        )
        
        return {
            "status": "success",
            "request_id": get_request_id(),
            "timestamp": datetime.now().isoformat(),
            "sensor_info": {
                "sensor_id": request.sensor_id,
                "location": {
                    "x": request.location_x,
                    "y": request.location_y,
                },
            },
            "audio_metadata": {
                "db_level": result.quality.db_level,
                "duration": result.metadata.duration,
                "sample_rate": result.metadata.sample_rate,
                "original_sample_rate": result.metadata.original_sample_rate,
            },
            "audio_quality": {
                "rms": result.quality.rms,
                "snr_estimate": result.quality.snr_estimate,
                "peak_amplitude": result.quality.peak_amplitude,
                "zero_crossing_rate": result.quality.zero_crossing_rate,
                "is_silent": result.quality.is_silent,
                "is_clipped": result.quality.is_clipped,
                "quality_score": result.quality.quality_score,
            },
            "classification": {
                "predicted_class": predicted_class,
                "confidence": confidence,
                "all_probabilities": all_probs,
            },
            "stress_assessment": {
                "overall_stress_score": stress_assessment.overall_stress_score,
                "stress_level": stress_assessment.stress_level,
                "contributing_factors": stress_assessment.contributing_factors,
                "health_recommendations": stress_assessment.health_recommendations,
                "risk_indicators": stress_assessment.risk_indicators,
            },
            "processing_time_ms": result.processing_time_ms,
        }
        
    except BaseAppException:
        raise
    except Exception as e:
        from src.core.errors import wrap_exception
        raise wrap_exception(e)


@app.post("/api/noise/analyze/async")
async def analyze_noise_async(
    request: AudioAnalysisRequest,
    audio_file: UploadFile = File(..., description="音频文件"),
):
    try:
        audio_bytes = await audio_file.read()
        file_ext = os.path.splitext(audio_file.filename)[1].lower() if audio_file.filename else ".wav"
        
        task_manager = TaskManager()
        
        task_id = task_manager.submit_audio_processing(
            audio_data=audio_bytes,
            file_format=file_ext,
            sensor_id=request.sensor_id,
            location=(request.location_x, request.location_y),
        )
        
        return {
            "status": "accepted",
            "task_id": task_id,
            "request_id": get_request_id(),
            "message": "音频分析任务已提交，请使用 /api/tasks/{task_id} 查看状态",
            "poll_url": f"/api/tasks/{task_id}",
        }
        
    except BaseAppException:
        raise
    except Exception as e:
        from src.core.errors import wrap_exception
        raise wrap_exception(e)


@app.get("/api/tasks", response_model=List[TaskStatusResponse])
async def list_tasks(
    status: Optional[str] = Query(default=None, description="任务状态筛选"),
):
    try:
        task_manager = TaskManager()
        tasks = task_manager.list_tasks(status)
        
        return [
            TaskStatusResponse(
                task_id=t.task_id,
                status=t.status.value,
                result=t.result,
                error=t.error,
                created_at=t.created_at.isoformat() if t.created_at else None,
                started_at=t.started_at.isoformat() if t.started_at else None,
                completed_at=t.completed_at.isoformat() if t.completed_at else None,
                duration_ms=t.duration_ms,
            )
            for t in tasks
        ]
        
    except Exception as e:
        from src.core.errors import wrap_exception
        raise wrap_exception(e)


@app.get("/api/tasks/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    try:
        task_manager = TaskManager()
        task = task_manager.get_task_status(task_id)
        
        if task is None:
            raise TaskException(
                error_code=ErrorCode.TASK_NOT_FOUND,
                message=f"任务不存在: {task_id}",
                task_id=task_id,
            )
        
        return TaskStatusResponse(
            task_id=task.task_id,
            status=task.status.value,
            result=task.result,
            error=task.error,
            created_at=task.created_at.isoformat() if task.created_at else None,
            started_at=task.started_at.isoformat() if task.started_at else None,
            completed_at=task.completed_at.isoformat() if task.completed_at else None,
            duration_ms=task.duration_ms,
        )
        
    except BaseAppException:
        raise
    except Exception as e:
        from src.core.errors import wrap_exception
        raise wrap_exception(e)


@app.post("/api/predict/future")
@monitor_duration("http_request_duration_seconds", {"endpoint": "/api/predict/future"})
async def predict_future(request: PredictionRequest):
    try:
        data_integrator = DataIntegrator()
        from src.prediction.sound_predictor import SoundEnvironmentPredictor
        
        sound_predictor = SoundEnvironmentPredictor()
        
        integrated_data = data_integrator.get_integrated_data(
            location=(request.location_x, request.location_y),
            area_type=request.area_type,
        )
        
        historical_features = data_integrator.get_features_for_prediction(
            hours=24,
            location=(request.location_x, request.location_y),
            area_type=request.area_type,
        )
        
        if not sound_predictor.is_trained:
            return {
                "status": "partial",
                "request_id": get_request_id(),
                "message": "预测模型未训练，返回当前环境数据",
                "current_conditions": {
                    "weather": integrated_data.weather.to_dict(),
                    "people_flow": integrated_data.people_flow.to_dict(),
                    "additional_features": integrated_data.additional_features,
                },
                "predictions": [],
            }
        
        prediction_result = sound_predictor.predict_hourly(
            base_features=historical_features,
            hours=request.prediction_hours,
            location=(request.location_x, request.location_y),
        )
        
        predictions_summary = []
        for pred in prediction_result.predictions:
            predictions_summary.append({
                "hour": pred.prediction_horizon,
                "timestamp": pred.timestamp.isoformat(),
                "predicted_db": pred.predicted_db,
                "confidence_interval": {
                    "lower": pred.confidence_interval[0],
                    "upper": pred.confidence_interval[1],
                },
                "predicted_noise_types": [
                    {"type": t[0], "probability": t[1]}
                    for t in pred.predicted_noise_types
                ],
                "stress_score_prediction": pred.stress_score_prediction,
                "contributing_factors": pred.contributing_factors,
            })
        
        return {
            "status": "success",
            "request_id": get_request_id(),
            "location": {
                "x": request.location_x,
                "y": request.location_y,
            },
            "area_type": request.area_type,
            "prediction_horizon_hours": request.prediction_hours,
            "current_conditions": {
                "weather": integrated_data.weather.to_dict(),
                "people_flow": integrated_data.people_flow.to_dict(),
                "additional_features": integrated_data.additional_features,
            },
            "predictions": predictions_summary,
            "analysis": {
                "overall_trend": prediction_result.overall_trend,
                "risk_periods": prediction_result.risk_periods,
            },
            "model_info": sound_predictor.get_model_info(),
        }
        
    except BaseAppException:
        raise
    except Exception as e:
        from src.core.errors import wrap_exception
        raise wrap_exception(e)


@app.post("/api/recommend/strategies")
@monitor_duration("http_request_duration_seconds", {"endpoint": "/api/recommend/strategies"})
async def recommend_strategies(request: RecommendationRequest):
    try:
        strategy_recommender = StrategyRecommender()
        
        current_noise = {
            "db_level": request.db_level,
            "noise_type": request.noise_type,
            "noise_types": request.noise_types or {request.noise_type: 1.0},
        }
        
        predicted_noise = {
            "db_level": request.db_level * 1.05,
            "trend": "stable",
        }
        
        result = strategy_recommender.recommend(
            current_noise=current_noise,
            predicted_noise=predicted_noise,
            location=(request.location_x, request.location_y),
            area_type=request.area_type,
        )
        
        primary_strategies = []
        for s in result.primary_strategies:
            primary_strategies.append({
                "strategy_id": s.strategy_id,
                "category": s.category.value,
                "name": s.name,
                "description": s.description,
                "expected_impact": s.expected_impact,
                "implementation_cost": s.implementation_cost,
                "time_to_implement": s.time_to_implement,
                "priority": s.priority,
                "target_noise_types": s.target_noise_types,
                "metrics_for_success": s.metrics_for_success,
            })
        
        secondary_strategies = []
        for s in result.secondary_strategies:
            secondary_strategies.append({
                "strategy_id": s.strategy_id,
                "category": s.category.value,
                "name": s.name,
                "description": s.description,
                "expected_impact": s.expected_impact,
                "implementation_cost": s.implementation_cost,
                "time_to_implement": s.time_to_implement,
            })
        
        quick_wins = []
        for s in result.quick_wins:
            quick_wins.append({
                "strategy_id": s.strategy_id,
                "name": s.name,
                "expected_impact": s.expected_impact,
                "implementation_cost": s.implementation_cost,
                "time_to_implement": s.time_to_implement,
            })
        
        long_term = []
        for s in result.long_term_recommendations:
            long_term.append({
                "strategy_id": s.strategy_id,
                "name": s.name,
                "expected_impact": s.expected_impact,
                "implementation_cost": s.implementation_cost,
                "time_to_implement": s.time_to_implement,
            })
        
        return {
            "status": "success",
            "request_id": get_request_id(),
            "timestamp": result.timestamp.isoformat(),
            "location": {
                "x": result.location[0],
                "y": result.location[1],
            },
            "current_noise_profile": result.current_noise_profile,
            "primary_strategies": primary_strategies,
            "secondary_strategies": secondary_strategies,
            "quick_wins": quick_wins,
            "long_term_recommendations": long_term,
            "impact_analysis": result.impact_analysis,
            "confidence_score": result.confidence_score,
        }
        
    except BaseAppException:
        raise
    except Exception as e:
        from src.core.errors import wrap_exception
        raise wrap_exception(e)


@app.post("/api/visualization/heatmap")
@monitor_duration("http_request_duration_seconds", {"endpoint": "/api/visualization/heatmap"})
async def generate_heatmap(request: HeatmapRequest):
    try:
        if len(request.bounds) != 4:
            raise ValidationException(
                error_code=ErrorCode.VALIDATION_FIELD_ERROR,
                message="bounds 必须包含4个值: [min_x, min_y, max_x, max_y]",
                field_errors={"bounds": ["必须包含4个值"]},
            )
        
        bounds = (
            request.bounds[0],
            request.bounds[1],
            request.bounds[2],
            request.bounds[3],
        )
        
        resolution = (request.resolution_x, request.resolution_y)
        
        for data in request.sensor_data:
            if "timestamp" not in data:
                data["timestamp"] = datetime.now()
        
        heatmap_generator = SoundHeatmapGenerator()
        
        heatmap_data = heatmap_generator.generate_heatmap_data(
            sensor_data=request.sensor_data,
            bounds=bounds,
            resolution=resolution,
        )
        
        export_data = heatmap_generator.export_heatmap_json(heatmap_data)
        
        return {
            "status": "success",
            "request_id": get_request_id(),
            "title": request.title,
            "heatmap_data": export_data["heatmap"],
            "sensors": export_data["sensors"],
            "metadata": export_data["metadata"],
            "statistics": export_data["statistics"],
            "show_stress": request.show_stress,
        }
        
    except BaseAppException:
        raise
    except Exception as e:
        from src.core.errors import wrap_exception
        raise wrap_exception(e)


@app.post("/api/integrated/analysis")
@monitor_duration("http_request_duration_seconds", {"endpoint": "/api/integrated/analysis"})
async def integrated_analysis(
    sensor_id: str = Query(default="sensor_001", description="传感器ID"),
    location_x: float = Query(default=0.0, description="经度/X坐标"),
    location_y: float = Query(default=0.0, description="纬度/Y坐标"),
    area_type: str = Query(default="commercial", description="区域类型"),
    prediction_hours: int = Query(default=24, ge=1, le=168, description="预测小时数"),
):
    try:
        data_integrator = DataIntegrator()
        stress_evaluator = StressEvaluator()
        strategy_recommender = StrategyRecommender()
        
        integrated_data = data_integrator.get_integrated_data(
            location=(location_x, location_y),
            area_type=area_type,
        )
        
        current_noise = {
            "db_level": integrated_data.additional_features.get("noise_amplification_factor", 1.0) * 65,
            "noise_type": "traffic",
        }
        
        stress_assessment = stress_evaluator.evaluate(
            noise_type=current_noise["noise_type"],
            db_level=current_noise["db_level"],
        )
        
        recommendation = strategy_recommender.recommend(
            current_noise=current_noise,
            predicted_noise={"db_level": current_noise["db_level"] * 1.05, "trend": "stable"},
            location=(location_x, location_y),
            area_type=area_type,
        )
        
        return {
            "status": "success",
            "request_id": get_request_id(),
            "timestamp": datetime.now().isoformat(),
            "sensor_info": {
                "sensor_id": sensor_id,
                "location": {"x": location_x, "y": location_y},
                "area_type": area_type,
            },
            "environmental_context": {
                "weather": integrated_data.weather.to_dict(),
                "people_flow": integrated_data.people_flow.to_dict(),
                "additional_features": integrated_data.additional_features,
            },
            "stress_assessment": {
                "overall_score": stress_assessment.overall_stress_score,
                "stress_level": stress_assessment.stress_level,
            },
            "recommendations": {
                "primary_strategies_count": len(recommendation.primary_strategies),
                "quick_wins_count": len(recommendation.quick_wins),
                "impact_analysis": recommendation.impact_analysis,
                "confidence": recommendation.confidence_score,
            },
        }
        
    except BaseAppException:
        raise
    except Exception as e:
        from src.core.errors import wrap_exception
        raise wrap_exception(e)


@app.get("/api/stress/trend")
async def get_stress_trend(
    hours: int = Query(default=24, ge=1, le=168, description="时间范围(小时)"),
):
    try:
        stress_evaluator = StressEvaluator()
        
        trend = stress_evaluator.get_stress_trend(hours=hours)
        hourly_avg = stress_evaluator.get_hourly_average(hours=hours)
        
        return {
            "status": "success",
            "request_id": get_request_id(),
            "time_range_hours": hours,
            "trend_analysis": trend,
            "hourly_statistics": hourly_avg,
        }
        
    except BaseAppException:
        raise
    except Exception as e:
        from src.core.errors import wrap_exception
        raise wrap_exception(e)


@app.get("/api/models")
async def list_models():
    try:
        model_manager = ModelManager()
        
        return {
            "status": "success",
            "request_id": get_request_id(),
            "device": model_manager.device,
            "gpu_available": model_manager.gpu_available,
            "models": model_manager.list_models(),
            "stats": model_manager.get_model_stats(),
        }
        
    except Exception as e:
        from src.core.errors import wrap_exception
        raise wrap_exception(e)


try:
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
