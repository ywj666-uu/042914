"""
配置管理模块 - 使用Pydantic Settings管理环境变量
支持从环境变量、.env文件、配置文件加载配置
"""

import os
from typing import List, Dict, Any, Optional
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AudioSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AUDIO_", case_sensitive=False)
    
    sample_rate: int = Field(default=22050, ge=8000, le=96000, description="音频采样率")
    n_fft: int = Field(default=2048, ge=256, le=8192, description="FFT窗口大小")
    hop_length: int = Field(default=512, ge=64, le=2048, description="帧移大小")
    n_mels: int = Field(default=128, ge=32, le=256, description="梅尔滤波器数量")
    duration: float = Field(default=3.0, ge=0.1, le=30.0, description="音频片段长度(秒)")
    mono: bool = Field(default=True, description="是否单声道")
    max_file_size_mb: int = Field(default=50, ge=1, description="最大音频文件大小(MB)")
    supported_formats: List[str] = Field(
        default_factory=lambda: [".wav", ".mp3", ".flac", ".ogg", ".m4a"]
    )
    
    @field_validator("supported_formats")
    @classmethod
    def normalize_formats(cls, v: List[str]) -> List[str]:
        return [f.lower() if f.startswith(".") else f".{f.lower()}" for f in v]


class ModelSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MODEL_", case_sensitive=False)
    
    noise_classes: List[str] = Field(
        default_factory=lambda: [
            "traffic", "construction", "crowd", "wind", "rain",
            "bird", "siren", "music", "other"
        ],
        description="噪音类型分类"
    )
    models_dir: str = Field(default="models", description="模型存储目录")
    prediction_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    rf_n_estimators: int = Field(default=200, ge=50, le=1000)
    rf_max_depth: int = Field(default=20, ge=3, le=50)
    cnn_input_shape: List[int] = Field(default_factory=lambda: [128, 128, 1])
    use_gpu: bool = Field(default=False, description="是否使用GPU推理")
    gpu_memory_growth: bool = Field(default=True)
    
    @field_validator("models_dir")
    @classmethod
    def resolve_models_dir(cls, v: str) -> str:
        if os.path.isabs(v):
            return v
        project_root = Path(__file__).parent.parent.parent
        return str(project_root / v)
    
    @property
    def rf_model_path(self) -> str:
        return os.path.join(self.models_dir, "noise_classifier_rf.joblib")
    
    @property
    def cnn_model_path(self) -> str:
        return os.path.join(self.models_dir, "noise_classifier_cnn.h5")
    
    @property
    def fingerprint_db_path(self) -> str:
        return os.path.join(self.models_dir, "fingerprint_database.json")
    
    @property
    def predictor_model_path(self) -> str:
        return os.path.join(self.models_dir, "sound_predictor.joblib")


class StressSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STRESS_", case_sensitive=False)
    
    traffic_factor: float = Field(default=0.8, ge=0.0, le=1.0)
    construction_factor: float = Field(default=0.95, ge=0.0, le=1.0)
    crowd_factor: float = Field(default=0.7, ge=0.0, le=1.0)
    siren_factor: float = Field(default=0.9, ge=0.0, le=1.0)
    other_factor: float = Field(default=0.5, ge=0.0, le=1.0)
    baseline_db: float = Field(default=55.0, ge=0.0, le=120.0)
    
    @property
    def stress_factors(self) -> Dict[str, float]:
        return {
            "traffic": self.traffic_factor,
            "construction": self.construction_factor,
            "crowd": self.crowd_factor,
            "siren": self.siren_factor,
            "other": self.other_factor
        }
    
    @property
    def stress_levels(self) -> Dict[str, tuple]:
        return {
            "low": (0, 0.3),
            "medium": (0.3, 0.6),
            "high": (0.6, 1.0)
        }


class PredictionSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PREDICT_", case_sensitive=False)
    
    prediction_horizon: int = Field(default=24, ge=1, le=168)
    features_window: int = Field(default=7, ge=1, le=30)
    gb_n_estimators: int = Field(default=200, ge=50, le=500)
    gb_max_depth: int = Field(default=8, ge=3, le=15)
    learning_rate: float = Field(default=0.05, ge=0.001, le=0.1)
    
    weather_features: List[str] = Field(
        default_factory=lambda: [
            "temperature", "humidity", "wind_speed", "wind_direction",
            "precipitation", "pressure", "cloud_cover", "visibility"
        ]
    )
    flow_features: List[str] = Field(
        default_factory=lambda: [
            "pedestrian_count", "vehicle_count", "congestion_level", "movement_speed"
        ]
    )
    temporal_features: List[str] = Field(
        default_factory=lambda: ["hour", "day_of_week", "is_peak_hour"]
    )


class VisualizationSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VIS_", case_sensitive=False)
    
    heatmap_resolution: int = Field(default=100, ge=50, le=500)
    color_map: str = Field(default="RdYlGn_r")
    db_min: float = Field(default=40.0)
    db_max: float = Field(default=100.0)
    output_dir: str = Field(default="output")
    export_formats: List[str] = Field(default_factory=lambda: ["png", "json", "html"])
    dpi: int = Field(default=150, ge=72, le=300)
    
    @property
    def db_range(self) -> tuple:
        return (self.db_min, self.db_max)


class WeatherAPISettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="WEATHER_", case_sensitive=False)
    
    provider: str = Field(default="openweathermap", description="天气API提供商")
    api_key: Optional[str] = Field(default=None, description="API密钥")
    base_url: str = Field(default="https://api.openweathermap.org/data/2.5")
    cache_ttl_seconds: int = Field(default=300, ge=60, le=3600)
    timeout_seconds: int = Field(default=10, ge=1, le=60)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_delay_seconds: float = Field(default=1.0, ge=0.1, le=10.0)
    
    use_mock: bool = Field(default=True, description="是否使用模拟数据(开发环境)")


class PeopleFlowSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FLOW_", case_sensitive=False)
    
    data_provider: str = Field(default="mock")
    api_endpoint: Optional[str] = Field(default=None)
    api_key: Optional[str] = Field(default=None)
    cache_ttl_seconds: int = Field(default=60, ge=30, le=300)
    update_interval_seconds: int = Field(default=300, ge=60, le=3600)
    
    morning_peak_start: int = Field(default=7)
    morning_peak_end: int = Field(default=9)
    evening_peak_start: int = Field(default=17)
    evening_peak_end: int = Field(default=19)
    
    area_type_factors: Dict[str, float] = Field(
        default_factory=lambda: {
            "commercial": 1.5,
            "residential": 0.8,
            "industrial": 0.6,
            "transport": 2.0,
            "park": 0.7
        }
    )


class TaskQueueSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="QUEUE_", case_sensitive=False)
    
    broker_url: str = Field(default="redis://localhost:6379/0")
    result_backend: str = Field(default="redis://localhost:6379/1")
    task_serializer: str = Field(default="json")
    accept_content: List[str] = Field(default_factory=lambda: ["json"])
    result_serializer: str = Field(default="json")
    timezone: str = Field(default="Asia/Shanghai")
    enable_utc: bool = Field(default=True)
    
    task_acks_late: bool = Field(default=True)
    worker_prefetch_multiplier: int = Field(default=1)
    worker_max_tasks_per_child: int = Field(default=1000)
    
    task_routes: Dict[str, str] = Field(
        default_factory=lambda: {
            "tasks.audio.*": "audio_queue",
            "tasks.prediction.*": "prediction_queue",
            "tasks.visualization.*": "visualization_queue"
        }
    )
    
    task_time_limits: Dict[str, int] = Field(
        default_factory=lambda: {
            "audio_processing": 60,
            "model_inference": 120,
            "heatmap_generation": 300
        }
    )
    
    use_mock: bool = Field(default=True, description="是否使用同步模拟(开发环境)")


class LoggingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LOG_", case_sensitive=False)
    
    level: str = Field(default="INFO")
    format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(request_id)s - %(message)s"
    )
    date_format: str = Field(default="%Y-%m-%d %H:%M:%S")
    
    log_dir: str = Field(default="logs")
    log_file: str = Field(default="app.log")
    error_log_file: str = Field(default="error.log")
    
    max_file_size_mb: int = Field(default=100)
    backup_count: int = Field(default=5)
    
    enable_console: bool = Field(default=True)
    enable_file: bool = Field(default=True)
    
    json_format: bool = Field(default=False, description="是否使用JSON结构化日志")
    include_trace_id: bool = Field(default=True)
    
    @field_validator("level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        upper_v = v.upper()
        if upper_v not in valid_levels:
            raise ValueError(f"Invalid log level: {v}. Valid levels: {valid_levels}")
        return upper_v


class MonitoringSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MONITOR_", case_sensitive=False)
    
    enabled: bool = Field(default=True)
    prometheus_port: int = Field(default=9090)
    metrics_path: str = Field(default="/metrics")
    
    export_model_metrics: bool = Field(default=True)
    export_request_metrics: bool = Field(default=True)
    export_system_metrics: bool = Field(default=True)
    
    prediction_latency_buckets: List[float] = Field(
        default_factory=lambda: [0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
    )
    
    health_check_interval_seconds: int = Field(default=30)


class StreamingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STREAM_", case_sensitive=False)
    
    enabled: bool = Field(default=False)
    broker_type: str = Field(default="kafka", description="kafka 或 rabbitmq")
    
    kafka_bootstrap_servers: List[str] = Field(
        default_factory=lambda: ["localhost:9092"]
    )
    kafka_group_id: str = Field(default="soundscape-consumer-group")
    kafka_auto_offset_reset: str = Field(default="latest")
    kafka_max_poll_records: int = Field(default=100)
    
    rabbitmq_host: str = Field(default="localhost")
    rabbitmq_port: int = Field(default=5672)
    rabbitmq_username: str = Field(default="guest")
    rabbitmq_password: str = Field(default="guest")
    rabbitmq_vhost: str = Field(default="/")
    rabbitmq_heartbeat: int = Field(default=60)
    
    audio_topic: str = Field(default="sensor-audio-data")
    weather_topic: str = Field(default="weather-data")
    people_flow_topic: str = Field(default="people-flow-data")
    prediction_topic: str = Field(default="prediction-results")
    notification_topic: str = Field(default="notifications")
    
    producer_max_request_size: int = Field(default=10485760)
    producer_acks: str = Field(default="all")
    producer_retries: int = Field(default=3)
    producer_linger_ms: int = Field(default=5)
    producer_batch_size: int = Field(default=16384)
    
    consumer_auto_commit: bool = Field(default=True)
    consumer_commit_interval_ms: int = Field(default=5000)
    consumer_session_timeout_ms: int = Field(default=30000)
    
    message_compression: str = Field(default="lz4")
    message_max_bytes: int = Field(default=10485760)
    
    use_mock: bool = Field(default=True, description="是否使用内存模拟(开发环境)")
    mock_buffer_size: int = Field(default=1000)


class EnvironmentAdaptiveSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ADAPTIVE_", case_sensitive=False)
    
    enabled: bool = Field(default=True)
    
    temperature_factor: float = Field(default=0.005)
    humidity_factor: float = Field(default=0.003)
    wind_factor: float = Field(default=0.01)
    precipitation_factor: float = Field(default=0.02)
    
    temp_range_min: float = Field(default=-20.0)
    temp_range_max: float = Field(default=40.0)
    humidity_range_min: float = Field(default=0.0)
    humidity_range_max: float = Field(default=100.0)
    
    base_noise_threshold_db: float = Field(default=55.0)
    
    morning_peak_threshold: float = Field(default=0.15)
    evening_peak_threshold: float = Field(default=0.15)
    night_threshold: float = Field(default=0.20)
    
    congestion_factor: float = Field(default=0.15)
    pedestrian_factor: float = Field(default=0.05)
    vehicle_factor: float = Field(default=0.08)
    
    adaptation_update_interval_seconds: int = Field(default=60)
    historical_data_window_hours: int = Field(default=24)
    
    changchun_specific: Dict[str, float] = Field(
        default_factory=lambda: {
            "winter_temp_factor": 1.5,
            "summer_humidity_factor": 1.3,
            "peak_hour_amplification": 1.2,
            "construction_zone_factor": 1.4
        }
    )


class AdvancedFeaturesSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FEATURES_", case_sensitive=False)
    
    mfcc_n_mfcc: int = Field(default=20)
    mfcc_n_mels: int = Field(default=128)
    mfcc_include_delta: bool = Field(default=True)
    mfcc_include_delta_delta: bool = Field(default=True)
    
    spectral_features: bool = Field(default=True)
    chroma_features: bool = Field(default=True)
    tempo_features: bool = Field(default=True)
    zero_crossing_features: bool = Field(default=True)
    rms_features: bool = Field(default=True)
    spectral_contrast: bool = Field(default=True)
    spectral_flatness: bool = Field(default=True)
    spectral_entropy: bool = Field(default=True)
    
    cnn_feature_extraction: bool = Field(default=True)
    cnn_use_pretrained: bool = Field(default=True)
    cnn_backbone: str = Field(default="mobilenetv2")
    
    hybrid_classifier_enabled: bool = Field(default=True)
    rf_weight: float = Field(default=0.4)
    cnn_weight: float = Field(default=0.6)
    
    augmentation_enabled: bool = Field(default=True)
    augmentation_noise_level: float = Field(default=0.005)
    augmentation_time_stretch_range: List[float] = Field(default_factory=lambda: [0.8, 1.2])
    augmentation_pitch_shift_range: List[int] = Field(default_factory=lambda: [-2, 2])


class ErrorSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ERROR_", case_sensitive=False)
    
    include_traceback: bool = Field(default=True)
    return_detailed_errors: bool = Field(default=True)
    
    retryable_errors: List[str] = Field(
        default_factory=lambda: [
            "AUDIO_READ_ERROR",
            "NETWORK_ERROR",
            "MODEL_LOAD_ERROR",
            "TIMEOUT_ERROR"
        ]
    )
    
    max_retries: int = Field(default=3)
    retry_delay_seconds: float = Field(default=1.0)


class AppSettings(BaseSettings):
    """应用主配置类 - 聚合所有配置模块"""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    app_name: str = Field(default="城市声景生态规划师")
    app_version: str = Field(default="1.0.0")
    environment: str = Field(default="development")
    
    debug: bool = Field(default=True)
    test_mode: bool = Field(default=False)
    
    project_root: str = Field(default_factory=lambda: str(Path(__file__).parent.parent.parent))
    
    data_dir: str = Field(default="data")
    temp_dir: str = Field(default="temp")
    
    audio: AudioSettings = Field(default_factory=AudioSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    stress: StressSettings = Field(default_factory=StressSettings)
    prediction: PredictionSettings = Field(default_factory=PredictionSettings)
    visualization: VisualizationSettings = Field(default_factory=VisualizationSettings)
    weather: WeatherAPISettings = Field(default_factory=WeatherAPISettings)
    people_flow: PeopleFlowSettings = Field(default_factory=PeopleFlowSettings)
    queue: TaskQueueSettings = Field(default_factory=TaskQueueSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    monitoring: MonitoringSettings = Field(default_factory=MonitoringSettings)
    error: ErrorSettings = Field(default_factory=ErrorSettings)
    streaming: StreamingSettings = Field(default_factory=StreamingSettings)
    adaptive: EnvironmentAdaptiveSettings = Field(default_factory=EnvironmentAdaptiveSettings)
    advanced_features: AdvancedFeaturesSettings = Field(default_factory=AdvancedFeaturesSettings)
    
    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"
    
    @property
    def is_development(self) -> bool:
        return self.environment.lower() == "development"
    
    @model_validator(mode="after")
    def initialize_directories(self) -> "AppSettings":
        directories = [
            self.data_dir,
            self.temp_dir,
            self.model.models_dir,
            self.visualization.output_dir,
            self.logging.log_dir,
        ]
        
        for directory in directories:
            if not os.path.isabs(directory):
                directory = os.path.join(self.project_root, directory)
            os.makedirs(directory, exist_ok=True)
        
        return self


@lru_cache
def get_settings() -> AppSettings:
    """获取单例配置实例"""
    return AppSettings()


settings = get_settings()
