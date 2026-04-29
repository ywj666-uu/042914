import os
from typing import List, Dict, Any
from dataclasses import dataclass, field

@dataclass
class AudioConfig:
    sample_rate: int = 22050
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    duration: float = 3.0
    mono: bool = True

@dataclass
class ModelConfig:
    noise_classes: List[str] = field(default_factory=lambda: [
        "traffic", "construction", "crowd", "wind", "rain",
        "bird", "siren", "music", "other"
    ])
    model_save_path: str = "models/"
    prediction_threshold: float = 0.7

@dataclass
class StressConfig:
    stress_factors: Dict[str, float] = field(default_factory=lambda: {
        "traffic": 0.8,
        "construction": 0.95,
        "crowd": 0.7,
        "siren": 0.9,
        "other": 0.5
    })
    baseline_db: float = 55.0
    stress_levels: Dict[str, tuple] = field(default_factory=lambda: {
        "low": (0, 0.3),
        "medium": (0.3, 0.6),
        "high": (0.6, 1.0)
    })

@dataclass
class PredictionConfig:
    prediction_horizon: int = 24
    features_window: int = 7
    weather_features: List[str] = field(default_factory=lambda: [
        "temperature", "humidity", "wind_speed", "precipitation"
    ])

@dataclass
class VisualizationConfig:
    heatmap_resolution: int = 100
    color_map: str = "RdYlGn_r"
    db_range: tuple = (40, 100)

@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    stress: StressConfig = field(default_factory=StressConfig)
    prediction: PredictionConfig = field(default_factory=PredictionConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    
    project_root: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir: str = os.path.join(project_root, "data")
    models_dir: str = os.path.join(project_root, "models")
    output_dir: str = os.path.join(project_root, "output")
    
    def __post_init__(self):
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

config = Config()
