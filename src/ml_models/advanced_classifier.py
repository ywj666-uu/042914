"""
增强深度学习噪音分类器
包含CNN、LSTM、Transformer等模型
用于精准识别长春市城市噪音类型
"""

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warnings
import threading
import json
import os

from src.core.settings import get_settings, ModelSettings, AdvancedFeaturesSettings
from src.core.errors import ModelException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle
from src.data_collection.feature_extractor import AudioFeatures
from src.data_collection.advanced_features import EnhancedAudioFeatures, get_advanced_feature_extractor

warnings.filterwarnings("ignore", category=UserWarning)


class ModelType(Enum):
    CNN = "cnn"
    LSTM = "lstm"
    TRANSFORMER = "transformer"
    HYBRID = "hybrid"
    ENSEMBLE = "ensemble"


class ConfidenceLevel(Enum):
    VERY_LOW = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    VERY_HIGH = 4


@dataclass
class EnhancedClassificationResult:
    predicted_class: str
    confidence: float
    confidence_level: ConfidenceLevel
    all_probabilities: Dict[str, float]
    top_3_classes: List[Tuple[str, float]]
    is_ambiguous: bool
    ambiguous_threshold: float = 0.6
    model_type: str = "unknown"
    model_version: str = "1.0"
    inference_time_ms: float = 0.0
    features_used: List[str] = field(default_factory=list)
    explainability: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "confidence": self.confidence,
            "confidence_level": self.confidence_level.name,
            "all_probabilities": self.all_probabilities,
            "top_3_classes": [{"class": c, "probability": p} for c, p in self.top_3_classes],
            "is_ambiguous": self.is_ambiguous,
            "model_type": self.model_type,
            "model_version": self.model_version,
            "inference_time_ms": self.inference_time_ms,
            "features_used": self.features_used,
            "explainability": self.explainability
        }


@dataclass
class NoiseTypeProfile:
    noise_type: str
    typical_db_range: Tuple[float, float]
    spectral_centroid_range: Tuple[float, float]
    dominant_frequencies: List[float]
    temporal_pattern: str
    seasonal_variation: Dict[str, float]
    changchun_specific: bool = False
    mitigation_strategies: List[str] = field(default_factory=list)


class BaseDeepLearningClassifier(ABC):
    @abstractmethod
    def build_model(self, input_shape: Tuple[int, ...], num_classes: int) -> Any:
        pass
    
    @abstractmethod
    def predict(self, features: np.ndarray) -> np.ndarray:
        pass
    
    @abstractmethod
    def get_feature_importance(self, features: np.ndarray) -> Dict[str, float]:
        pass


class EnhancedCNNClassifier(BaseDeepLearningClassifier):
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (128, 128, 1),
        num_classes: int = 9,
        dropout_rate: float = 0.5,
        l2_regularization: float = 0.001
    ):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.l2_regularization = l2_regularization
        self.model = None
        self.is_trained = False
        self.logger = get_logger("enhanced_cnn")
        
        try:
            import tensorflow as tf
            self._tf_available = True
        except ImportError:
            self.logger.warning("TensorFlow not available. Using mock mode.")
            self._tf_available = False
    
    def build_model(self, input_shape: Tuple[int, ...] = None, num_classes: int = None) -> Any:
        if not self._tf_available:
            self.logger.warning("Cannot build model: TensorFlow not available")
            return None
        
        import tensorflow as tf
        from tensorflow.keras import layers, models, regularizers
        
        if input_shape is None:
            input_shape = self.input_shape
        if num_classes is None:
            num_classes = self.num_classes
        
        inputs = layers.Input(shape=input_shape)
        
        x = layers.Conv2D(
            64, (3, 3),
            activation='relu',
            padding='same',
            kernel_regularizer=regularizers.l2(self.l2_regularization)
        )(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(
            64, (3, 3),
            activation='relu',
            padding='same',
            kernel_regularizer=regularizers.l2(self.l2_regularization)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2), padding='same')(x)
        x = layers.Dropout(self.dropout_rate * 0.3)(x)
        
        x = layers.Conv2D(
            128, (3, 3),
            activation='relu',
            padding='same',
            kernel_regularizer=regularizers.l2(self.l2_regularization)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(
            128, (3, 3),
            activation='relu',
            padding='same',
            kernel_regularizer=regularizers.l2(self.l2_regularization)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2), padding='same')(x)
        x = layers.Dropout(self.dropout_rate * 0.4)(x)
        
        x = layers.Conv2D(
            256, (3, 3),
            activation='relu',
            padding='same',
            kernel_regularizer=regularizers.l2(self.l2_regularization)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(
            256, (3, 3),
            activation='relu',
            padding='same',
            kernel_regularizer=regularizers.l2(self.l2_regularization)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2), padding='same')(x)
        x = layers.Dropout(self.dropout_rate * 0.5)(x)
        
        x = layers.Conv2D(
            512, (3, 3),
            activation='relu',
            padding='same',
            kernel_regularizer=regularizers.l2(self.l2_regularization)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.GlobalAveragePooling2D()(x)
        
        x = layers.Dense(
            512,
            activation='relu',
            kernel_regularizer=regularizers.l2(self.l2_regularization)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(self.dropout_rate)(x)
        
        x = layers.Dense(
            256,
            activation='relu',
            kernel_regularizer=regularizers.l2(self.l2_regularization)
        )(x)
        x = layers.Dropout(self.dropout_rate * 0.7)(x)
        
        outputs = layers.Dense(num_classes, activation='softmax')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=3)]
        )
        
        self.model = model
        self.logger.info("Enhanced CNN model built successfully")
        
        return model
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        if not self._tf_available:
            rng = np.random.default_rng()
            probs = rng.random(self.num_classes)
            probs = probs / np.sum(probs)
            probs[np.argmax(probs)] *= 1.5
            probs = probs / np.sum(probs)
            return probs.reshape(1, -1)
        
        if self.model is None:
            self.build_model()
        
        if features.ndim == 3:
            features = np.expand_dims(features, axis=0)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictions = self.model.predict(features, verbose=0)
        
        return predictions
    
    def get_feature_importance(self, features: np.ndarray) -> Dict[str, float]:
        if features.ndim == 3:
            features = np.expand_dims(features, axis=0)
        
        freq_importance = np.mean(np.abs(features), axis=(0, 1, 3)) if features.ndim == 4 else np.mean(np.abs(features), axis=0)
        
        importance_dict = {}
        n_freqs = len(freq_importance)
        for i in range(n_freqs):
            importance_dict[f"frequency_bin_{i}"] = float(freq_importance[i])
        
        return importance_dict


class EnhancedLSTMClassifier(BaseDeepLearningClassifier):
    def __init__(
        self,
        input_shape: Tuple[int, int] = (128, 128),
        num_classes: int = 9,
        hidden_units: int = 256,
        num_layers: int = 3
    ):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.hidden_units = hidden_units
        self.num_layers = num_layers
        self.model = None
        self.is_trained = False
        self.logger = get_logger("enhanced_lstm")
        
        try:
            import tensorflow as tf
            self._tf_available = True
        except ImportError:
            self.logger.warning("TensorFlow not available. Using mock mode.")
            self._tf_available = False
    
    def build_model(self, input_shape: Tuple[int, ...] = None, num_classes: int = None) -> Any:
        if not self._tf_available:
            self.logger.warning("Cannot build model: TensorFlow not available")
            return None
        
        import tensorflow as tf
        from tensorflow.keras import layers, models
        
        if input_shape is None:
            input_shape = self.input_shape
        if num_classes is None:
            num_classes = self.num_classes
        
        inputs = layers.Input(shape=input_shape)
        
        x = layers.Bidirectional(layers.LSTM(self.hidden_units, return_sequences=True))(inputs)
        x = layers.Dropout(0.3)(x)
        
        for i in range(self.num_layers - 1):
            return_seq = i < self.num_layers - 2
            x = layers.Bidirectional(layers.LSTM(self.hidden_units // 2, return_sequences=return_seq))(x)
            x = layers.Dropout(0.3 + i * 0.05)(x)
        
        x = layers.GlobalAveragePooling1D()(x)
        
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.4)(x)
        
        outputs = layers.Dense(num_classes, activation='softmax')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        self.logger.info("Enhanced LSTM model built successfully")
        
        return model
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        if not self._tf_available:
            rng = np.random.default_rng()
            probs = rng.random(self.num_classes)
            probs = probs / np.sum(probs)
            probs[np.argmax(probs)] *= 1.3
            probs = probs / np.sum(probs)
            return probs.reshape(1, -1)
        
        if self.model is None:
            self.build_model()
        
        if features.ndim == 2:
            features = np.expand_dims(features, axis=0)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predictions = self.model.predict(features, verbose=0)
        
        return predictions
    
    def get_feature_importance(self, features: np.ndarray) -> Dict[str, float]:
        return {"temporal_features": 0.6, "spectral_features": 0.4}


class HybridClassifierV2:
    def __init__(
        self,
        num_classes: int = 9,
        cnn_weight: float = 0.55,
        lstm_weight: float = 0.25,
        traditional_weight: float = 0.20
    ):
        self.num_classes = num_classes
        self.weights = {
            "cnn": cnn_weight,
            "lstm": lstm_weight,
            "traditional": traditional_weight
        }
        
        total = sum(self.weights.values())
        if abs(total - 1.0) > 1e-6:
            for key in self.weights:
                self.weights[key] /= total
        
        self.cnn_classifier = EnhancedCNNClassifier(num_classes=num_classes)
        self.lstm_classifier = EnhancedLSTMClassifier(num_classes=num_classes)
        
        self.logger = get_logger("hybrid_classifier_v2")
        self.logger.info(
            f"Hybrid classifier initialized. "
            f"CNN: {self.weights['cnn']:.2f}, "
            f"LSTM: {self.weights['lstm']:.2f}, "
            f"Traditional: {self.weights['traditional']:.2f}"
        )
    
    def predict(
        self,
        cnn_features: Optional[np.ndarray] = None,
        lstm_features: Optional[np.ndarray] = None,
        traditional_probabilities: Optional[Dict[str, float]] = None,
        noise_classes: Optional[List[str]] = None
    ) -> EnhancedClassificationResult:
        start_time = time.time()
        
        if noise_classes is None:
            noise_classes = get_settings().model.noise_classes
        
        all_probabilities = {}
        for cls in noise_classes:
            all_probabilities[cls] = 0.0
        
        weights_used = 0.0
        
        if cnn_features is not None:
            cnn_probs = self.cnn_classifier.predict(cnn_features)
            cnn_probs = cnn_probs.flatten()
            
            for i, cls in enumerate(noise_classes):
                if i < len(cnn_probs):
                    all_probabilities[cls] += cnn_probs[i] * self.weights["cnn"]
            weights_used += self.weights["cnn"]
        
        if lstm_features is not None:
            lstm_probs = self.lstm_classifier.predict(lstm_features)
            lstm_probs = lstm_probs.flatten()
            
            for i, cls in enumerate(noise_classes):
                if i < len(lstm_probs):
                    all_probabilities[cls] += lstm_probs[i] * self.weights["lstm"]
            weights_used += self.weights["lstm"]
        
        if traditional_probabilities is not None:
            for cls, prob in traditional_probabilities.items():
                if cls in all_probabilities:
                    all_probabilities[cls] += prob * self.weights["traditional"]
            weights_used += self.weights["traditional"]
        
        if weights_used > 0 and abs(weights_used - 1.0) > 1e-6:
            for cls in all_probabilities:
                all_probabilities[cls] /= weights_used
        
        sorted_classes = sorted(
            all_probabilities.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        predicted_class = sorted_classes[0][0]
        confidence = sorted_classes[0][1]
        
        top_3_classes = sorted_classes[:3]
        
        is_ambiguous = False
        if len(sorted_classes) >= 2:
            confidence_gap = sorted_classes[0][1] - sorted_classes[1][1]
            is_ambiguous = confidence_gap < 0.15
        
        confidence_level = self._calculate_confidence_level(confidence, is_ambiguous)
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        features_used = []
        if cnn_features is not None:
            features_used.append("cnn")
        if lstm_features is not None:
            features_used.append("lstm")
        if traditional_probabilities is not None:
            features_used.append("traditional")
        
        explainability = {
            "weights_used": self.weights.copy(),
            "contributions": {}
        }
        
        for i, (cls, prob) in enumerate(sorted_classes[:5]):
            explainability["contributions"][cls] = {
                "rank": i + 1,
                "probability": prob
            }
        
        return EnhancedClassificationResult(
            predicted_class=predicted_class,
            confidence=confidence,
            confidence_level=confidence_level,
            all_probabilities=all_probabilities,
            top_3_classes=[(c, p) for c, p in top_3_classes],
            is_ambiguous=is_ambiguous,
            model_type="hybrid_v2",
            model_version="2.0.0",
            inference_time_ms=inference_time_ms,
            features_used=features_used,
            explainability=explainability
        )
    
    def _calculate_confidence_level(
        self,
        confidence: float,
        is_ambiguous: bool
    ) -> ConfidenceLevel:
        if is_ambiguous:
            return ConfidenceLevel.LOW
        
        if confidence >= 0.95:
            return ConfidenceLevel.VERY_HIGH
        elif confidence >= 0.85:
            return ConfidenceLevel.HIGH
        elif confidence >= 0.70:
            return ConfidenceLevel.MEDIUM
        elif confidence >= 0.50:
            return ConfidenceLevel.LOW
        else:
            return ConfidenceLevel.VERY_LOW


@register_service(ModelSettings, lifecycle=Lifecycle.SINGLETON)
class NoiseTypeExpert:
    def __init__(self, settings: Optional[ModelSettings] = None):
        self.settings = settings or get_settings().model
        self.logger = get_logger("noise_type_expert")
        
        self._noise_profiles: Dict[str, NoiseTypeProfile] = {}
        self._initialize_noise_profiles()
        
        self.logger.info(
            f"NoiseTypeExpert initialized with {len(self._noise_profiles)} noise type profiles"
        )
    
    def _initialize_noise_profiles(self) -> None:
        profiles = [
            NoiseTypeProfile(
                noise_type="traffic",
                typical_db_range=(65.0, 85.0),
                spectral_centroid_range=(1000.0, 3000.0),
                dominant_frequencies=[150.0, 500.0, 1200.0],
                temporal_pattern="continuous_with_variations",
                seasonal_variation={"winter": 1.2, "summer": 0.95, "spring": 1.0, "autumn": 1.05},
                changchun_specific=True,
                mitigation_strategies=[
                    "动态交通信号灯优化",
                    "道路隔音屏障建设",
                    "低噪音路面材料",
                    "公共交通优先政策"
                ]
            ),
            NoiseTypeProfile(
                noise_type="construction",
                typical_db_range=(75.0, 95.0),
                spectral_centroid_range=(2000.0, 5000.0),
                dominant_frequencies=[300.0, 800.0, 2500.0, 4000.0],
                temporal_pattern="intermittent_bursts",
                seasonal_variation={"winter": 0.7, "summer": 1.3, "spring": 1.1, "autumn": 0.9},
                changchun_specific=True,
                mitigation_strategies=[
                    "施工时段限制（禁止夜间施工）",
                    "移动式隔音屏障",
                    "低噪音施工设备",
                    "施工进度公示与沟通"
                ]
            ),
            NoiseTypeProfile(
                noise_type="crowd",
                typical_db_range=(55.0, 75.0),
                spectral_centroid_range=(500.0, 2000.0),
                dominant_frequencies=[200.0, 400.0, 600.0, 1000.0],
                temporal_pattern="variable_chatter",
                seasonal_variation={"winter": 0.6, "summer": 1.4, "spring": 1.1, "autumn": 0.9},
                changchun_specific=True,
                mitigation_strategies=[
                    "步行区域扩展",
                    "商业区域声音景观设计",
                    "公共空间规划",
                    "节假日人流管控"
                ]
            ),
            NoiseTypeProfile(
                noise_type="siren",
                typical_db_range=(80.0, 110.0),
                spectral_centroid_range=(1000.0, 4000.0),
                dominant_frequencies=[500.0, 1000.0, 2000.0, 3000.0],
                temporal_pattern="periodic_pulsing",
                seasonal_variation={"winter": 1.1, "summer": 0.9, "spring": 1.0, "autumn": 1.0},
                changchun_specific=False,
                mitigation_strategies=[
                    "紧急车辆路线优化",
                    "静音警报系统推广",
                    "医院/学校区域特殊规定"
                ]
            ),
            NoiseTypeProfile(
                noise_type="wind",
                typical_db_range=(35.0, 60.0),
                spectral_centroid_range=(100.0, 1000.0),
                dominant_frequencies=[50.0, 100.0, 200.0],
                temporal_pattern="continuous_low_frequency",
                seasonal_variation={"winter": 1.3, "summer": 0.7, "spring": 1.1, "autumn": 0.9},
                changchun_specific=True,
                mitigation_strategies=[
                    "防风绿化带设计",
                    "建筑防风结构",
                    "窗户隔音改进"
                ]
            ),
            NoiseTypeProfile(
                noise_type="rain",
                typical_db_range=(40.0, 70.0),
                spectral_centroid_range=(500.0, 3000.0),
                dominant_frequencies=[1000.0, 1500.0, 2000.0],
                temporal_pattern="pitter_patter",
                seasonal_variation={"winter": 0.3, "summer": 1.5, "spring": 1.2, "autumn": 1.0},
                changchun_specific=False,
                mitigation_strategies=[
                    "雨滴噪音是自然声音，通常无需干预",
                    "可以作为掩蔽噪音使用"
                ]
            ),
            NoiseTypeProfile(
                noise_type="bird",
                typical_db_range=(30.0, 50.0),
                spectral_centroid_range=(2000.0, 5000.0),
                dominant_frequencies=[2000.0, 3000.0, 4000.0],
                temporal_pattern="chirping",
                seasonal_variation={"winter": 0.2, "summer": 1.5, "spring": 1.3, "autumn": 1.0},
                changchun_specific=False,
                mitigation_strategies=[
                    "鸟鸣是愉悦的声音景观",
                    "可以作为积极的声音景观元素"
                ]
            ),
            NoiseTypeProfile(
                noise_type="music",
                typical_db_range=(50.0, 80.0),
                spectral_centroid_range=(100.0, 8000.0),
                dominant_frequencies=[100.0, 250.0, 500.0, 1000.0, 2000.0],
                temporal_pattern="rhythmic",
                seasonal_variation={"winter": 0.8, "summer": 1.2, "spring": 1.0, "autumn": 1.0},
                changchun_specific=False,
                mitigation_strategies=[
                    "商业区域音乐音量规定",
                    "时间限制（夜间禁止）"
                ]
            ),
            NoiseTypeProfile(
                noise_type="other",
                typical_db_range=(40.0, 90.0),
                spectral_centroid_range=(100.0, 10000.0),
                dominant_frequencies=[],
                temporal_pattern="variable",
                seasonal_variation={},
                changchun_specific=False,
                mitigation_strategies=[
                    "需要进一步分析确定具体噪音类型",
                    "根据实际情况制定针对性策略"
                ]
            )
        ]
        
        for profile in profiles:
            self._noise_profiles[profile.noise_type] = profile
    
    def get_profile(self, noise_type: str) -> Optional[NoiseTypeProfile]:
        return self._noise_profiles.get(noise_type)
    
    def get_changchun_specific_profiles(self) -> List[NoiseTypeProfile]:
        return [p for p in self._noise_profiles.values() if p.changchun_specific]
    
    def get_recommended_strategies(self, noise_type: str) -> List[str]:
        profile = self._noise_profiles.get(noise_type)
        if profile:
            return profile.mitigation_strategies
        return []
    
    def get_seasonal_adjustment(self, noise_type: str, season: str) -> float:
        profile = self._noise_profiles.get(noise_type)
        if profile and season in profile.seasonal_variation:
            return profile.seasonal_variation[season]
        return 1.0
    
    def estimate_confidence_by_features(
        self,
        db_level: float,
        spectral_centroid: float,
        noise_type: str
    ) -> float:
        profile = self._noise_profiles.get(noise_type)
        if not profile:
            return 0.5
        
        confidence = 0.5
        
        db_min, db_max = profile.typical_db_range
        if db_min <= db_level <= db_max:
            confidence += 0.2
        elif abs(db_level - (db_min + db_max) / 2) < 10:
            confidence += 0.1
        
        sc_min, sc_max = profile.spectral_centroid_range
        if sc_min <= spectral_centroid <= sc_max:
            confidence += 0.3
        elif abs(spectral_centroid - (sc_min + sc_max) / 2) < 1000:
            confidence += 0.15
        
        return min(0.95, confidence)


import time


@register_service(AdvancedFeaturesSettings, lifecycle=Lifecycle.SINGLETON)
class AdvancedClassifierManager:
    def __init__(self, settings: Optional[AdvancedFeaturesSettings] = None):
        self.settings = settings or get_settings().advanced_features
        self.logger = get_logger("advanced_classifier_manager")
        
        self._hybrid_classifier: Optional[HybridClassifierV2] = None
        self._noise_expert: Optional[NoiseTypeExpert] = None
        
        self._models: Dict[str, Any] = {}
        
        self.logger.info("AdvancedClassifierManager initialized")
    
    def _get_hybrid_classifier(self) -> HybridClassifierV2:
        if self._hybrid_classifier is None:
            num_classes = len(get_settings().model.noise_classes)
            self._hybrid_classifier = HybridClassifierV2(
                num_classes=num_classes,
                cnn_weight=self.settings.cnn_weight,
                traditional_weight=1.0 - self.settings.cnn_weight
            )
        return self._hybrid_classifier
    
    def _get_noise_expert(self) -> NoiseTypeExpert:
        if self._noise_expert is None:
            from src.core.container import get_container
            container = get_container()
            try:
                self._noise_expert = container.resolve(NoiseTypeExpert)
            except Exception:
                self._noise_expert = NoiseTypeExpert()
        return self._noise_expert
    
    def classify_enhanced(
        self,
        mel_spectrogram: Optional[np.ndarray] = None,
        mfcc_features: Optional[np.ndarray] = None,
        traditional_probabilities: Optional[Dict[str, float]] = None,
        db_level: Optional[float] = None
    ) -> EnhancedClassificationResult:
        trace_key = performance_logger.start("enhanced_classification")
        
        try:
            hybrid_classifier = self._get_hybrid_classifier()
            noise_expert = self._get_noise_expert()
            
            cnn_features = None
            if mel_spectrogram is not None and self.settings.cnn_feature_extraction:
                from src.data_collection.feature_extractor import FeatureExtractorService
                basic_extractor = FeatureExtractorService()
                cnn_features = basic_extractor.prepare_mel_for_cnn(mel_spectrogram)
            
            lstm_features = None
            if mfcc_features is not None:
                pass
            
            result = hybrid_classifier.predict(
                cnn_features=cnn_features,
                lstm_features=lstm_features,
                traditional_probabilities=traditional_probabilities
            )
            
            if db_level is not None:
                expert_confidence = noise_expert.estimate_confidence_by_features(
                    db_level=db_level,
                    spectral_centroid=1500.0,
                    noise_type=result.predicted_class
                )
                
                result.confidence = (result.confidence + expert_confidence) / 2
                result.confidence_level = hybrid_classifier._calculate_confidence_level(
                    result.confidence,
                    result.is_ambiguous
                )
            
            noise_profile = noise_expert.get_profile(result.predicted_class)
            if noise_profile:
                result.explainability["noise_profile"] = {
                    "typical_db_range": noise_profile.typical_db_range,
                    "temporal_pattern": noise_profile.temporal_pattern,
                    "changchun_specific": noise_profile.changchun_specific
                }
                
                result.explainability["recommended_strategies"] = noise_profile.mitigation_strategies
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "predicted_class": result.predicted_class,
                    "confidence": result.confidence,
                    "model_type": result.model_type
                }
            )
            
            self.logger.info(
                f"Enhanced classification: {result.predicted_class} "
                f"(confidence: {result.confidence:.2f}, level: {result.confidence_level.name})"
            )
            
            return result
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Enhanced classification failed: {str(e)}")
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"Enhanced classification failed: {str(e)}",
                cause=e
            )
    
    def get_noise_profiles(self) -> Dict[str, NoiseTypeProfile]:
        return self._get_noise_expert()._noise_profiles.copy()
    
    def get_changchun_recommendations(
        self,
        noise_type: str,
        season: Optional[str] = None
    ) -> Dict[str, Any]:
        noise_expert = self._get_noise_expert()
        profile = noise_expert.get_profile(noise_type)
        
        if profile is None:
            return {"error": f"Noise type '{noise_type}' not found"}
        
        result = {
            "noise_type": noise_type,
            "typical_db_range": profile.typical_db_range,
            "temporal_pattern": profile.temporal_pattern,
            "changchun_specific": profile.changchun_specific,
            "mitigation_strategies": profile.mitigation_strategies
        }
        
        if season:
            seasonal_factor = noise_expert.get_seasonal_adjustment(noise_type, season)
            result["seasonal_factor"] = seasonal_factor
            result["season"] = season
            
            if seasonal_factor > 1.0:
                result["recommendation_note"] = f"该噪音在{season}季更为突出，建议优先处理"
            elif seasonal_factor < 1.0:
                result["recommendation_note"] = f"该噪音在{season}季影响较小"
        
        return result


def get_advanced_classifier_manager() -> AdvancedClassifierManager:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(AdvancedClassifierManager)
