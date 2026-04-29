"""
增强音频特征提取模块
包含增强的MFCC、深度学习特征提取
用于精准识别城市噪音类型
"""

import numpy as np
import librosa
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, Union
import random
import threading

from src.core.settings import get_settings, AdvancedFeaturesSettings
from src.core.errors import DataException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle
from src.data_collection.feature_extractor import AudioFeatures, FeatureExtractorService, FeatureStatistics

warnings.filterwarnings("ignore", category=UserWarning, module="librosa")

T = TypeVar('T')


class FeatureType(Enum):
    MFCC = "mfcc"
    MEL_SPECTROGRAM = "mel_spectrogram"
    SPECTRAL = "spectral"
    CHROMA = "chroma"
    TEMPORAL = "temporal"
    RHYTHM = "rhythm"
    PERCEPTUAL = "perceptual"
    CNN = "cnn"


@dataclass
class EnhancedAudioFeatures(AudioFeatures):
    spectral_flatness: np.ndarray = field(default_factory=lambda: np.array([]))
    spectral_entropy: np.ndarray = field(default_factory=lambda: np.array([]))
    spectral_rolloff_95: np.ndarray = field(default_factory=lambda: np.array([]))
    spectral_centroid_variance: float = 0.0
    mfcc_derivative_3rd: np.ndarray = field(default_factory=lambda: np.array([]))
    chroma_cqt: np.ndarray = field(default_factory=lambda: np.array([]))
    chroma_cens: np.ndarray = field(default_factory=lambda: np.array([]))
    tonnetz: np.ndarray = field(default_factory=lambda: np.array([]))
    tempogram: np.ndarray = field(default_factory=lambda: np.array([]))
    onset_strength: np.ndarray = field(default_factory=lambda: np.array([]))
    onset_times: np.ndarray = field(default_factory=lambda: np.array([]))
    harmonic_component: np.ndarray = field(default_factory=lambda: np.array([]))
    percussive_component: np.ndarray = field(default_factory=lambda: np.array([]))
    zero_crossing_rate_variance: float = 0.0
    rms_variance: float = 0.0
    perceptual_loudness: float = 0.0
    crest_factor: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({
            "has_spectral_flatness": len(self.spectral_flatness) > 0,
            "has_spectral_entropy": len(self.spectral_entropy) > 0,
            "has_chroma_cqt": len(self.chroma_cqt) > 0,
            "has_tonnetz": len(self.tonnetz) > 0,
            "has_tempogram": len(self.tempogram) > 0,
            "perceptual_loudness_db": self.perceptual_loudness,
            "crest_factor": self.crest_factor,
            "onset_count": len(self.onset_times) if self.onset_times is not None else 0
        })
        return base


@dataclass
class FeatureAugmentationConfig:
    enable_noise_injection: bool = True
    noise_level: float = 0.005
    enable_time_stretch: bool = True
    time_stretch_range: Tuple[float, float] = (0.8, 1.2)
    enable_pitch_shift: bool = True
    pitch_shift_range: Tuple[int, int] = (-2, 2)
    enable_time_masking: bool = True
    time_mask_ratio: float = 0.1
    enable_freq_masking: bool = True
    freq_mask_ratio: float = 0.1


class BaseAugmentor(ABC):
    @abstractmethod
    def augment(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        pass
    
    @abstractmethod
    def augment_features(self, features: np.ndarray) -> np.ndarray:
        pass


class NoiseInjectionAugmentor(BaseAugmentor):
    def __init__(self, noise_level: float = 0.005):
        self.noise_level = noise_level
    
    def augment(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        noise = np.random.normal(0, self.noise_level, len(signal))
        return signal + noise
    
    def augment_features(self, features: np.ndarray) -> np.ndarray:
        noise = np.random.normal(0, 0.01, features.shape)
        return features + noise


class TimeStretchAugmentor(BaseAugmentor):
    def __init__(self, stretch_range: Tuple[float, float] = (0.8, 1.2)):
        self.stretch_range = stretch_range
    
    def augment(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        rate = np.random.uniform(self.stretch_range[0], self.stretch_range[1])
        return librosa.effects.time_stretch(signal, rate=rate)
    
    def augment_features(self, features: np.ndarray) -> np.ndarray:
        if features.ndim == 1:
            return features
        
        n_frames = features.shape[1] if features.ndim > 1 else len(features)
        target_frames = int(n_frames * np.random.uniform(0.8, 1.2))
        
        import cv2
        resized = cv2.resize(features, (target_frames, features.shape[0]))
        return resized


class PitchShiftAugmentor(BaseAugmentor):
    def __init__(self, shift_range: Tuple[int, int] = (-2, 2)):
        self.shift_range = shift_range
    
    def augment(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        n_steps = np.random.randint(self.shift_range[0], self.shift_range[1] + 1)
        if n_steps == 0:
            return signal
        return librosa.effects.pitch_shift(signal, sr=sample_rate, n_steps=n_steps)
    
    def augment_features(self, features: np.ndarray) -> np.ndarray:
        return features


class SpecAugmentor(BaseAugmentor):
    def __init__(
        self,
        time_mask_ratio: float = 0.1, 
        freq_mask_ratio: float = 0.1):
        self.time_mask_ratio = time_mask_ratio
        self.freq_mask_ratio = freq_mask_ratio
    
    def augment(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        return signal
    
    def augment_features(self, features: np.ndarray) -> np.ndarray:
        if features.ndim < 2:
            return features
        
        augmented = features.copy()
        
        n_freq, n_time = augmented.shape
        
        if self.time_mask_ratio > 0:
            mask_size = int(n_time * self.time_mask_ratio)
            if mask_size > 0:
                start = np.random.randint(0, n_time - mask_size)
                augmented[:, start:start + mask_size] = 0
        
        if self.freq_mask_ratio > 0:
            mask_size = int(n_freq * self.freq_mask_ratio)
            if mask_size > 0:
                start = np.random.randint(0, n_freq - mask_size)
                augmented[start:start + mask_size, :] = 0
        
        return augmented


@register_service(AdvancedFeaturesSettings, lifecycle=Lifecycle.SINGLETON)
class AdvancedFeatureExtractor:
    def __init__(self, settings: Optional[AdvancedFeaturesSettings] = None):
        self.settings = settings or get_settings().advanced_features
        self.logger = get_logger("advanced_features")
        
        self._basic_extractor: Optional[FeatureExtractorService] = None
        
        self._augmentors: Dict[str, BaseAugmentor] = {}
        self._initialize_augmentors()
        
        self._cnn_feature_extractor: Optional[Any] = None
        self._cnn_loaded = False
        
        self.logger.info(
            f"AdvancedFeatureExtractor initialized. "
            f"MFCC: {self.settings.mfcc_n_mfcc} coefficients, "
            f"CNN features: {'enabled' if self.settings.cnn_feature_extraction else 'disabled'}, "
            f"Hybrid classifier: {'enabled' if self.settings.hybrid_classifier_enabled else 'disabled'}"
        )
    
    def _initialize_augmentors(self) -> None:
        if self.settings.augmentation_enabled:
            self._augmentors = {
                "noise": NoiseInjectionAugmentor(
                    noise_level=self.settings.augmentation_noise_level
                ),
                "time_stretch": TimeStretchAugmentor(
                    stretch_range=tuple(self.settings.augmentation_time_stretch_range)
                ),
                "pitch_shift": PitchShiftAugmentor(
                    shift_range=tuple(self.settings.augmentation_pitch_shift_range)
                ),
                "spec_augment": SpecAugmentor(
                    time_mask_ratio=0.1,
                    freq_mask_ratio=0.1
                )
            }
            self.logger.info(f"Initialized {len(self._augmentors)} data augmentors")
    
    def _get_basic_extractor(self) -> FeatureExtractorService:
        if self._basic_extractor is None:
            from src.core.container import get_container
            container = get_container()
            try:
                self._basic_extractor = container.resolve(FeatureExtractorService)
            except Exception:
                self._basic_extractor = FeatureExtractorService()
        return self._basic_extractor
    
    def extract_enhanced_features(
        self,
        signal: np.ndarray,
        sample_rate: Optional[int] = None,
        include_cnn_features: bool = False
    ) -> EnhancedAudioFeatures:
        trace_key = performance_logger.start("enhanced_feature_extraction")
        
        try:
            if sample_rate is None:
                sample_rate = get_settings().audio.sample_rate
            
            basic_extractor = self._get_basic_extractor()
            basic_features = basic_extractor.extract_features(signal, sample_rate)
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                spectral_flatness = self._extract_spectral_flatness(signal, sample_rate)
                spectral_entropy = self._extract_spectral_entropy(signal, sample_rate)
                spectral_rolloff_95 = self._extract_spectral_rolloff(signal, sample_rate, roll_percent=0.95)
                
                spectral_centroid_var = float(np.var(basic_features.spectral_centroid))
                
                mfcc_derivative_3rd = np.array([])
                if self.settings.mfcc_include_delta and self.settings.mfcc_include_delta_delta:
                    mfcc_derivative_3rd = librosa.feature.delta(basic_features.mfcc, order=3)
                
                chroma_cqt = np.array([])
                if self.settings.chroma_features:
                    try:
                        chroma_cqt = librosa.feature.chroma_cqt(
                            y=signal,
                            sr=sample_rate,
                            n_chroma=12
                        )
                    except Exception:
                        pass
                
                chroma_cens = np.array([])
                if self.settings.chroma_features:
                    try:
                        chroma_cens = librosa.feature.chroma_cens(
                            y=signal,
                            sr=sample_rate
                        )
                    except Exception:
                        pass
                
                tonnetz = np.array([])
                if self.settings.chroma_features:
                    try:
                        harmonic = librosa.effects.harmonic(signal)
                        tonnetz = librosa.feature.tonnetz(
                            y=harmonic,
                            sr=sample_rate
                        )
                    except Exception:
                        pass
                
                tempogram = np.array([])
                if self.settings.tempo_features:
                    try:
                        tempogram = librosa.feature.tempogram(
                            y=signal,
                            sr=sample_rate
                        )
                    except Exception:
                        pass
                
                onset_strength = librosa.onset.onset_strength(
                    y=signal,
                    sr=sample_rate
                )
                onset_times = librosa.onset.onset_detect(
                    y=signal,
                    sr=sample_rate,
                    backtrack=True
                )
                
                try:
                    harmonic_component, percussive_component = librosa.effects.hpss(signal)
                except Exception:
                    harmonic_component = signal
                    percussive_component = np.zeros_like(signal)
                
                zcr_var = float(np.var(basic_features.zero_crossing_rate))
                rms_var = float(np.var(basic_features.rms))
                
                perceptual_loudness = self._calculate_perceptual_loudness(signal, sample_rate)
                crest_factor = self._calculate_crest_factor(signal)
            
            enhanced = EnhancedAudioFeatures(
                mel_spectrogram=basic_features.mel_spectrogram,
                mfcc=basic_features.mfcc,
                mfcc_delta=basic_features.mfcc_delta,
                mfcc_delta2=basic_features.mfcc_delta2,
                spectral_centroid=basic_features.spectral_centroid,
                spectral_bandwidth=basic_features.spectral_bandwidth,
                spectral_rolloff=basic_features.spectral_rolloff,
                spectral_contrast=basic_features.spectral_contrast,
                chroma_stft=basic_features.chroma_stft,
                zero_crossing_rate=basic_features.zero_crossing_rate,
                rms=basic_features.rms,
                tempo=basic_features.tempo,
                db_level=basic_features.db_level,
                spectral_flatness=spectral_flatness,
                spectral_entropy=spectral_entropy,
                spectral_rolloff_95=spectral_rolloff_95,
                spectral_centroid_variance=spectral_centroid_var,
                mfcc_derivative_3rd=mfcc_derivative_3rd,
                chroma_cqt=chroma_cqt,
                chroma_cens=chroma_cens,
                tonnetz=tonnetz,
                tempogram=tempogram,
                onset_strength=onset_strength,
                onset_times=onset_times,
                harmonic_component=harmonic_component,
                percussive_component=percussive_component,
                zero_crossing_rate_variance=zcr_var,
                rms_variance=rms_var,
                perceptual_loudness=perceptual_loudness,
                crest_factor=crest_factor
            )
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "signal_length": len(signal),
                    "has_chroma_cqt": len(chroma_cqt) > 0,
                    "has_tonnetz": len(tonnetz) > 0,
                    "onset_count": len(onset_times)
                }
            )
            
            return enhanced
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Enhanced feature extraction failed: {str(e)}")
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Failed to extract enhanced features: {str(e)}",
                cause=e
            )
    
    def _extract_spectral_flatness(
        self,
        signal: np.ndarray,
        sample_rate: int
    ) -> np.ndarray:
        try:
            return librosa.feature.spectral_flatness(y=signal)
        except Exception:
            return np.array([])
    
    def _extract_spectral_entropy(
        self,
        signal: np.ndarray,
        sample_rate: int
    ) -> np.ndarray:
        try:
            from scipy.signal import spectrogram
            import scipy.stats
            
            f, t, Sxx = spectrogram(signal, fs=sample_rate, nperseg=1024, noverlap=512)
            
            eps = 1e-10
            Sxx_norm = Sxx / (np.sum(Sxx, axis=0, keepdims=True) + eps)
            
            entropy = -np.sum(Sxx_norm * np.log2(Sxx_norm + eps), axis=0)
            
            return entropy.reshape(1, -1)
        except Exception:
            return np.array([])
    
    def _extract_spectral_rolloff(
        self,
        signal: np.ndarray,
        sample_rate: int,
        roll_percent: float = 0.85
    ) -> np.ndarray:
        try:
            return librosa.feature.spectral_rolloff(
                y=signal,
                sr=sample_rate,
                roll_percent=roll_percent
            )
        except Exception:
            return np.array([])
    
    def _calculate_perceptual_loudness(
        self,
        signal: np.ndarray,
        sample_rate: int
    ) -> float:
        try:
            rms = np.sqrt(np.mean(signal ** 2))
            reference = 2e-5
            
            if rms <= 0:
                return 0.0
            
            db = 20 * np.log10(rms / reference + 1e-10)
            
            loudness = db
            
            if db > 40:
                loudness = 2 * (db - 40) + 40
            
            return float(max(0.0, min(120.0, loudness)))
        except Exception:
            return 0.0
    
    def _calculate_crest_factor(self, signal: np.ndarray) -> float:
        try:
            peak = np.max(np.abs(signal))
            rms = np.sqrt(np.mean(signal ** 2))
            
            if rms <= 0:
                return 0.0
            
            return float(peak / rms)
        except Exception:
            return 0.0
    
    def prepare_enhanced_features_for_model(
        self,
        features: EnhancedAudioFeatures
    ) -> np.ndarray:
        trace_key = performance_logger.start("prepare_enhanced_features")
        
        try:
            basic_extractor = self._get_basic_extractor()
            
            basic_vector = basic_extractor.prepare_features_for_model(features)
            
            additional_features = []
            
            if features.spectral_flatness.size > 0:
                sf_stats = self._calculate_statistics(features.spectral_flatness)
                additional_features.extend(sf_stats.flatten())
            
            if features.spectral_entropy.size > 0:
                se_stats = self._calculate_statistics(features.spectral_entropy)
                additional_features.extend(se_stats.flatten())
            
            additional_features.append(features.spectral_centroid_variance)
            additional_features.append(features.zero_crossing_rate_variance)
            additional_features.append(features.rms_variance)
            additional_features.append(features.perceptual_loudness)
            additional_features.append(features.crest_factor)
            
            if len(features.onset_times) > 0:
                additional_features.append(len(features.onset_times))
                additional_features.append(np.mean(features.onset_times) if len(features.onset_times) > 0 else 0)
            else:
                additional_features.extend([0, 0])
            
            if features.chroma_cqt.size > 0:
                chroma_stats = self._calculate_statistics(features.chroma_cqt)
                additional_features.extend(chroma_stats.flatten())
            
            if features.tonnetz.size > 0:
                tonnetz_stats = self._calculate_statistics(features.tonnetz)
                additional_features.extend(tonnetz_stats.flatten())
            
            additional_vector = np.array(additional_features)
            
            enhanced_vector = np.concatenate([basic_vector, additional_vector])
            
            if np.isnan(enhanced_vector).any():
                enhanced_vector = np.nan_to_num(enhanced_vector, nan=0.0)
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "basic_dim": len(basic_vector),
                    "enhanced_dim": len(enhanced_vector)
                }
            )
            
            return enhanced_vector
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to prepare enhanced features: {str(e)}")
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Failed to prepare enhanced features: {str(e)}",
                cause=e
            )
    
    def _calculate_statistics(self, feature: np.ndarray) -> np.ndarray:
        if feature.ndim == 1:
            feature = feature.reshape(1, -1)
        
        if feature.size == 0:
            return np.zeros((1, 7))
        
        mean = np.mean(feature, axis=1)
        std = np.std(feature, axis=1)
        max_val = np.max(feature, axis=1)
        min_val = np.min(feature, axis=1)
        median = np.median(feature, axis=1)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                from scipy.stats import kurtosis, skew
                kurt = kurtosis(feature, axis=1)
                skewn = skew(feature, axis=1)
            except ImportError:
                kurt = np.zeros_like(mean)
                skewn = np.zeros_like(mean)
        
        return np.column_stack([mean, std, max_val, min_val, median, kurt, skewn])
    
    def augment_signal(
        self,
        signal: np.ndarray,
        sample_rate: int,
        augment_types: Optional[List[str]] = None
    ) -> List[np.ndarray]:
        if not self.settings.augmentation_enabled:
            return [signal]
        
        if augment_types is None:
            augment_types = list(self._augmentors.keys())
        
        augmented_signals = [signal]
        
        for aug_type in augment_types:
            if aug_type in self._augmentors:
                try:
                    augmented = self._augmentors[aug_type].augment(signal, sample_rate)
                    augmented_signals.append(augmented)
                except Exception as e:
                    self.logger.warning(f"Augmentation {aug_type} failed: {str(e)}")
        
        return augmented_signals
    
    def augment_features(
        self,
        features: np.ndarray,
        augment_types: Optional[List[str]] = None
    ) -> List[np.ndarray]:
        if not self.settings.augmentation_enabled:
            return [features]
        
        if augment_types is None:
            augment_types = ["spec_augment"]
        
        augmented_features = [features]
        
        for aug_type in augment_types:
            if aug_type in self._augmentors:
                try:
                    augmented = self._augmentors[aug_type].augment_features(features)
                    augmented_features.append(augmented)
                except Exception as e:
                    self.logger.warning(f"Feature augmentation {aug_type} failed: {str(e)}")
        
        return augmented_features
    
    def create_augmented_batch(
        self,
        signals: List[np.ndarray],
        sample_rate: int,
        augment_count: int = 2
    ) -> Tuple[List[np.ndarray], List[int]]:
        all_signals = []
        original_indices = []
        
        for idx, signal in enumerate(signals):
            all_signals.append(signal)
            original_indices.append(idx)
            
            for _ in range(augment_count):
                augmented_list = self.augment_signal(signal, sample_rate)
                if len(augmented_list) > 1:
                    for aug_signal in augmented_list[1:]:
                        all_signals.append(aug_signal)
                        original_indices.append(idx)
        
        return all_signals, original_indices
    
    def get_feature_dimensions(self) -> Dict[str, int]:
        basic_extractor = self._get_basic_extractor()
        basic_dims = basic_extractor.get_feature_dimensions()
        
        additional_dims = 0
        additional_dims += 7
        additional_dims += 7
        additional_dims += 5
        additional_dims += 12 * 7
        additional_dims += 6 * 7
        
        return {
            **basic_dims,
            "enhanced_features": basic_dims.get("traditional_features", 0) + additional_dims,
            "additional_features": additional_dims
        }
    
    def extract_multiscale_features(
        self,
        signal: np.ndarray,
        sample_rate: int,
        scales: List[int] = None
    ) -> Dict[int, EnhancedAudioFeatures]:
        if scales is None:
            scales = [1, 2, 4]
        
        results = {}
        
        for scale in scales:
            try:
                if scale > 1:
                    resampled_signal = librosa.resample(
                        signal,
                        orig_sr=sample_rate,
                        target_sr=sample_rate // scale
                    )
                    features = self.extract_enhanced_features(
                        resampled_signal,
                        sample_rate // scale
                    )
                else:
                    features = self.extract_enhanced_features(signal, sample_rate)
                
                results[scale] = features
                
            except Exception as e:
                self.logger.warning(f"Multiscale extraction at scale {scale} failed: {str(e)}")
        
        return results


def get_advanced_feature_extractor() -> AdvancedFeatureExtractor:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(AdvancedFeatureExtractor)
