"""
特征提取服务 - 重构版本
集成新的配置系统和DI容器
"""

import numpy as np
import librosa
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass, asdict
import warnings
import cv2

from src.core.settings import get_settings, AudioSettings
from src.core.errors import ModelException, ErrorCode, DataException
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


warnings.filterwarnings("ignore", category=UserWarning, module="librosa")


@dataclass
class AudioFeatures:
    mel_spectrogram: np.ndarray
    mfcc: np.ndarray
    mfcc_delta: np.ndarray
    mfcc_delta2: np.ndarray
    spectral_centroid: np.ndarray
    spectral_bandwidth: np.ndarray
    spectral_rolloff: np.ndarray
    spectral_contrast: np.ndarray
    chroma_stft: np.ndarray
    zero_crossing_rate: np.ndarray
    rms: np.ndarray
    tempo: float
    db_level: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "mel_spectrogram_shape": list(self.mel_spectrogram.shape),
            "mfcc_shape": list(self.mfcc.shape),
            "db_level": self.db_level,
            "tempo": self.tempo,
        }


@dataclass
class FeatureStatistics:
    mean: np.ndarray
    std: np.ndarray
    max_val: np.ndarray
    min_val: np.ndarray
    median: np.ndarray
    kurtosis: np.ndarray
    skewness: np.ndarray


@register_service(AudioSettings, lifecycle=Lifecycle.SINGLETON)
class FeatureExtractorService:
    def __init__(self, settings: Optional[AudioSettings] = None):
        self.settings = settings or get_settings().audio
        self.logger = get_logger("feature_extractor")
        
        self.sample_rate = self.settings.sample_rate
        self.n_fft = self.settings.n_fft
        self.hop_length = self.settings.hop_length
        self.n_mels = self.settings.n_mels
        self.duration = self.settings.duration
        
        self.logger.info(
            f"FeatureExtractorService initialized. "
            f"Sample rate: {self.sample_rate}, "
            f"n_fft: {self.n_fft}, "
            f"hop_length: {self.hop_length}, "
            f"n_mels: {self.n_mels}"
        )
    
    def extract_features(
        self,
        signal: np.ndarray,
        sample_rate: Optional[int] = None,
    ) -> AudioFeatures:
        trace_key = performance_logger.start("feature_extraction")
        
        try:
            if sample_rate is None:
                sample_rate = self.sample_rate
            
            if sample_rate != self.sample_rate:
                self.logger.debug(
                    f"Resampling from {sample_rate}Hz to {self.sample_rate}Hz"
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    signal = librosa.resample(
                        signal,
                        orig_sr=sample_rate,
                        target_sr=self.sample_rate,
                    )
            
            signal = self._normalize_signal(signal)
            signal = self._remove_dc_offset(signal)
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                mel_spec = self._extract_mel_spectrogram(signal)
                
                mfcc = self._extract_mfcc(signal)
                mfcc_delta = librosa.feature.delta(mfcc)
                mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
                
                spectral_centroid = librosa.feature.spectral_centroid(
                    y=signal,
                    sr=self.sample_rate,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                )
                
                spectral_bandwidth = librosa.feature.spectral_bandwidth(
                    y=signal,
                    sr=self.sample_rate,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                )
                
                spectral_rolloff = librosa.feature.spectral_rolloff(
                    y=signal,
                    sr=self.sample_rate,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                )
                
                spectral_contrast = librosa.feature.spectral_contrast(
                    y=signal,
                    sr=self.sample_rate,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                )
                
                chroma_stft = librosa.feature.chroma_stft(
                    y=signal,
                    sr=self.sample_rate,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                )
                
                zero_crossing_rate = librosa.feature.zero_crossing_rate(
                    y=signal,
                    hop_length=self.hop_length,
                )
                
                rms = librosa.feature.rms(
                    y=signal,
                    hop_length=self.hop_length,
                )
                
                onset_env = librosa.onset.onset_strength(
                    y=signal,
                    sr=self.sample_rate,
                )
                tempo, _ = librosa.beat.beat_track(
                    onset_envelope=onset_env,
                    sr=self.sample_rate,
                )
                if isinstance(tempo, np.ndarray):
                    tempo = float(tempo[0]) if len(tempo) > 0 else 0.0
                
                db_level = self._calculate_db_from_rms(rms)
            
            features = AudioFeatures(
                mel_spectrogram=mel_spec,
                mfcc=mfcc,
                mfcc_delta=mfcc_delta,
                mfcc_delta2=mfcc_delta2,
                spectral_centroid=spectral_centroid,
                spectral_bandwidth=spectral_bandwidth,
                spectral_rolloff=spectral_rolloff,
                spectral_contrast=spectral_contrast,
                chroma_stft=chroma_stft,
                zero_crossing_rate=zero_crossing_rate,
                rms=rms,
                tempo=tempo,
                db_level=db_level,
            )
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "signal_length": len(signal),
                    "mel_shape": list(mel_spec.shape),
                    "db_level": db_level,
                },
            )
            
            return features
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Feature extraction failed: {str(e)}",
                cause=e,
            )
    
    def prepare_features_for_model(
        self,
        features: AudioFeatures,
    ) -> np.ndarray:
        trace_key = performance_logger.start("prepare_model_features")
        
        try:
            mfcc_stats = self._calculate_statistics(features.mfcc)
            mfcc_delta_stats = self._calculate_statistics(features.mfcc_delta)
            mfcc_delta2_stats = self._calculate_statistics(features.mfcc_delta2)
            
            spectral_centroid_stats = self._calculate_statistics(features.spectral_centroid)
            spectral_bandwidth_stats = self._calculate_statistics(features.spectral_bandwidth)
            spectral_rolloff_stats = self._calculate_statistics(features.spectral_rolloff)
            spectral_contrast_stats = self._calculate_statistics(features.spectral_contrast)
            chroma_stats = self._calculate_statistics(features.chroma_stft)
            
            zero_crossing_stats = self._calculate_statistics(features.zero_crossing_rate)
            rms_stats = self._calculate_statistics(features.rms)
            
            tempo_array = np.array([features.tempo])
            db_array = np.array([features.db_level])
            
            feature_vector = np.concatenate([
                mfcc_stats.flatten(),
                mfcc_delta_stats.flatten(),
                mfcc_delta2_stats.flatten(),
                spectral_centroid_stats.flatten(),
                spectral_bandwidth_stats.flatten(),
                spectral_rolloff_stats.flatten(),
                spectral_contrast_stats.flatten(),
                chroma_stats.flatten(),
                zero_crossing_stats.flatten(),
                rms_stats.flatten(),
                tempo_array,
                db_array,
            ])
            
            if np.isnan(feature_vector).any():
                feature_vector = np.nan_to_num(feature_vector, nan=0.0)
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={"feature_dim": len(feature_vector)},
            )
            
            return feature_vector
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"Feature preparation failed: {str(e)}",
                cause=e,
            )
    
    def prepare_mel_for_cnn(
        self,
        mel_spec: np.ndarray,
        target_shape: Tuple[int, int] = (128, 128),
    ) -> np.ndarray:
        trace_key = performance_logger.start("prepare_cnn_features")
        
        try:
            if mel_spec.size == 0:
                raise ValueError("Empty mel spectrogram")
            
            min_val = np.min(mel_spec)
            max_val = np.max(mel_spec)
            
            if max_val == min_val:
                mel_normalized = np.zeros_like(mel_spec)
            else:
                mel_normalized = (mel_spec - min_val) / (max_val - min_val + 1e-8)
            
            resized = cv2.resize(
                mel_normalized,
                target_shape,
                interpolation=cv2.INTER_AREA,
            )
            
            result = resized[..., np.newaxis]
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "original_shape": list(mel_spec.shape),
                    "target_shape": list(target_shape),
                },
            )
            
            return result
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"CNN feature preparation failed: {str(e)}",
                cause=e,
            )
    
    def create_feature_batch(
        self,
        signals: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        trace_key = performance_logger.start("create_feature_batch")
        
        try:
            traditional_features = []
            cnn_features = []
            
            for i, signal in enumerate(signals):
                features = self.extract_features(signal)
                
                trad_feat = self.prepare_features_for_model(features)
                traditional_features.append(trad_feat)
                
                cnn_feat = self.prepare_mel_for_cnn(features.mel_spectrogram)
                cnn_features.append(cnn_feat)
            
            traditional_batch = np.array(traditional_features)
            cnn_batch = np.array(cnn_features)
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "batch_size": len(signals),
                    "traditional_shape": list(traditional_batch.shape),
                    "cnn_shape": list(cnn_batch.shape),
                },
            )
            
            return traditional_batch, cnn_batch
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Batch feature creation failed: {str(e)}",
                cause=e,
            )
    
    def _normalize_signal(self, signal: np.ndarray) -> np.ndarray:
        max_amp = np.max(np.abs(signal))
        if max_amp > 0:
            signal = signal / max_amp
        return signal
    
    def _remove_dc_offset(self, signal: np.ndarray) -> np.ndarray:
        return signal - np.mean(signal)
    
    def _extract_mel_spectrogram(self, signal: np.ndarray) -> np.ndarray:
        mel_spec = librosa.feature.melspectrogram(
            y=signal,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        )
        
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def _extract_mfcc(self, signal: np.ndarray, n_mfcc: int = 20) -> np.ndarray:
        mfcc = librosa.feature.mfcc(
            y=signal,
            sr=self.sample_rate,
            n_mfcc=n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        )
        return mfcc
    
    def _calculate_db_from_rms(self, rms: np.ndarray) -> float:
        rms_mean = np.mean(rms)
        if rms_mean == 0:
            return 0.0
        
        reference = 2e-5
        db = 20 * np.log10(rms_mean / reference)
        return float(max(0, min(120, db)))
    
    def _calculate_statistics(self, feature: np.ndarray) -> np.ndarray:
        if feature.ndim == 1:
            feature = feature.reshape(1, -1)
        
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
    
    def get_feature_dimensions(self) -> Dict[str, int]:
        return {
            "traditional_features": 20 * 7 + 1 * 7 + 1 * 7 + 7 * 7 + 12 * 7 + 1 * 7 + 1 * 7 + 2,
            "cnn_input_channels": 1,
            "cnn_input_height": 128,
            "cnn_input_width": 128,
        }
