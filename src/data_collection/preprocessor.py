import numpy as np
import librosa
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
import warnings

from src.config import config

@dataclass
class AudioFeatures:
    mel_spectrogram: np.ndarray
    mfcc: np.ndarray
    mfcc_delta: np.ndarray
    mfcc_delta2: np.ndarray
    spectral_centroid: np.ndarray
    spectral_bandwidth: np.ndarray
    spectral_rolloff: np.ndarray
    zero_crossing_rate: np.ndarray
    rms: np.ndarray
    db_level: float

class AudioPreprocessor:
    def __init__(self):
        self.sample_rate = config.audio.sample_rate
        self.n_fft = config.audio.n_fft
        self.hop_length = config.audio.hop_length
        self.n_mels = config.audio.n_mels
    
    def preprocess(self, signal: np.ndarray, sample_rate: Optional[int] = None) -> AudioFeatures:
        if sample_rate is None:
            sample_rate = self.sample_rate
        
        if sample_rate != self.sample_rate:
            signal = librosa.resample(signal, orig_sr=sample_rate, target_sr=self.sample_rate)
        
        signal = self._normalize_signal(signal)
        signal = self._remove_dc_offset(signal)
        
        mel_spec = self._extract_mel_spectrogram(signal)
        mfcc = self._extract_mfcc(signal)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        
        spectral_centroid = librosa.feature.spectral_centroid(
            y=signal, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )
        spectral_bandwidth = librosa.feature.spectral_bandwidth(
            y=signal, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )
        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=signal, sr=self.sample_rate, n_fft=self.n_fft, hop_length=self.hop_length
        )
        
        zero_crossing_rate = librosa.feature.zero_crossing_rate(
            y=signal, hop_length=self.hop_length
        )
        
        rms = librosa.feature.rms(y=signal, hop_length=self.hop_length)
        db_level = self._calculate_db_from_rms(rms)
        
        return AudioFeatures(
            mel_spectrogram=mel_spec,
            mfcc=mfcc,
            mfcc_delta=mfcc_delta,
            mfcc_delta2=mfcc_delta2,
            spectral_centroid=spectral_centroid,
            spectral_bandwidth=spectral_bandwidth,
            spectral_rolloff=spectral_rolloff,
            zero_crossing_rate=zero_crossing_rate,
            rms=rms,
            db_level=db_level
        )
    
    def _normalize_signal(self, signal: np.ndarray) -> np.ndarray:
        if np.max(np.abs(signal)) == 0:
            return signal
        return signal / np.max(np.abs(signal))
    
    def _remove_dc_offset(self, signal: np.ndarray) -> np.ndarray:
        return signal - np.mean(signal)
    
    def _extract_mel_spectrogram(self, signal: np.ndarray) -> np.ndarray:
        mel_spec = librosa.feature.melspectrogram(
            y=signal,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels
        )
        
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def _extract_mfcc(self, signal: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        mfcc = librosa.feature.mfcc(
            y=signal,
            sr=self.sample_rate,
            n_mfcc=n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels
        )
        return mfcc
    
    def _calculate_db_from_rms(self, rms: np.ndarray) -> float:
        rms_mean = np.mean(rms)
        if rms_mean == 0:
            return -np.inf
        
        reference = 2e-5
        db = 20 * np.log10(rms_mean / reference)
        return max(0, min(120, db))
    
    def prepare_features_for_model(self, features: AudioFeatures) -> np.ndarray:
        mfcc_stats = self._calculate_statistics(features.mfcc)
        mfcc_delta_stats = self._calculate_statistics(features.mfcc_delta)
        mfcc_delta2_stats = self._calculate_statistics(features.mfcc_delta2)
        
        spectral_centroid_stats = self._calculate_statistics(features.spectral_centroid)
        spectral_bandwidth_stats = self._calculate_statistics(features.spectral_bandwidth)
        spectral_rolloff_stats = self._calculate_statistics(features.spectral_rolloff)
        
        zero_crossing_stats = self._calculate_statistics(features.zero_crossing_rate)
        rms_stats = self._calculate_statistics(features.rms)
        
        feature_vector = np.concatenate([
            mfcc_stats.flatten(),
            mfcc_delta_stats.flatten(),
            mfcc_delta2_stats.flatten(),
            spectral_centroid_stats,
            spectral_bandwidth_stats,
            spectral_rolloff_stats,
            zero_crossing_stats,
            rms_stats,
            np.array([features.db_level])
        ])
        
        return feature_vector
    
    def _calculate_statistics(self, feature: np.ndarray) -> np.ndarray:
        mean = np.mean(feature, axis=1)
        std = np.std(feature, axis=1)
        max_val = np.max(feature, axis=1)
        min_val = np.min(feature, axis=1)
        median = np.median(feature, axis=1)
        
        return np.column_stack([mean, std, max_val, min_val, median])
    
    def prepare_mel_for_cnn(self, mel_spec: np.ndarray, target_shape: tuple = (128, 128)) -> np.ndarray:
        import cv2
        
        mel_normalized = (mel_spec - np.min(mel_spec)) / (np.max(mel_spec) - np.min(mel_spec) + 1e-8)
        
        resized = cv2.resize(mel_normalized, target_shape, interpolation=cv2.INTER_AREA)
        
        return resized[..., np.newaxis]
