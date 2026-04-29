"""
气象耦合补偿算法
利用温湿度、风速数据校准音频特征
消除长春春季风噪对麦克风灵敏度的影响
"""

import numpy as np
import librosa
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import json
import math

from src.core.settings import get_settings, EnvironmentAdaptiveSettings
from src.core.errors import DataException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle
from src.data_collection.feature_extractor import AudioFeatures
from src.data_collection.advanced_features import EnhancedAudioFeatures

warnings.filterwarnings("ignore", category=UserWarning, module="librosa")


class NoiseSourceType(Enum):
    WIND = "wind"
    RAIN = "rain"
    HUMIDITY = "humidity"
    TEMPERATURE = "temperature"
    COMBINED = "combined"


class CompensationLevel(Enum):
    LIGHT = "light"
    MODERATE = "moderate"
    HEAVY = "heavy"
    EXTREME = "extreme"


@dataclass
class WeatherConditions:
    timestamp: datetime = field(default_factory=datetime.now)
    temperature: float = 20.0
    humidity: float = 50.0
    wind_speed: float = 0.0
    wind_direction: float = 0.0
    precipitation: float = 0.0
    pressure: float = 1013.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "temperature": self.temperature,
            "humidity": self.humidity,
            "wind_speed": self.wind_speed,
            "wind_direction": self.wind_direction,
            "precipitation": self.precipitation,
            "pressure": self.pressure
        }


@dataclass
class CompensationResult:
    original_features: Dict[str, Any] = field(default_factory=dict)
    compensated_features: Dict[str, Any] = field(default_factory=dict)
    compensation_level: str = CompensationLevel.LIGHT.value
    noise_source: str = NoiseSourceType.WIND.value
    correction_factors: Dict[str, float] = field(default_factory=dict)
    estimated_improvement: float = 0.0
    confidence: float = 0.0
    warnings: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "compensation_level": self.compensation_level,
            "noise_source": self.noise_source,
            "correction_factors": self.correction_factors,
            "estimated_improvement": self.estimated_improvement,
            "confidence": self.confidence,
            "warnings": self.warnings
        }


@dataclass
class FrequencyBandCorrection:
    band_name: str
    freq_range: Tuple[float, float]
    correction_factor: float
    wind_sensitivity: float
    humidity_sensitivity: float


class ChangchunWindNoiseModel:
    def __init__(self):
        self.logger = get_logger("changchun_wind_model")
        
        self._wind_noise_profiles: Dict[float, np.ndarray] = {}
        self._temperature_correction_curves: Dict[str, np.ndarray] = {}
        self._initialize_profiles()
        
        self.logger.info("Changchun Spring Wind Noise Model initialized")
    
    def _initialize_profiles(self) -> None:
        self._frequency_bands = [
            FrequencyBandCorrection(
                band_name="sub_bass",
                freq_range=(0.0, 80.0),
                correction_factor=0.3,
                wind_sensitivity=0.8,
                humidity_sensitivity=0.2
            ),
            FrequencyBandCorrection(
                band_name="bass",
                freq_range=(80.0, 250.0),
                correction_factor=0.5,
                wind_sensitivity=0.9,
                humidity_sensitivity=0.3
            ),
            FrequencyBandCorrection(
                band_name="low_mid",
                freq_range=(250.0, 500.0),
                correction_factor=0.4,
                wind_sensitivity=0.7,
                humidity_sensitivity=0.4
            ),
            FrequencyBandCorrection(
                band_name="mid",
                freq_range=(500.0, 2000.0),
                correction_factor=0.2,
                wind_sensitivity=0.4,
                humidity_sensitivity=0.5
            ),
            FrequencyBandCorrection(
                band_name="high_mid",
                freq_range=(2000.0, 4000.0),
                correction_factor=0.1,
                wind_sensitivity=0.2,
                humidity_sensitivity=0.3
            ),
            FrequencyBandCorrection(
                band_name="high",
                freq_range=(4000.0, 20000.0),
                correction_factor=0.05,
                wind_sensitivity=0.1,
                humidity_sensitivity=0.2
            ),
        ]
        
        self._spring_wind_profile = {
            "base_wind_speed_threshold": 3.0,
            "critical_wind_speed": 8.0,
            "extreme_wind_speed": 15.0,
            "temperature_sensitivity": 0.02,
            "humidity_amplification": 1.15,
            "spring_factor": 1.3,
        }
        
        self.logger.info(f"Initialized {len(self._frequency_bands)} frequency bands for compensation")
    
    def estimate_wind_noise_spectrum(
        self,
        wind_speed: float,
        temperature: float,
        humidity: float,
        sample_rate: int = 22050,
        n_fft: int = 2048
    ) -> np.ndarray:
        n_freqs = n_fft // 2 + 1
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
        
        noise_spectrum = np.zeros(n_freqs)
        
        wind_factor = self._calculate_wind_factor(wind_speed)
        temp_factor = self._calculate_temperature_factor(temperature)
        humidity_factor = self._calculate_humidity_factor(humidity)
        
        for i, freq in enumerate(freqs):
            band = self._get_frequency_band(freq)
            if band:
                wind_contrib = band.wind_sensitivity * wind_factor
                humidity_contrib = band.humidity_sensitivity * humidity_factor
                band_contrib = band.correction_factor
                
                noise_spectrum[i] = (
                    wind_contrib * band_contrib +
                    humidity_contrib * 0.1
                ) * temp_factor
        
        noise_spectrum = self._apply_wind_noise_shape(noise_spectrum, freqs)
        noise_spectrum = noise_spectrum / (np.max(noise_spectrum) + 1e-10)
        
        return noise_spectrum
    
    def _calculate_wind_factor(self, wind_speed: float) -> float:
        profile = self._spring_wind_profile
        
        if wind_speed < profile["base_wind_speed_threshold"]:
            return 0.0
        
        normalized_speed = (wind_speed - profile["base_wind_speed_threshold"]) / 10.0
        wind_factor = np.power(normalized_speed + 0.1, 1.5)
        
        wind_factor *= profile["spring_factor"]
        
        return min(1.0, wind_factor)
    
    def _calculate_temperature_factor(self, temperature: float) -> float:
        temp_range = (-20.0, 35.0)
        normalized_temp = (temperature - temp_range[0]) / (temp_range[1] - temp_range[0])
        normalized_temp = max(0.0, min(1.0, normalized_temp))
        
        temp_factor = 1.0 + self._spring_wind_profile["temperature_sensitivity"] * (normalized_temp - 0.5)
        
        return temp_factor
    
    def _calculate_humidity_factor(self, humidity: float) -> float:
        if humidity < 30:
            return 1.0
        elif humidity > 70:
            return self._spring_wind_profile["humidity_amplification"]
        else:
            return 1.0 + (humidity - 50.0) / 200.0
    
    def _get_frequency_band(self, freq: float) -> Optional[FrequencyBandCorrection]:
        for band in self._frequency_bands:
            if band.freq_range[0] <= freq < band.freq_range[1]:
                return band
        return None
    
    def _apply_wind_noise_shape(
        self,
        spectrum: np.ndarray,
        freqs: np.ndarray
    ) -> np.ndarray:
        shaped = spectrum.copy()
        
        for i, freq in enumerate(freqs):
            if freq > 0:
                rolloff = 1.0 / (np.log10(freq / 100.0 + 1.0) + 0.5)
                shaped[i] *= rolloff
        
        return shaped
    
    def get_compensation_level(
        self,
        wind_speed: float,
        temperature: float,
        humidity: float
    ) -> Tuple[CompensationLevel, float]:
        profile = self._spring_wind_profile
        
        wind_factor = self._calculate_wind_factor(wind_speed)
        
        severity_score = wind_factor
        
        if humidity > 80:
            severity_score *= 1.2
        elif humidity > 60:
            severity_score *= 1.1
        
        if temperature < 0:
            severity_score *= 1.15
        
        if severity_score < 0.15:
            return CompensationLevel.LIGHT, severity_score
        elif severity_score < 0.35:
            return CompensationLevel.MODERATE, severity_score
        elif severity_score < 0.6:
            return CompensationLevel.HEAVY, severity_score
        else:
            return CompensationLevel.EXTREME, severity_score
    
    def get_band_corrections(
        self,
        wind_speed: float,
        temperature: float,
        humidity: float
    ) -> Dict[str, float]:
        corrections = {}
        wind_factor = self._calculate_wind_factor(wind_speed)
        temp_factor = self._calculate_temperature_factor(temperature)
        humidity_factor = self._calculate_humidity_factor(humidity)
        
        for band in self._frequency_bands:
            correction = (
                band.correction_factor * wind_factor +
                band.wind_sensitivity * wind_factor * 0.3 +
                band.humidity_sensitivity * (humidity_factor - 1.0) * 0.5
            ) * temp_factor
            
            corrections[band.band_name] = min(1.0, correction)
        
        return corrections


@register_service(EnvironmentAdaptiveSettings, lifecycle=Lifecycle.SINGLETON)
class WeatherCouplingCompensator:
    def __init__(self, settings: Optional[EnvironmentAdaptiveSettings] = None):
        self.settings = settings or get_settings().adaptive
        self.logger = get_logger("weather_compensator")
        
        self._wind_model = ChangchunWindNoiseModel()
        self._compensation_history: List[Dict[str, Any]] = []
        
        self.logger.info(
            "WeatherCouplingCompensator initialized. "
            "Changchun-specific wind noise compensation enabled."
        )
    
    def compensate_audio_signal(
        self,
        signal: np.ndarray,
        weather: WeatherConditions,
        sample_rate: int = 22050,
        n_fft: int = 2048,
        hop_length: int = 512
    ) -> Tuple[np.ndarray, CompensationResult]:
        trace_key = performance_logger.start("weather_compensation")
        
        try:
            compensation_level, severity = self._wind_model.get_compensation_level(
                weather.wind_speed,
                weather.temperature,
                weather.humidity
            )
            
            if compensation_level == CompensationLevel.LIGHT and severity < 0.1:
                self.logger.debug("Compensation not needed: wind noise level too low")
                
                result = CompensationResult(
                    original_features={},
                    compensated_features={},
                    compensation_level=compensation_level.value,
                    noise_source=NoiseSourceType.WIND.value,
                    correction_factors={},
                    estimated_improvement=0.0,
                    confidence=0.9,
                    warnings=["No compensation applied: wind noise below threshold"]
                )
                
                performance_logger.end(trace_key, success=True)
                return signal, result
            
            self.logger.info(
                f"Applying {compensation_level.value} compensation. "
                f"Wind speed: {weather.wind_speed} m/s, "
                f"Temperature: {weather.temperature}°C, "
                f"Humidity: {weather.humidity}%"
            )
            
            noise_spectrum = self._wind_model.estimate_wind_noise_spectrum(
                weather.wind_speed,
                weather.temperature,
                weather.humidity,
                sample_rate,
                n_fft
            )
            
            compensated_signal = self._apply_spectral_subtraction(
                signal,
                noise_spectrum,
                sample_rate,
                n_fft,
                hop_length,
                severity
            )
            
            compensated_signal = self._apply_waveform_compensation(
                compensated_signal,
                weather,
                severity
            )
            
            band_corrections = self._wind_model.get_band_corrections(
                weather.wind_speed,
                weather.temperature,
                weather.humidity
            )
            
            estimated_improvement = self._estimate_improvement(
                signal,
                compensated_signal,
                severity
            )
            
            result = CompensationResult(
                original_features={
                    "signal_rms": float(np.sqrt(np.mean(signal ** 2))),
                    "signal_peak": float(np.max(np.abs(signal))),
                },
                compensated_features={
                    "signal_rms": float(np.sqrt(np.mean(compensated_signal ** 2))),
                    "signal_peak": float(np.max(np.abs(compensated_signal))),
                },
                compensation_level=compensation_level.value,
                noise_source=self._determine_noise_source(weather).value,
                correction_factors=band_corrections,
                estimated_improvement=estimated_improvement,
                confidence=min(0.95, 0.5 + severity * 0.4),
                warnings=[]
            )
            
            self._compensation_history.append({
                "timestamp": datetime.now().isoformat(),
                "weather": weather.to_dict(),
                "compensation_level": compensation_level.value,
                "severity": severity
            })
            
            if len(self._compensation_history) > 1000:
                self._compensation_history = self._compensation_history[-500:]
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "compensation_level": compensation_level.value,
                    "severity": severity,
                    "estimated_improvement": estimated_improvement
                }
            )
            
            self.logger.info(
                f"Compensation complete. Improvement: {estimated_improvement*100:.1f}%"
            )
            
            return compensated_signal, result
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Weather compensation failed: {str(e)}")
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Weather compensation failed: {str(e)}",
                cause=e
            )
    
    def _apply_spectral_subtraction(
        self,
        signal: np.ndarray,
        noise_spectrum: np.ndarray,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        severity: float
    ) -> np.ndarray:
        try:
            import scipy.signal as signal_module
            
            f, t, Zxx = signal_module.stft(
                signal,
                fs=sample_rate,
                nperseg=n_fft,
                noverlap=hop_length,
                window='hann'
            )
            
            magnitude = np.abs(Zxx)
            phase = np.angle(Zxx)
            
            alpha = 1.5 + severity * 2.0
            beta = 0.02
            
            noise_spectrum_padded = np.zeros(magnitude.shape[0])
            min_len = min(len(noise_spectrum_padded), len(noise_spectrum))
            noise_spectrum_padded[:min_len] = noise_spectrum[:min_len]
            noise_spectrum_reshaped = noise_spectrum_padded.reshape(-1, 1)
            
            power_noise = noise_spectrum_reshaped ** 2
            power_signal = magnitude ** 2
            
            power_subtracted = np.maximum(
                power_signal - alpha * power_noise,
                beta * power_signal
            )
            
            magnitude_clean = np.sqrt(power_subtracted)
            Zxx_clean = magnitude_clean * np.exp(1j * phase)
            
            _, signal_clean = signal_module.istft(
                Zxx_clean,
                fs=sample_rate,
                nperseg=n_fft,
                noverlap=hop_length,
                window='hann'
            )
            
            if len(signal_clean) < len(signal):
                signal_clean = np.pad(signal_clean, (0, len(signal) - len(signal_clean)))
            elif len(signal_clean) > len(signal):
                signal_clean = signal_clean[:len(signal)]
            
            return signal_clean
            
        except ImportError:
            self.logger.warning("scipy not available, returning original signal")
            return signal
    
    def _apply_waveform_compensation(
        self,
        signal: np.ndarray,
        weather: WeatherConditions,
        severity: float
    ) -> np.ndarray:
        compensated = signal.copy()
        
        if weather.wind_speed > 5.0:
            wind_factor = min(1.0, weather.wind_speed / 20.0)
            alpha = 0.95 + wind_factor * 0.03
            
            for i in range(1, len(compensated)):
                compensated[i] = alpha * compensated[i] + (1 - alpha) * compensated[i-1]
        
        if weather.temperature < 0:
            temp_factor = abs(weather.temperature) / 30.0
            high_freq_boost = 1.0 + temp_factor * 0.2
            
            try:
                from scipy.signal import butter, filtfilt
                
                nyquist = 22050 / 2
                cutoff = 2000 / nyquist
                b, a = butter(2, cutoff, btype='high')
                high_pass = filtfilt(b, a, compensated)
                compensated = compensated + high_pass * (high_freq_boost - 1.0) * 0.3
            except ImportError:
                pass
        
        return compensated
    
    def _determine_noise_source(self, weather: WeatherConditions) -> NoiseSourceType:
        sources = []
        
        if weather.wind_speed > 3.0:
            sources.append((NoiseSourceType.WIND, weather.wind_speed))
        
        if weather.precipitation > 0.5:
            sources.append((NoiseSourceType.RAIN, weather.precipitation))
        
        if weather.humidity > 80:
            sources.append((NoiseSourceType.HUMIDITY, weather.humidity))
        
        if len(sources) > 1:
            return NoiseSourceType.COMBINED
        elif len(sources) == 1:
            return sources[0][0]
        else:
            return NoiseSourceType.WIND
    
    def _estimate_improvement(
        self,
        original: np.ndarray,
        compensated: np.ndarray,
        severity: float
    ) -> float:
        if len(original) < 2 or len(compensated) < 2:
            return 0.0
        
        original_var = np.var(original)
        compensated_var = np.var(compensated)
        
        if original_var <= 0:
            return 0.0
        
        variance_improvement = (original_var - compensated_var) / original_var
        
        improvement = (variance_improvement * 0.5 + severity * 0.5)
        
        return max(0.0, min(1.0, improvement))
    
    def compensate_features(
        self,
        features: Union[AudioFeatures, EnhancedAudioFeatures],
        weather: WeatherConditions
    ) -> Tuple[Union[AudioFeatures, EnhancedAudioFeatures], CompensationResult]:
        trace_key = performance_logger.start("feature_compensation")
        
        try:
            compensation_level, severity = self._wind_model.get_compensation_level(
                weather.wind_speed,
                weather.temperature,
                weather.humidity
            )
            
            if compensation_level == CompensationLevel.LIGHT and severity < 0.1:
                result = CompensationResult(
                    compensation_level=compensation_level.value,
                    noise_source=NoiseSourceType.WIND.value,
                    estimated_improvement=0.0,
                    confidence=0.9
                )
                performance_logger.end(trace_key, success=True)
                return features, result
            
            band_corrections = self._wind_model.get_band_corrections(
                weather.wind_speed,
                weather.temperature,
                weather.humidity
            )
            
            mfcc_correction = band_corrections.get("mid", 0.2) + band_corrections.get("high_mid", 0.1)
            mfcc_correction = min(1.0, mfcc_correction)
            
            if hasattr(features, 'mfcc'):
                features.mfcc = features.mfcc * (1.0 - mfcc_correction * 0.3)
            
            if hasattr(features, 'spectral_centroid') and band_corrections.get("high", 0.05) > 0.02:
                pass
            
            estimated_improvement = min(0.8, severity * 0.7)
            
            result = CompensationResult(
                compensation_level=compensation_level.value,
                noise_source=self._determine_noise_source(weather).value,
                correction_factors=band_corrections,
                estimated_improvement=estimated_improvement,
                confidence=min(0.9, 0.5 + severity * 0.3)
            )
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={"compensation_level": compensation_level.value}
            )
            
            return features, result
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Feature compensation failed: {str(e)}")
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Feature compensation failed: {str(e)}",
                cause=e
            )
    
    def get_changchun_spring_recommendation(
        self,
        weather: WeatherConditions
    ) -> Dict[str, Any]:
        compensation_level, severity = self._wind_model.get_compensation_level(
            weather.wind_speed,
            weather.temperature,
            weather.humidity
        )
        
        recommendations = []
        
        if compensation_level == CompensationLevel.EXTREME:
            recommendations.append("长春市春季极端风噪条件：建议暂停户外噪音监测，或使用防风罩")
            recommendations.append("麦克风应采取物理防护措施，如防风海绵罩")
        elif compensation_level == CompensationLevel.HEAVY:
            recommendations.append("风噪较重：已应用重度补偿算法")
            recommendations.append("建议避免在风口位置进行高精度噪音分类")
        elif compensation_level == CompensationLevel.MODERATE:
            recommendations.append("风噪中等：已应用补偿算法")
            recommendations.append("分类置信度可能略有下降，建议结合多传感器数据")
        else:
            recommendations.append("风噪轻微：补偿效果最优")
        
        if weather.temperature < 0:
            recommendations.append("低温环境：注意麦克风灵敏度校准")
        elif weather.temperature > 25:
            recommendations.append("高温环境：设备散热注意")
        
        if weather.humidity > 80:
            recommendations.append("高湿度环境：注意防潮，可能影响高频响应")
        
        return {
            "compensation_level": compensation_level.value,
            "severity_score": severity,
            "recommendations": recommendations,
            "band_corrections": self._wind_model.get_band_corrections(
                weather.wind_speed,
                weather.temperature,
                weather.humidity
            )
        }
    
    def get_compensation_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        return self._compensation_history[-limit:]


def get_weather_compensator() -> WeatherCouplingCompensator:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(WeatherCouplingCompensator)
