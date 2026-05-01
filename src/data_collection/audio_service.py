"""
音频采集服务 - 重构版本
使用真实的Librosa信号处理，集成错误处理和日志系统
支持文件加载、实时流处理、信号质量校验
"""

import numpy as np
import librosa
import soundfile as sf
from typing import Optional, Dict, Any, List, Tuple, BinaryIO
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
import os
import io
import warnings

from src.core.settings import get_settings, AudioSettings
from src.core.errors import (
    AudioException,
    ErrorCode,
    ERROR_MESSAGES,
)
from src.core.logging import get_logger, performance_logger, LogContext
from src.core.container import register_service, Lifecycle


warnings.filterwarnings("ignore", category=UserWarning, module="librosa")


@dataclass
class AudioQualityMetrics:
    rms: float
    db_level: float
    snr_estimate: float
    peak_amplitude: float
    zero_crossing_rate: float
    spectral_flatness: float
    is_silent: bool
    is_clipped: bool
    quality_score: float


@dataclass
class AudioMetadata:
    timestamp: datetime
    location: Tuple[float, float]
    sensor_id: str
    duration: float
    sample_rate: int
    num_channels: int
    original_sample_rate: Optional[int] = None
    source_type: str = "file"
    source_path: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["timestamp"] = self.timestamp.isoformat()
        data["location"] = list(self.location)
        return data


@dataclass
class AudioProcessingResult:
    signal: np.ndarray
    metadata: AudioMetadata
    quality: AudioQualityMetrics
    processing_time_ms: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "quality": asdict(self.quality),
            "processing_time_ms": self.processing_time_ms,
            "signal_length": len(self.signal),
        }


@register_service(AudioSettings, lifecycle=Lifecycle.SINGLETON)
class AudioService:
    def __init__(self, settings: Optional[AudioSettings] = None):
        self.settings = settings or get_settings().audio
        self.logger = get_logger("audio_service")
        self._supported_formats = set(self.settings.supported_formats)
        self._max_file_size_bytes = self.settings.max_file_size_mb * 1024 * 1024
        
        self.logger.info(
            f"AudioService initialized. "
            f"Sample rate: {self.settings.sample_rate}, "
            f"Supported formats: {self._supported_formats}"
        )
    
    def process_file(
        self,
        file_path: str,
        sensor_id: str = "file_sensor",
        location: Tuple[float, float] = (0.0, 0.0),
        offset: float = 0.0,
        duration: Optional[float] = None,
    ) -> AudioProcessingResult:
        trace_key = performance_logger.start("audio_process_file")
        
        try:
            self._validate_file(file_path)
            
            self.logger.debug(f"Loading audio file: {file_path}")
            
            load_duration = duration or self.settings.duration
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                signal, original_sr = librosa.load(
                    file_path,
                    sr=None,
                    mono=self.settings.mono,
                    offset=offset,
                    duration=load_duration,
                )
            
            result = self._process_signal(
                signal=signal,
                original_sr=original_sr,
                sensor_id=sensor_id,
                location=location,
                source_type="file",
                source_path=file_path,
            )
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "file_path": file_path,
                    "original_sr": original_sr,
                    "duration": result.metadata.duration,
                }
            )
            
            return result
            
        except AudioException:
            performance_logger.end(trace_key, success=False)
            raise
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            raise AudioException(
                error_code=ErrorCode.AUDIO_READ_ERROR,
                message=f"Failed to process audio file: {str(e)}",
                file_path=file_path,
                cause=e,
            )
    
    def process_bytes(
        self,
        audio_bytes: bytes,
        file_format: str = ".wav",
        sensor_id: str = "byte_sensor",
        location: Tuple[float, float] = (0.0, 0.0),
    ) -> AudioProcessingResult:
        trace_key = performance_logger.start("audio_process_bytes")
        
        try:
            if len(audio_bytes) > self._max_file_size_bytes:
                raise AudioException(
                    error_code=ErrorCode.AUDIO_FILE_TOO_LARGE,
                    message=f"Audio data too large. Max: {self.settings.max_file_size_mb}MB",
                    details={
                        "received_size_mb": len(audio_bytes) / (1024 * 1024),
                        "max_size_mb": self.settings.max_file_size_mb,
                    },
                )
            
            format_lower = file_format.lower()
            if not format_lower.startswith("."):
                format_lower = f".{format_lower}"
            
            if format_lower not in self._supported_formats:
                raise AudioException(
                    error_code=ErrorCode.AUDIO_FORMAT_ERROR,
                    message=f"Unsupported format: {file_format}. Supported: {self._supported_formats}",
                    details={
                        "requested_format": file_format,
                        "supported_formats": list(self._supported_formats),
                    },
                )
            
            self.logger.debug(f"Processing audio bytes, format: {format_lower}")
            
            with io.BytesIO(audio_bytes) as buffer:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        signal, original_sr = sf.read(buffer, dtype="float32")
                        if signal.ndim > 1 and self.settings.mono:
                            signal = np.mean(signal, axis=1)
                    except Exception as e:
                        raise AudioException(
                            error_code=ErrorCode.AUDIO_DECODE_ERROR,
                            message=f"Failed to decode audio data: {str(e)}",
                            cause=e,
                        )
            
            result = self._process_signal(
                signal=signal,
                original_sr=original_sr,
                sensor_id=sensor_id,
                location=location,
                source_type="bytes",
            )
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "bytes_size": len(audio_bytes),
                    "original_sr": original_sr,
                    "duration": result.metadata.duration,
                }
            )
            
            return result
            
        except AudioException:
            performance_logger.end(trace_key, success=False)
            raise
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            raise AudioException(
                error_code=ErrorCode.AUDIO_DECODE_ERROR,
                message=f"Failed to process audio bytes: {str(e)}",
                cause=e,
            )
    
    def process_stream(
        self,
        stream: BinaryIO,
        chunk_size: int = 1024,
        sensor_id: str = "stream_sensor",
        location: Tuple[float, float] = (0.0, 0.0),
    ) -> AudioProcessingResult:
        trace_key = performance_logger.start("audio_process_stream")
        
        try:
            self.logger.debug(f"Processing audio stream, chunk size: {chunk_size}")
            
            buffer = io.BytesIO()
            while True:
                chunk = stream.read(chunk_size)
                if not chunk:
                    break
                buffer.write(chunk)
            
            buffer.seek(0)
            
            if buffer.getbuffer().nbytes > self._max_file_size_bytes:
                raise AudioException(
                    error_code=ErrorCode.AUDIO_FILE_TOO_LARGE,
                    message="Stream data exceeds maximum allowed size",
                )
            
            buffer.seek(0)
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    signal, original_sr = sf.read(buffer, dtype="float32")
                    if signal.ndim > 1 and self.settings.mono:
                        signal = np.mean(signal, axis=1)
                except Exception as e:
                    raise AudioException(
                        error_code=ErrorCode.AUDIO_DECODE_ERROR,
                        message=f"Failed to decode stream: {str(e)}",
                        cause=e,
                    )
            
            result = self._process_signal(
                signal=signal,
                original_sr=original_sr,
                sensor_id=sensor_id,
                location=location,
                source_type="stream",
            )
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "stream_size": buffer.getbuffer().nbytes,
                    "duration": result.metadata.duration,
                }
            )
            
            return result
            
        except AudioException:
            performance_logger.end(trace_key, success=False)
            raise
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            raise AudioException(
                error_code=ErrorCode.AUDIO_DECODE_ERROR,
                message=f"Failed to process stream: {str(e)}",
                cause=e,
            )
    
    def _process_signal(
        self,
        signal: np.ndarray,
        original_sr: int,
        sensor_id: str,
        location: Tuple[float, float],
        source_type: str,
        source_path: Optional[str] = None,
    ) -> AudioProcessingResult:
        start_time = datetime.now()
        
        if len(signal) == 0:
            raise AudioException(
                error_code=ErrorCode.AUDIO_NO_SIGNAL,
                message="Audio signal is empty",
            )
        
        if original_sr != self.settings.sample_rate:
            self.logger.debug(
                f"Resampling audio from {original_sr}Hz to {self.settings.sample_rate}Hz"
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                signal = librosa.resample(
                    signal,
                    orig_sr=original_sr,
                    target_sr=self.settings.sample_rate,
                )
        
        if signal.ndim > 1:
            signal = np.mean(signal, axis=1)
        
        target_samples = int(self.settings.duration * self.settings.sample_rate)
        if len(signal) < target_samples:
            padding = np.zeros(target_samples - len(signal), dtype=signal.dtype)
            signal = np.concatenate([signal, padding])
            self.logger.debug(f"Padded audio: {len(signal) - target_samples + len(signal)} -> {target_samples} samples")
        elif len(signal) > target_samples:
            signal = signal[:target_samples]
            self.logger.debug(f"Truncated audio to {target_samples} samples")
        
        signal = self._normalize_signal(signal)
        
        quality = self._calculate_quality_metrics(signal)
        
        if quality.is_silent:
            self.logger.warning("Audio signal detected as silent")
        
        metadata = AudioMetadata(
            timestamp=datetime.now(),
            location=location,
            sensor_id=sensor_id,
            duration=self.settings.duration,
            sample_rate=self.settings.sample_rate,
            num_channels=1,
            original_sample_rate=original_sr,
            source_type=source_type,
            source_path=source_path,
        )
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return AudioProcessingResult(
            signal=signal,
            metadata=metadata,
            quality=quality,
            processing_time_ms=processing_time,
        )
    
    def _normalize_signal(self, signal: np.ndarray) -> np.ndarray:
        max_amp = np.max(np.abs(signal))
        if max_amp > 0:
            signal = signal / max_amp
        
        if np.max(np.abs(signal)) > 0.99:
            self.logger.warning("Signal may be clipped")
        
        return signal
    
    def _calculate_quality_metrics(self, signal: np.ndarray) -> AudioQualityMetrics:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            rms = float(np.sqrt(np.mean(signal ** 2)))
            
            reference = 2e-5
            if rms > 0:
                db_level = float(20 * np.log10(rms / reference))
            else:
                db_level = -np.inf
            
            db_level = max(0, min(120, db_level))
            
            if len(signal) >= self.settings.n_fft:
                zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=signal)))
                
                S = np.abs(librosa.stft(signal, n_fft=self.settings.n_fft, hop_length=self.settings.hop_length))
                spectral_flatness = float(np.mean(librosa.feature.spectral_flatness(S=S)))
            else:
                zcr = 0.0
                spectral_flatness = 0.5
            
            peak_amplitude = float(np.max(np.abs(signal)))
            
            is_silent = rms < 1e-5 or db_level < 30
            is_clipped = peak_amplitude >= 0.99
            
            if is_silent:
                quality_score = 0.0
            elif is_clipped:
                quality_score = 0.3
            else:
                db_factor = min(1.0, db_level / 80)
                flatness_factor = 1.0 - spectral_flatness
                quality_score = 0.5 * db_factor + 0.5 * flatness_factor
            
            snr_estimate = self._estimate_snr(signal)
        
        return AudioQualityMetrics(
            rms=rms,
            db_level=db_level,
            snr_estimate=snr_estimate,
            peak_amplitude=peak_amplitude,
            zero_crossing_rate=zcr,
            spectral_flatness=spectral_flatness,
            is_silent=is_silent,
            is_clipped=is_clipped,
            quality_score=quality_score,
        )
    
    def _estimate_snr(self, signal: np.ndarray) -> float:
        if len(signal) < 1000:
            return 0.0
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            try:
                S = librosa.stft(signal, n_fft=self.settings.n_fft, hop_length=self.settings.hop_length)
                magnitude = np.abs(S)
                
                noise_floor = np.percentile(magnitude, 10)
                signal_power = np.mean(magnitude ** 2)
                noise_power = np.mean((np.clip(magnitude - noise_floor, 0, None)) ** 2)
                
                if noise_power > 0:
                    snr = 10 * np.log10(signal_power / noise_power)
                else:
                    snr = 20.0
                
                return float(np.clip(snr, 0, 60))
            except Exception:
                return 10.0
    
    def _validate_file(self, file_path: str) -> None:
        path = Path(file_path)
        
        if not path.exists():
            raise AudioException(
                error_code=ErrorCode.AUDIO_READ_ERROR,
                message=f"Audio file not found: {file_path}",
                file_path=file_path,
            )
        
        if not path.is_file():
            raise AudioException(
                error_code=ErrorCode.AUDIO_READ_ERROR,
                message=f"Path is not a file: {file_path}",
                file_path=file_path,
            )
        
        file_size = path.stat().st_size
        if file_size > self._max_file_size_bytes:
            raise AudioException(
                error_code=ErrorCode.AUDIO_FILE_TOO_LARGE,
                message=f"File too large. Size: {file_size / (1024*1024):.2f}MB, "
                       f"Max: {self.settings.max_file_size_mb}MB",
                file_path=file_path,
                details={
                    "file_size_mb": file_size / (1024 * 1024),
                    "max_size_mb": self.settings.max_file_size_mb,
                },
            )
        
        file_ext = path.suffix.lower()
        if file_ext and file_ext not in self._supported_formats:
            raise AudioException(
                error_code=ErrorCode.AUDIO_FORMAT_ERROR,
                message=f"Unsupported format: {file_ext}. "
                       f"Supported: {self._supported_formats}",
                file_path=file_path,
                details={
                    "extension": file_ext,
                    "supported": list(self._supported_formats),
                },
            )
    
    @staticmethod
    def calculate_rms(signal: np.ndarray) -> float:
        return float(np.sqrt(np.mean(signal ** 2)))
    
    @staticmethod
    def rms_to_db(rms: float, reference: float = 2e-5) -> float:
        if rms <= 0:
            return -np.inf
        return float(20 * np.log10(rms / reference))
    
    @property
    def supported_formats(self) -> List[str]:
        return list(self._supported_formats)
    
    @property
    def max_file_size_mb(self) -> int:
        return self.settings.max_file_size_mb
