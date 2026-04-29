import numpy as np
import librosa
import soundfile as sf
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, asdict
from datetime import datetime
import os

from src.config import config

@dataclass
class AudioMetadata:
    timestamp: datetime
    location: tuple
    sensor_id: str
    duration: float
    sample_rate: int
    db_level: float
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data

class AudioCollector:
    def __init__(self, sensor_id: str, location: tuple = (0, 0)):
        self.sensor_id = sensor_id
        self.location = location
        self.sample_rate = config.audio.sample_rate
        self.duration = config.audio.duration
    
    def collect(self, simulate: bool = True, audio_file: Optional[str] = None) -> Dict[str, Any]:
        if simulate:
            return self._simulate_collection()
        elif audio_file:
            return self._load_from_file(audio_file)
        else:
            raise ValueError("Must either simulate or provide an audio file")
    
    def _simulate_collection(self) -> Dict[str, Any]:
        duration = self.duration
        samples = int(duration * self.sample_rate)
        
        noise_type = np.random.choice([
            'traffic', 'construction', 'crowd', 'wind', 'rain', 
            'bird', 'siren', 'music', 'other'
        ])
        
        if noise_type == 'traffic':
            signal = self._simulate_traffic(samples)
        elif noise_type == 'construction':
            signal = self._simulate_construction(samples)
        elif noise_type == 'crowd':
            signal = self._simulate_crowd(samples)
        elif noise_type == 'wind':
            signal = self._simulate_wind(samples)
        elif noise_type == 'rain':
            signal = self._simulate_rain(samples)
        elif noise_type == 'siren':
            signal = self._simulate_siren(samples)
        else:
            signal = np.random.randn(samples) * 0.5
        
        signal = librosa.util.normalize(signal)
        db_level = self._calculate_db(signal)
        
        metadata = AudioMetadata(
            timestamp=datetime.now(),
            location=self.location,
            sensor_id=self.sensor_id,
            duration=duration,
            sample_rate=self.sample_rate,
            db_level=db_level
        )
        
        return {
            'signal': signal,
            'metadata': metadata,
            'simulated_type': noise_type
        }
    
    def _simulate_traffic(self, samples: int) -> np.ndarray:
        t = np.linspace(0, self.duration, samples)
        engine_noise = np.random.randn(samples) * 0.3
        
        for i in range(np.random.randint(3, 8)):
            start = np.random.uniform(0, self.duration - 0.5)
            end = start + np.random.uniform(0.3, 1.0)
            mask = (t >= start) & (t <= end)
            
            freq = np.random.uniform(80, 250)
            vehicle_sound = np.sin(2 * np.pi * freq * t[mask]) * 0.2
            engine_noise[mask] += vehicle_sound
        
        return engine_noise
    
    def _simulate_construction(self, samples: int) -> np.ndarray:
        t = np.linspace(0, self.duration, samples)
        noise = np.random.randn(samples) * 0.4
        
        hammer_interval = np.random.uniform(0.3, 0.8)
        for i in range(int(self.duration / hammer_interval)):
            idx = int(i * hammer_interval * self.sample_rate)
            if idx < samples:
                noise[idx:idx+500] += np.random.randn(500) * 0.8
        
        drill_freq = np.random.uniform(50, 150)
        drill = np.sin(2 * np.pi * drill_freq * t) * 0.3
        noise += drill
        
        return noise
    
    def _simulate_crowd(self, samples: int) -> np.ndarray:
        noise = np.random.randn(samples) * 0.5
        
        for i in range(np.random.randint(5, 15)):
            start = int(np.random.uniform(0, samples - 1000))
            duration = int(np.random.uniform(500, 2000))
            freq = np.random.uniform(200, 800)
            t = np.linspace(0, duration/self.sample_rate, duration)
            voice = np.sin(2 * np.pi * freq * t) * np.random.uniform(0.1, 0.3)
            if start + duration <= samples:
                noise[start:start+duration] += voice
        
        return noise
    
    def _simulate_wind(self, samples: int) -> np.ndarray:
        noise = np.random.randn(samples) * 0.6
        wind = np.convolve(noise, np.ones(100)/100, mode='same')
        return wind * 0.8
    
    def _simulate_rain(self, samples: int) -> np.ndarray:
        noise = np.random.randn(samples) * 0.7
        
        for i in range(np.random.randint(100, 500)):
            idx = np.random.randint(0, samples)
            noise[idx:idx+50] += np.random.randn(50) * 0.5
        
        return noise
    
    def _simulate_siren(self, samples: int) -> np.ndarray:
        t = np.linspace(0, self.duration, samples)
        
        start_time = np.random.uniform(0, self.duration * 0.5)
        end_time = start_time + np.random.uniform(1, 2)
        
        mask = (t >= start_time) & (t <= end_time)
        
        siren = np.zeros(samples)
        freq_mod = 800 + 400 * np.sin(2 * np.pi * 2 * t[mask])
        siren[mask] = np.sin(2 * np.pi * np.cumsum(freq_mod) / self.sample_rate) * 0.5
        
        return siren
    
    def _load_from_file(self, audio_file: str) -> Dict[str, Any]:
        if not os.path.exists(audio_file):
            raise FileNotFoundError(f"Audio file not found: {audio_file}")
        
        signal, sr = librosa.load(audio_file, sr=self.sample_rate, mono=True)
        
        if len(signal) < self.sample_rate * self.duration:
            padding = np.zeros(int(self.sample_rate * self.duration) - len(signal))
            signal = np.concatenate([signal, padding])
        else:
            signal = signal[:int(self.sample_rate * self.duration)]
        
        db_level = self._calculate_db(signal)
        
        metadata = AudioMetadata(
            timestamp=datetime.now(),
            location=self.location,
            sensor_id=self.sensor_id,
            duration=self.duration,
            sample_rate=self.sample_rate,
            db_level=db_level
        )
        
        return {
            'signal': signal,
            'metadata': metadata,
            'source_file': audio_file
        }
    
    def _calculate_db(self, signal: np.ndarray) -> float:
        rms = np.sqrt(np.mean(signal ** 2))
        if rms == 0:
            return -np.inf
        db = 20 * np.log10(rms / 2e-5)
        return max(0, min(120, db))
    
    @staticmethod
    def calculate_rms(signal: np.ndarray) -> float:
        return np.sqrt(np.mean(signal ** 2))
    
    @staticmethod
    def rms_to_db(rms: float, reference: float = 2e-5) -> float:
        if rms <= 0:
            return -np.inf
        return 20 * np.log10(rms / reference)
