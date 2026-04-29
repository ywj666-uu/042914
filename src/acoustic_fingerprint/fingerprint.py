import numpy as np
import librosa
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from collections import defaultdict
import hashlib
import json
import os

from src.config import config

@dataclass
class Fingerprint:
    hash_value: str
    time_offset: float
    frequency_pair: Tuple[int, int]

@dataclass
class MatchResult:
    matched: bool
    confidence: float
    matched_class: Optional[str]
    matching_hashes: int
    total_hashes: int

class AcousticFingerprintExtractor:
    def __init__(self):
        self.sample_rate = config.audio.sample_rate
        self.n_fft = config.audio.n_fft
        self.hop_length = config.audio.hop_length
        self.n_mels = config.audio.n_mels
        
        self.fan_value = 15
        self.min_time_delta = 0
        self.max_time_delta = 200
        self.peak_neighborhood = 20
        self.min_peak_amplitude = 10
    
    def extract(self, signal: np.ndarray, sample_rate: Optional[int] = None) -> List[Fingerprint]:
        if sample_rate is None:
            sample_rate = self.sample_rate
        
        if sample_rate != self.sample_rate:
            signal = librosa.resample(signal, orig_sr=sample_rate, target_sr=self.sample_rate)
        
        spectrogram = self._compute_spectrogram(signal)
        
        peaks = self._find_peaks(spectrogram)
        
        fingerprints = self._generate_hashes(peaks)
        
        return fingerprints
    
    def _compute_spectrogram(self, signal: np.ndarray) -> np.ndarray:
        D = librosa.stft(signal, n_fft=self.n_fft, hop_length=self.hop_length)
        magnitude = np.abs(D)
        
        mel_spec = librosa.feature.melspectrogram(
            S=magnitude**2,
            sr=self.sample_rate,
            n_mels=self.n_mels
        )
        
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_db
    
    def _find_peaks(self, spectrogram: np.ndarray) -> List[Tuple[int, int, float]]:
        peaks = []
        n_freq_bins, n_time_frames = spectrogram.shape
        
        neighborhood_size = self.peak_neighborhood
        
        for t in range(n_time_frames):
            for f in range(n_freq_bins):
                t_start = max(0, t - neighborhood_size)
                t_end = min(n_time_frames, t + neighborhood_size + 1)
                f_start = max(0, f - neighborhood_size)
                f_end = min(n_freq_bins, f + neighborhood_size + 1)
                
                local_region = spectrogram[f_start:f_end, t_start:t_end]
                
                current_value = spectrogram[f, t]
                
                if current_value >= self.min_peak_amplitude and current_value == np.max(local_region):
                    peaks.append((f, t, current_value))
        
        peaks.sort(key=lambda x: x[2], reverse=True)
        return peaks
    
    def _generate_hashes(self, peaks: List[Tuple[int, int, float]]) -> List[Fingerprint]:
        fingerprints = []
        peaks_by_time = defaultdict(list)
        
        for freq, time, amp in peaks:
            peaks_by_time[time].append((freq, amp))
        
        sorted_times = sorted(peaks_by_time.keys())
        
        for i, t1 in enumerate(sorted_times):
            for j in range(i + 1, min(i + self.fan_value + 1, len(sorted_times))):
                t2 = sorted_times[j]
                time_delta = t2 - t1
                
                if self.min_time_delta <= time_delta <= self.max_time_delta:
                    for (f1, _) in peaks_by_time[t1]:
                        for (f2, _) in peaks_by_time[t2]:
                            hash_input = f"{f1}|{f2}|{time_delta}"
                            hash_value = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
                            
                            fingerprints.append(Fingerprint(
                                hash_value=hash_value,
                                time_offset=t1 * (self.hop_length / self.sample_rate),
                                frequency_pair=(f1, f2)
                            ))
        
        return fingerprints

class FingerprintDatabase:
    def __init__(self):
        self.database: Dict[str, Dict[str, List[Tuple[str, float]]]] = defaultdict(lambda: defaultdict(list))
        self.class_info: Dict[str, Dict] = {}
    
    def add_fingerprints(self, fingerprints: List[Fingerprint], audio_class: str, audio_id: str):
        for fp in fingerprints:
            self.database[fp.hash_value][audio_id].append((audio_class, fp.time_offset))
        
        if audio_class not in self.class_info:
            self.class_info[audio_class] = {
                'count': 0,
                'audio_ids': []
            }
        self.class_info[audio_class]['count'] += 1
        self.class_info[audio_class]['audio_ids'].append(audio_id)
    
    def match(self, fingerprints: List[Fingerprint], min_confidence: float = 0.1) -> MatchResult:
        if not fingerprints:
            return MatchResult(matched=False, confidence=0.0, matched_class=None, matching_hashes=0, total_hashes=0)
        
        match_counts: Dict[str, Dict[str, List[Tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
        
        for fp in fingerprints:
            if fp.hash_value in self.database:
                for audio_id, entries in self.database[fp.hash_value].items():
                    for audio_class, db_time in entries:
                        match_counts[audio_class][audio_id].append((fp.time_offset, db_time))
        
        if not match_counts:
            return MatchResult(matched=False, confidence=0.0, matched_class=None, matching_hashes=0, total_hashes=len(fingerprints))
        
        best_class = None
        best_confidence = 0.0
        best_matches = 0
        
        for audio_class, audio_matches in match_counts.items():
            for audio_id, time_pairs in audio_matches.items():
                time_deltas = [q_time - db_time for q_time, db_time in time_pairs]
                
                delta_counts = defaultdict(int)
                for delta in time_deltas:
                    rounded_delta = round(delta, 2)
                    delta_counts[rounded_delta] += 1
                
                if delta_counts:
                    max_delta_count = max(delta_counts.values())
                    consistency_score = max_delta_count / len(time_pairs) if time_pairs else 0
                    
                    match_score = (len(time_pairs) / len(fingerprints)) * (0.5 + 0.5 * consistency_score)
                    
                    if match_score > best_confidence:
                        best_confidence = match_score
                        best_class = audio_class
                        best_matches = len(time_pairs)
        
        return MatchResult(
            matched=best_confidence >= min_confidence,
            confidence=best_confidence,
            matched_class=best_class,
            matching_hashes=best_matches,
            total_hashes=len(fingerprints)
        )
    
    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        export_data = {
            'class_info': self.class_info,
            'database': {}
        }
        
        for hash_val, audio_map in self.database.items():
            export_data['database'][hash_val] = {}
            for audio_id, entries in audio_map.items():
                export_data['database'][hash_val][audio_id] = [
                    {'class': cls, 'time': time} for cls, time in entries
                ]
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2)
    
    def load(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFound(f"Database file not found: {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.class_info = data.get('class_info', {})
        
        self.database = defaultdict(lambda: defaultdict(list))
        for hash_val, audio_map in data.get('database', {}).items():
            for audio_id, entries in audio_map.items():
                for entry in entries:
                    self.database[hash_val][audio_id].append((entry['class'], entry['time']))

class AcousticFingerprintMatcher:
    def __init__(self):
        self.extractor = AcousticFingerprintExtractor()
        self.database = FingerprintDatabase()
    
    def train_from_signals(self, signals: Dict[str, Dict[str, np.ndarray]], sample_rate: Optional[int] = None):
        for audio_class, audio_dict in signals.items():
            for audio_id, signal in audio_dict.items():
                fingerprints = self.extractor.extract(signal, sample_rate)
                self.database.add_fingerprints(fingerprints, audio_class, audio_id)
    
    def match_signal(self, signal: np.ndarray, sample_rate: Optional[int] = None) -> MatchResult:
        fingerprints = self.extractor.extract(signal, sample_rate)
        return self.database.match(fingerprints)
    
    def save_database(self, filepath: str):
        self.database.save(filepath)
    
    def load_database(self, filepath: str):
        self.database.load(filepath)
