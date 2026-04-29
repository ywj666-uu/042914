import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from src.config import config

@dataclass
class StressAssessment:
    overall_stress_score: float
    stress_level: str
    contributing_factors: Dict[str, float]
    db_contribution: float
    noise_type_contribution: float
    duration_contribution: float
    time_of_day_factor: float
    health_recommendations: List[str]
    risk_indicators: List[str]

@dataclass
class HistoricalStressData:
    timestamps: List[datetime] = field(default_factory=list)
    stress_scores: List[float] = field(default_factory=list)
    noise_types: List[str] = field(default_factory=list)
    db_levels: List[float] = field(default_factory=list)
    
    def add_record(self, timestamp: datetime, stress_score: float, 
                   noise_type: str, db_level: float):
        self.timestamps.append(timestamp)
        self.stress_scores.append(stress_score)
        self.noise_types.append(noise_type)
        self.db_levels.append(db_level)

class StressEvaluator:
    def __init__(self):
        self.stress_factors = config.stress.stress_factors
        self.baseline_db = config.stress.baseline_db
        self.stress_levels = config.stress.stress_levels
        
        self.historical_data = HistoricalStressData()
        
        self.time_of_day_weights = {
            'night': 1.5,
            'morning': 1.2,
            'afternoon': 1.0,
            'evening': 1.3
        }
        
        self.health_guidelines = {
            'low': [
                '当前声环境质量良好，对心理健康影响较小',
                '建议继续保持当前环境状态'
            ],
            'medium': [
                '建议在噪音高峰时段使用隔音设备',
                '可进行短暂的放松活动缓解压力',
                '考虑在安静时段安排需要集中注意力的工作'
            ],
            'high': [
                '强烈建议使用主动降噪设备',
                '考虑临时迁移到更安静的环境',
                '建议进行压力管理和心理疏导',
                '如长期暴露，建议咨询专业医生'
            ]
        }
    
    def evaluate(self, noise_type: str, db_level: float, 
                 duration_minutes: float = 30.0,
                 time_of_day: Optional[str] = None,
                 timestamp: Optional[datetime] = None) -> StressAssessment:
        if time_of_day is None:
            time_of_day = self._determine_time_of_day(timestamp or datetime.now())
        
        db_factor = self._calculate_db_factor(db_level)
        
        type_factor = self.stress_factors.get(noise_type, self.stress_factors['other'])
        
        duration_factor = self._calculate_duration_factor(duration_minutes)
        
        time_factor = self.time_of_day_weights.get(time_of_day, 1.0)
        
        raw_stress = (
            db_factor * 0.4 +
            type_factor * 0.3 +
            duration_factor * 0.2
        ) * time_factor
        
        stress_score = min(1.0, max(0.0, raw_stress))
        
        stress_level = self._determine_stress_level(stress_score)
        
        contributing_factors = {
            'db_level': db_factor,
            'noise_type': type_factor,
            'duration': duration_factor,
            'time_of_day': time_factor
        }
        
        health_recommendations = self.health_guidelines.get(stress_level, [])
        
        risk_indicators = self._identify_risk_indicators(
            noise_type, db_level, duration_minutes, stress_level
        )
        
        assessment = StressAssessment(
            overall_stress_score=stress_score,
            stress_level=stress_level,
            contributing_factors=contributing_factors,
            db_contribution=db_factor,
            noise_type_contribution=type_factor,
            duration_contribution=duration_factor,
            time_of_day_factor=time_factor,
            health_recommendations=health_recommendations,
            risk_indicators=risk_indicators
        )
        
        self.historical_data.add_record(
            timestamp or datetime.now(),
            stress_score,
            noise_type,
            db_level
        )
        
        return assessment
    
    def _calculate_db_factor(self, db_level: float) -> float:
        if db_level <= self.baseline_db:
            return 0.1
        
        db_excess = db_level - self.baseline_db
        
        factor = 0.1 + (db_excess / 60.0) * 0.9
        
        return min(1.0, max(0.0, factor))
    
    def _calculate_duration_factor(self, duration_minutes: float) -> float:
        if duration_minutes <= 5:
            return 0.1
        elif duration_minutes <= 30:
            return 0.3 + (duration_minutes - 5) / 25 * 0.2
        elif duration_minutes <= 120:
            return 0.5 + (duration_minutes - 30) / 90 * 0.3
        else:
            return min(1.0, 0.8 + (duration_minutes - 120) / 240 * 0.2)
    
    def _determine_time_of_day(self, timestamp: datetime) -> str:
        hour = timestamp.hour
        
        if 22 <= hour or hour < 6:
            return 'night'
        elif 6 <= hour < 10:
            return 'morning'
        elif 10 <= hour < 17:
            return 'afternoon'
        else:
            return 'evening'
    
    def _determine_stress_level(self, stress_score: float) -> str:
        for level, (lower, upper) in self.stress_levels.items():
            if lower <= stress_score < upper:
                return level
        return 'high'
    
    def _identify_risk_indicators(self, noise_type: str, db_level: float,
                                   duration_minutes: float, stress_level: str) -> List[str]:
        indicators = []
        
        if db_level >= 85:
            indicators.append('噪音水平超过职业健康安全标准(85dB)')
        elif db_level >= 70:
            indicators.append('噪音水平可能干扰正常对话')
        
        high_impact_types = ['construction', 'siren', 'traffic']
        if noise_type in high_impact_types and db_level >= 75:
            indicators.append(f'高影响噪音类型: {noise_type}')
        
        if duration_minutes >= 120 and db_level >= 70:
            indicators.append('长时间暴露于中等以上噪音')
        
        hour = datetime.now().hour
        if 22 <= hour or hour < 6:
            if db_level >= 55:
                indicators.append('夜间噪音可能影响睡眠质量')
        
        return indicators
    
    def evaluate_batch(self, assessments: List[Dict[str, Any]]) -> List[StressAssessment]:
        results = []
        for assessment in assessments:
            result = self.evaluate(
                noise_type=assessment['noise_type'],
                db_level=assessment['db_level'],
                duration_minutes=assessment.get('duration_minutes', 30.0),
                time_of_day=assessment.get('time_of_day'),
                timestamp=assessment.get('timestamp')
            )
            results.append(result)
        return results
    
    def get_hourly_average(self, hours: int = 24) -> Dict[str, Any]:
        if not self.historical_data.stress_scores:
            return {'average_stress': 0.0, 'peak_stress': 0.0, 'data_points': 0}
        
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        recent_indices = [
            i for i, ts in enumerate(self.historical_data.timestamps)
            if ts >= cutoff_time
        ]
        
        if not recent_indices:
            return {'average_stress': 0.0, 'peak_stress': 0.0, 'data_points': 0}
        
        recent_stress = [self.historical_data.stress_scores[i] for i in recent_indices]
        
        return {
            'average_stress': np.mean(recent_stress),
            'peak_stress': np.max(recent_stress),
            'data_points': len(recent_stress),
            'time_range_hours': hours
        }
    
    def get_stress_trend(self, hours: int = 24) -> Dict[str, Any]:
        if not self.historical_data.stress_scores:
            return {'trend': 'no_data', 'change_rate': 0.0}
        
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        recent_indices = [
            i for i, ts in enumerate(self.historical_data.timestamps)
            if ts >= cutoff_time
        ]
        
        if len(recent_indices) < 2:
            return {'trend': 'insufficient_data', 'change_rate': 0.0}
        
        recent_stress = [self.historical_data.stress_scores[i] for i in recent_indices]
        
        first_half = recent_stress[:len(recent_stress)//2]
        second_half = recent_stress[len(recent_stress)//2:]
        
        avg_first = np.mean(first_half)
        avg_second = np.mean(second_half)
        
        if avg_first == 0:
            change_rate = 0.0
        else:
            change_rate = (avg_second - avg_first) / avg_first
        
        if change_rate > 0.1:
            trend = 'increasing'
        elif change_rate < -0.1:
            trend = 'decreasing'
        else:
            trend = 'stable'
        
        return {
            'trend': trend,
            'change_rate': change_rate,
            'average_first_half': avg_first,
            'average_second_half': avg_second
        }
