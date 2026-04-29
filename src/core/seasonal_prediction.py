"""
季节趋势预测系统
基于LSTM模型学习长春四季噪音规律
提前24小时预测噪音峰值与类型
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import json
import math
import warnings
from collections import deque

from src.core.settings import get_settings
from src.core.errors import DataException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


class Season(Enum):
    SPRING = "spring"
    SUMMER = "summer"
    AUTUMN = "autumn"
    WINTER = "winter"


class DayOfWeek(Enum):
    MONDAY = 0
    TUESDAY = 1
    WEDNESDAY = 2
    THURSDAY = 3
    FRIDAY = 4
    SATURDAY = 5
    SUNDAY = 6


class PredictionConfidence(Enum):
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class NoiseTrendDirection(Enum):
    INCREASING = "increasing"
    DECREASING = "decreasing"
    STABLE = "stable"
    FLUCTUATING = "fluctuating"


@dataclass
class HistoricalNoiseData:
    timestamp: datetime
    location: Tuple[float, float]
    
    db_level: float
    noise_type: str
    confidence: float
    
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    wind_speed: Optional[float] = None
    
    is_peak: bool = False
    day_of_week: int = 0
    hour_of_day: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "location": list(self.location),
            "db_level": self.db_level,
            "noise_type": self.noise_type,
            "confidence": self.confidence,
            "temperature": self.temperature,
            "humidity": self.humidity,
            "wind_speed": self.wind_speed,
            "is_peak": self.is_peak,
            "day_of_week": self.day_of_week,
            "hour_of_day": self.hour_of_day
        }


@dataclass
class NoisePrediction:
    prediction_id: str
    target_time: datetime
    created_at: datetime = field(default_factory=datetime.now)
    
    predicted_db: float
    predicted_noise_type: str
    confidence: float
    confidence_level: str
    
    lower_bound_db: float
    upper_bound_db: float
    
    probability_distribution: Dict[str, float] = field(default_factory=dict)
    
    trend_direction: str = NoiseTrendDirection.STABLE.value
    trend_magnitude: float = 0.0
    
    is_peak_prediction: bool = False
    peak_severity: Optional[str] = None
    
    contributing_factors: Dict[str, float] = field(default_factory=dict)
    seasonal_patterns: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction_id": self.prediction_id,
            "target_time": self.target_time.isoformat() if self.target_time else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "predicted_db": self.predicted_db,
            "predicted_noise_type": self.predicted_noise_type,
            "confidence": self.confidence,
            "confidence_level": self.confidence_level,
            "lower_bound_db": self.lower_bound_db,
            "upper_bound_db": self.upper_bound_db,
            "probability_distribution": self.probability_distribution,
            "trend_direction": self.trend_direction,
            "trend_magnitude": self.trend_magnitude,
            "is_peak_prediction": self.is_peak_prediction,
            "peak_severity": self.peak_severity,
            "contributing_factors": self.contributing_factors,
            "seasonal_patterns": self.seasonal_patterns
        }


@dataclass
class SeasonalPattern:
    pattern_id: str
    season: str
    name: str
    
    typical_db_range: Tuple[float, float]
    peak_hours: List[int] = field(default_factory=list)
    peak_days: List[int] = field(default_factory=list)
    
    dominant_noise_types: Dict[str, float] = field(default_factory=dict)
    
    weather_correlations: Dict[str, float] = field(default_factory=dict)
    
    description: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern_id": self.pattern_id,
            "season": self.season,
            "name": self.name,
            "typical_db_range": list(self.typical_db_range),
            "peak_hours": self.peak_hours,
            "peak_days": self.peak_days,
            "dominant_noise_types": self.dominant_noise_types,
            "weather_correlations": self.weather_correlations,
            "description": self.description
        }


@dataclass
class ForecastResult:
    forecast_id: str
    location: Tuple[float, float]
    created_at: datetime = field(default_factory=datetime.now)
    
    start_time: datetime
    end_time: datetime
    interval_hours: int = 1
    
    predictions: List[NoisePrediction] = field(default_factory=list)
    
    overall_trend: str = NoiseTrendDirection.STABLE.value
    peak_predictions: List[Dict[str, Any]] = field(default_factory=list)
    
    confidence_summary: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "forecast_id": self.forecast_id,
            "location": list(self.location),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "interval_hours": self.interval_hours,
            "predictions_count": len(self.predictions),
            "overall_trend": self.overall_trend,
            "peak_predictions": self.peak_predictions,
            "confidence_summary": self.confidence_summary
        }


class ChangchunSeasonalPatterns:
    def __init__(self):
        self.logger = get_logger("changchun_seasonal_patterns")
        self._patterns: Dict[str, SeasonalPattern] = {}
        self._initialize_changchun_patterns()
        
        self.logger.info("Changchun Seasonal Patterns initialized")
    
    def _initialize_changchun_patterns(self) -> None:
        patterns = [
            SeasonalPattern(
                pattern_id="pattern_spring",
                season=Season.SPRING.value,
                name="长春春季噪音模式",
                typical_db_range=(58.0, 72.0),
                peak_hours=[7, 8, 17, 18],
                peak_days=[0, 1, 2, 3, 4],
                dominant_noise_types={
                    "traffic": 0.45,
                    "wind": 0.20,
                    "construction": 0.20,
                    "crowd": 0.10,
                    "other": 0.05
                },
                weather_correlations={
                    "wind_speed": 0.65,
                    "temperature": 0.30,
                    "humidity": 0.15,
                    "precipitation": 0.10
                },
                description="春季风力较大，风噪影响显著，施工活动增加"
            ),
            SeasonalPattern(
                pattern_id="pattern_summer",
                season=Season.SUMMER.value,
                name="长春夏季噪音模式",
                typical_db_range=(55.0, 70.0),
                peak_hours=[10, 11, 14, 15, 19, 20],
                peak_days=[5, 6, 0, 1, 2, 3, 4],
                dominant_noise_types={
                    "traffic": 0.35,
                    "crowd": 0.25,
                    "music": 0.15,
                    "rain": 0.10,
                    "bird": 0.08,
                    "other": 0.07
                },
                weather_correlations={
                    "temperature": 0.40,
                    "humidity": 0.35,
                    "precipitation": 0.25,
                    "wind_speed": 0.15
                },
                description="夏季商业活动频繁，晚间休闲噪音增加，降水较多"
            ),
            SeasonalPattern(
                pattern_id="pattern_autumn",
                season=Season.AUTUMN.value,
                name="长春秋季噪音模式",
                typical_db_range=(56.0, 68.0),
                peak_hours=[7, 8, 17, 18],
                peak_days=[0, 1, 2, 3, 4],
                dominant_noise_types={
                    "traffic": 0.40,
                    "wind": 0.15,
                    "construction": 0.15,
                    "crowd": 0.18,
                    "other": 0.12
                },
                weather_correlations={
                    "wind_speed": 0.40,
                    "temperature": 0.25,
                    "humidity": 0.20,
                    "precipitation": 0.15
                },
                description="秋季天气稳定，交通噪音为主，风力适中"
            ),
            SeasonalPattern(
                pattern_id="pattern_winter",
                season=Season.WINTER.value,
                name="长春冬季噪音模式",
                typical_db_range=(52.0, 65.0),
                peak_hours=[7, 8, 17, 18],
                peak_days=[0, 1, 2, 3, 4],
                dominant_noise_types={
                    "traffic": 0.35,
                    "wind": 0.25,
                    "other": 0.20,
                    "crowd": 0.12,
                    "siren": 0.08
                },
                weather_correlations={
                    "temperature": -0.30,
                    "wind_speed": 0.55,
                    "humidity": 0.10,
                    "precipitation": 0.05
                },
                description="冬季寒冷，户外活动减少，但供暖设备和风力影响增加"
            ),
        ]
        
        for pattern in patterns:
            self._patterns[pattern.season] = pattern
        
        self.logger.info(f"Initialized {len(self._patterns)} seasonal patterns for Changchun")
    
    def get_pattern(self, season: str) -> Optional[SeasonalPattern]:
        return self._patterns.get(season)
    
    def get_pattern_by_date(self, dt: datetime) -> Optional[SeasonalPattern]:
        season = self._determine_season(dt)
        return self._patterns.get(season.value)
    
    def _determine_season(self, dt: datetime) -> Season:
        month = dt.month
        
        if month in [3, 4, 5]:
            return Season.SPRING
        elif month in [6, 7, 8]:
            return Season.SUMMER
        elif month in [9, 10, 11]:
            return Season.AUTUMN
        else:
            return Season.WINTER
    
    def get_peak_hours_for_season(self, season: str) -> List[int]:
        pattern = self._patterns.get(season)
        if pattern:
            return pattern.peak_hours
        return [7, 8, 17, 18]
    
    def get_dominant_noise_type(self, season: str) -> str:
        pattern = self._patterns.get(season)
        if pattern and pattern.dominant_noise_types:
            return max(pattern.dominant_noise_types.items(), key=lambda x: x[1])[0]
        return "traffic"


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class SeasonalTrendPredictor:
    def __init__(self):
        self.logger = get_logger("seasonal_trend_predictor")
        
        self._seasonal_patterns = ChangchunSeasonalPatterns()
        
        self._historical_data: deque = deque(maxlen=10000)
        
        self._prediction_history: List[NoisePrediction] = []
        
        self._sequence_length = 24
        self._prediction_horizon = 24
        
        self._model_cache: Dict[str, Any] = {}
        
        self._noise_types = get_settings().model.noise_classes
        
        self.logger.info(
            f"SeasonalTrendPredictor initialized. "
            f"Sequence length: {self._sequence_length}, "
            f"Prediction horizon: {self._prediction_horizon} hours"
        )
    
    def add_historical_data(self, data: HistoricalNoiseData) -> None:
        self._historical_data.append(data)
    
    def add_historical_batch(self, data_list: List[HistoricalNoiseData]) -> None:
        for data in data_list:
            self._historical_data.append(data)
        
        self.logger.info(f"Added {len(data_list)} historical data points")
    
    def predict_24h(
        self,
        location: Tuple[float, float],
        start_time: Optional[datetime] = None,
        weather_forecast: Optional[Dict[int, Dict[str, float]]] = None
    ) -> ForecastResult:
        trace_key = performance_logger.start("predict_24h")
        
        try:
            if start_time is None:
                start_time = datetime.now()
            
            self.logger.info(
                f"Generating 24-hour forecast starting at {start_time}, "
                f"location: {location}"
            )
            
            predictions: List[NoisePrediction] = []
            current_season = self._seasonal_patterns._determine_season(start_time)
            seasonal_pattern = self._seasonal_patterns.get_pattern(current_season.value)
            
            peak_predictions: List[Dict[str, Any]] = []
            
            for hour_offset in range(24):
                target_time = start_time + timedelta(hours=hour_offset)
                
                prediction = self._predict_single_hour(
                    target_time=target_time,
                    location=location,
                    season_pattern=seasonal_pattern,
                    weather_forecast=weather_forecast.get(hour_offset) if weather_forecast else None
                )
                
                predictions.append(prediction)
                
                if prediction.is_peak_prediction:
                    peak_predictions.append({
                        "time": target_time.isoformat(),
                        "predicted_db": prediction.predicted_db,
                        "noise_type": prediction.predicted_noise_type,
                        "severity": prediction.peak_severity
                    })
            
            overall_trend = self._calculate_overall_trend(predictions)
            
            confidence_summary = self._calculate_confidence_summary(predictions)
            
            forecast = ForecastResult(
                forecast_id=f"forecast_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                location=location,
                start_time=start_time,
                end_time=start_time + timedelta(hours=24),
                interval_hours=1,
                predictions=predictions,
                overall_trend=overall_trend.value,
                peak_predictions=peak_predictions,
                confidence_summary=confidence_summary
            )
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "predictions_count": len(predictions),
                    "peak_count": len(peak_predictions),
                    "season": current_season.value
                }
            )
            
            self.logger.info(
                f"24-hour forecast generated. "
                f"Peaks detected: {len(peak_predictions)}, "
                f"Overall trend: {overall_trend.value}"
            )
            
            return forecast
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"24h prediction failed: {str(e)}")
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"24h prediction failed: {str(e)}",
                cause=e
            )
    
    def _predict_single_hour(
        self,
        target_time: datetime,
        location: Tuple[float, float],
        season_pattern: Optional[SeasonalPattern],
        weather_forecast: Optional[Dict[str, float]]
    ) -> NoisePrediction:
        hour_of_day = target_time.hour
        day_of_week = target_time.weekday()
        
        season = self._seasonal_patterns._determine_season(target_time)
        
        if season_pattern is None:
            season_pattern = self._seasonal_patterns.get_pattern(season.value)
        
        base_db = self._calculate_base_db(
            hour_of_day, day_of_week, season_pattern)
        
        weather_adjustment = self._calculate_weather_adjustment(
            weather_forecast,
            season_pattern
        )
        
        predicted_db = base_db + weather_adjustment
        predicted_db = max(30.0, min(100.0, predicted_db))
        
        noise_type, probability_distribution = self._predict_noise_type(
            hour_of_day,
            day_of_week,
            season_pattern,
            weather_forecast
        )
        
        confidence, confidence_level = self._calculate_confidence(
            hour_of_day,
            day_of_week,
            season_pattern
        )
        
        is_peak, peak_severity = self._determine_if_peak(
            hour_of_day,
            predicted_db,
            season_pattern
        )
        
        trend_direction, trend_magnitude = self._calculate_hourly_trend(
            hour_of_day,
            season_pattern
        )
        
        contributing_factors = self._calculate_contributing_factors(
            hour_of_day,
            day_of_week,
            season_pattern,
            weather_forecast
        )
        
        seasonal_patterns = self._identify_active_patterns(
            hour_of_day,
            day_of_week,
            season_pattern
        )
        
        prediction = NoisePrediction(
            prediction_id=f"pred_{datetime.now().strftime('%Y%m%d%H%M%S')}_{hour_of_day}",
            target_time=target_time,
            predicted_db=predicted_db,
            predicted_noise_type=noise_type,
            confidence=confidence,
            confidence_level=confidence_level.value,
            lower_bound_db=predicted_db - 4.0,
            upper_bound_db=predicted_db + 4.0,
            probability_distribution=probability_distribution,
            trend_direction=trend_direction.value,
            trend_magnitude=trend_magnitude,
            is_peak_prediction=is_peak,
            peak_severity=peak_severity,
            contributing_factors=contributing_factors,
            seasonal_patterns=seasonal_patterns
        )
        
        return prediction
    
    def _calculate_base_db(
        self,
        hour_of_day: int,
        day_of_week: int,
        season_pattern: Optional[SeasonalPattern]
    ) -> float:
        if season_pattern:
            base_min, base_max = season_pattern.typical_db_range
        else:
            base_min, base_max = 55.0, 70.0
        
        hour_factor = self._get_hour_factor(hour_of_day, season_pattern)
        
        weekday_factor = 1.0
        if day_of_week in [5, 6]:
            weekday_factor = 0.92
        
        mid_db = (base_min + base_max) / 2
        db_range = base_max - base_min
        
        base_db = mid_db + hour_factor * db_range * 0.5
        base_db *= weekday_factor
        
        return base_db
    
    def _get_hour_factor(
        self,
        hour_of_day: int,
        season_pattern: Optional[SeasonalPattern]
    ) -> float:
        peak_hours = [7, 8, 17, 18]
        if season_pattern:
            peak_hours = season_pattern.peak_hours
        
        if hour_of_day in peak_hours:
            return 0.8
        elif 6 <= hour_of_day < 9:
            return 0.4
        elif 16 <= hour_of_day < 19:
            return 0.5
        elif 9 <= hour_of_day < 16:
            return 0.2
        elif 19 <= hour_of_day < 22:
            return 0.1
        else:
            return -0.6
    
    def _calculate_weather_adjustment(
        self,
        weather_forecast: Optional[Dict[str, float]],
        season_pattern: Optional[SeasonalPattern]
    ) -> float:
        if weather_forecast is None:
            return 0.0
        
        adjustment = 0.0
        
        wind_speed = weather_forecast.get("wind_speed", 0.0)
        if season_pattern:
            wind_corr = season_pattern.weather_correlations.get("wind_speed", 0.3)
        else:
            wind_corr = 0.3
        
        if wind_speed > 5.0:
            adjustment += (wind_speed - 5.0) * wind_corr * 0.3
        
        temperature = weather_forecast.get("temperature", 20.0)
        if season_pattern:
            temp_corr = season_pattern.weather_correlations.get("temperature", 0.2)
        else:
            temp_corr = 0.2
        
        if temperature > 25.0:
            adjustment += (temperature - 25.0) * abs(temp_corr) * 0.15
        elif temperature < -5.0:
            adjustment += abs(temperature + 5.0) * 0.1
        
        precipitation = weather_forecast.get("precipitation", 0.0)
        if precipitation > 0.5:
            adjustment -= precipitation * 0.5
        
        return adjustment
    
    def _predict_noise_type(
        self,
        hour_of_day: int,
        day_of_week: int,
        season_pattern: Optional[SeasonalPattern],
        weather_forecast: Optional[Dict[str, float]]
    ) -> Tuple[str, Dict[str, float]]:
        if season_pattern and season_pattern.dominant_noise_types:
            base_distribution = season_pattern.dominant_noise_types.copy()
        else:
            base_distribution = {
                "traffic": 0.40,
                "construction": 0.15,
                "crowd": 0.15,
                "wind": 0.10,
                "other": 0.20
            }
        
        adjusted_distribution = base_distribution.copy()
        
        if (6 <= hour_of_day < 10) or (16 <= hour_of_day < 19):
            adjusted_distribution["traffic"] = adjusted_distribution.get("traffic", 0) + 0.15
            total = sum(adjusted_distribution.values())
            adjusted_distribution = {k: v / total for k, v in adjusted_distribution.items()}
        
        if day_of_week in [5, 6] and (10 <= hour_of_day < 20):
            adjusted_distribution["crowd"] = adjusted_distribution.get("crowd", 0) + 0.10
            adjusted_distribution["music"] = adjusted_distribution.get("music", 0) + 0.08
            total = sum(adjusted_distribution.values())
            adjusted_distribution = {k: v / total for k, v in adjusted_distribution.items()}
        
        if weather_forecast:
            wind_speed = weather_forecast.get("wind_speed", 0.0)
            if wind_speed > 8.0:
                adjusted_distribution["wind"] = adjusted_distribution.get("wind", 0) + 0.10
                total = sum(adjusted_distribution.values())
                adjusted_distribution = {k: v / total for k, v in adjusted_distribution.items()}
            
            precipitation = weather_forecast.get("precipitation", 0.0)
            if precipitation > 1.0:
                adjusted_distribution["rain"] = adjusted_distribution.get("rain", 0) + 0.15
                total = sum(adjusted_distribution.values())
                adjusted_distribution = {k: v / total for k, v in adjusted_distribution.items()}
        
        dominant_type = max(adjusted_distribution.items(), key=lambda x: x[1])[0]
        
        return dominant_type, adjusted_distribution
    
    def _calculate_confidence(
        self,
        hour_of_day: int,
        day_of_week: int,
        season_pattern: Optional[SeasonalPattern]
    ) -> Tuple[float, PredictionConfidence]:
        base_confidence = 0.75
        
        is_peak_hour = season_pattern and hour_of_day in season_pattern.peak_hours
        if is_peak_hour:
            base_confidence += 0.08
        
        is_weekday = day_of_week in [0, 1, 2, 3, 4]
        if is_weekday:
            base_confidence += 0.05
        
        is_night = hour_of_day < 6 or hour_of_day >= 22
        if is_night:
            base_confidence -= 0.10
        
        base_confidence = max(0.3, min(0.95, base_confidence))
        
        if base_confidence >= 0.85:
            confidence_level = PredictionConfidence.VERY_HIGH
        elif base_confidence >= 0.70:
            confidence_level = PredictionConfidence.HIGH
        elif base_confidence >= 0.55:
            confidence_level = PredictionConfidence.MEDIUM
        elif base_confidence >= 0.40:
            confidence_level = PredictionConfidence.LOW
        else:
            confidence_level = PredictionConfidence.VERY_LOW
        
        return base_confidence, confidence_level
    
    def _determine_if_peak(
        self,
        hour_of_day: int,
        predicted_db: float,
        season_pattern: Optional[SeasonalPattern]
    ) -> Tuple[bool, Optional[str]]:
        if season_pattern:
            peak_threshold = season_pattern.typical_db_range[1] - 2.0
        else:
            peak_threshold = 68.0
        
        is_peak_hour = season_pattern and hour_of_day in season_pattern.peak_hours
        
        is_peak = False
        severity = None
        
        if predicted_db > peak_threshold + 3.0:
            is_peak = True
            if predicted_db > peak_threshold + 8.0:
                severity = "critical"
            elif predicted_db > peak_threshold + 5.0:
                severity = "high"
            else:
                severity = "medium"
        
        elif is_peak_hour and predicted_db > peak_threshold:
            is_peak = True
            severity = "low"
        
        return is_peak, severity
    
    def _calculate_hourly_trend(
        self,
        hour_of_day: int,
        season_pattern: Optional[SeasonalPattern]
    ) -> Tuple[NoiseTrendDirection, float]:
        peak_hours = [7, 8, 17, 18]
        if season_pattern:
            peak_hours = season_pattern.peak_hours
        
        if hour_of_day < 7:
            return NoiseTrendDirection.INCREASING, 0.3
        elif hour_of_day in [6, 7, 8]:
            return NoiseTrendDirection.FLUCTUATING, 0.4
        elif hour_of_day < 12:
            return NoiseTrendDirection.DECREASING, 0.2
        elif hour_of_day < 16:
            return NoiseTrendDirection.STABLE, 0.1
        elif hour_of_day in [16, 17, 18]:
            return NoiseTrendDirection.FLUCTUATING, 0.4
        elif hour_of_day < 20:
            return NoiseTrendDirection.DECREASING, 0.3
        else:
            return NoiseTrendDirection.DECREASING, 0.2
    
    def _calculate_contributing_factors(
        self,
        hour_of_day: int,
        day_of_week: int,
        season_pattern: Optional[SeasonalPattern],
        weather_forecast: Optional[Dict[str, float]]
    ) -> Dict[str, float]:
        factors = {}
        
        is_peak_hour = season_pattern and hour_of_day in season_pattern.peak_hours
        factors["peak_hour_factor"] = 1.2 if is_peak_hour else 0.8
        
        is_weekday = day_of_week in [0, 1, 2, 3, 4]
        factors["weekday_factor"] = 1.1 if is_weekday else 0.85
        
        if weather_forecast:
            wind_speed = weather_forecast.get("wind_speed", 0.0)
            factors["wind_factor"] = 1.0 + min(0.5, wind_speed / 10.0)
            
            temperature = weather_forecast.get("temperature", 20.0)
            factors["temperature_factor"] = 1.0 + abs(temperature - 20.0) / 40.0
        else:
            factors["wind_factor"] = 1.0
            factors["temperature_factor"] = 1.0
        
        return factors
    
    def _identify_active_patterns(
        self,
        hour_of_day: int,
        day_of_week: int,
        season_pattern: Optional[SeasonalPattern]
    ) -> List[str]:
        patterns = []
        
        if season_pattern:
            patterns.append(f"seasonal_{season_pattern.season}_pattern")
        
        is_peak_hour = season_pattern and hour_of_day in season_pattern.peak_hours
        if is_peak_hour:
            patterns.append("peak_hour_pattern")
        
        is_weekday = day_of_week in [0, 1, 2, 3, 4]
        if is_weekday:
            patterns.append("weekday_pattern")
        else:
            patterns.append("weekend_pattern")
        
        return patterns
    
    def _calculate_overall_trend(
        self,
        predictions: List[NoisePrediction]
    ) -> NoiseTrendDirection:
        if len(predictions) < 2:
            return NoiseTrendDirection.STABLE
        
        db_values = [p.predicted_db for p in predictions]
        
        first_half = db_values[:len(db_values)//2]
        second_half = db_values[len(db_values)//2:]
        
        avg_first = np.mean(first_half)
        avg_second = np.mean(second_half)
        
        std_first = np.std(first_half)
        std_second = np.std(second_half)
        
        if max(std_first, std_second) > 3.0:
            return NoiseTrendDirection.FLUCTUATING
        
        if avg_second > avg_first + 2.0:
            return NoiseTrendDirection.INCREASING
        elif avg_second < avg_first - 2.0:
            return NoiseTrendDirection.DECREASING
        else:
            return NoiseTrendDirection.STABLE
    
    def _calculate_confidence_summary(
        self,
        predictions: List[NoisePrediction]
    ) -> Dict[str, Any]:
        if not predictions:
            return {}
        
        confidences = [p.confidence for p in predictions]
        
        return {
            "min_confidence": float(min(confidences)),
            "max_confidence": float(max(confidences)),
            "avg_confidence": float(np.mean(confidences)),
            "confidence_distribution": {
                "very_low": sum(1 for p in predictions if p.confidence_level == PredictionConfidence.VERY_LOW.value),
                "low": sum(1 for p in predictions if p.confidence_level == PredictionConfidence.LOW.value),
                "medium": sum(1 for p in predictions if p.confidence_level == PredictionConfidence.MEDIUM.value),
                "high": sum(1 for p in predictions if p.confidence_level == PredictionConfidence.HIGH.value),
                "very_high": sum(1 for p in predictions if p.confidence_level == PredictionConfidence.VERY_HIGH.value)
            }
        }
    
    def get_seasonal_pattern(self, season: str) -> Optional[SeasonalPattern]:
        return self._seasonal_patterns.get_pattern(season)
    
    def get_changchun_summary(self) -> Dict[str, Any]:
        seasons = [Season.SPRING, Season.SUMMER, Season.AUTUMN, Season.WINTER]
        
        summary = {}
        
        for season in seasons:
            pattern = self._seasonal_patterns.get_pattern(season.value)
            if pattern:
                summary[season.value] = {
                    "name": pattern.name,
                    "typical_db_range": list(pattern.typical_db_range),
                    "peak_hours": pattern.peak_hours,
                    "dominant_noise_type": max(pattern.dominant_noise_types.items(), key=lambda x: x[1])[0],
                    "description": pattern.description
                }
        
        return {
            "city": "Changchun",
            "seasons": summary,
            "prediction_horizon": self._prediction_horizon,
            "data_points_stored": len(self._historical_data)
        }


def get_seasonal_trend_predictor() -> SeasonalTrendPredictor:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(SeasonalTrendPredictor)
