"""
环境自适应模块 - 根据温湿度动态调整噪音阈值
针对长春市复杂城市环境设计
"""

import json
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Callable
from collections import deque
from threading import RLock

import numpy as np

from src.core.settings import get_settings, EnvironmentAdaptiveSettings
from src.core.errors import DataException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


class TimePeriod(Enum):
    NIGHT = "night"
    MORNING_PEAK = "morning_peak"
    DAYTIME = "daytime"
    EVENING_PEAK = "evening_peak"
    UNKNOWN = "unknown"


class Season(Enum):
    SPRING = "spring"
    SUMMER = "summer"
    AUTUMN = "autumn"
    WINTER = "winter"


@dataclass
class EnvironmentData:
    timestamp: datetime = field(default_factory=datetime.now)
    location: Tuple[float, float] = (0.0, 0.0)
    temperature: float = 20.0
    humidity: float = 50.0
    wind_speed: float = 0.0
    wind_direction: float = 0.0
    precipitation: float = 0.0
    pressure: float = 1013.0
    cloud_cover: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "location": list(self.location),
            "temperature": self.temperature,
            "humidity": self.humidity,
            "wind_speed": self.wind_speed,
            "wind_direction": self.wind_direction,
            "precipitation": self.precipitation,
            "pressure": self.pressure,
            "cloud_cover": self.cloud_cover
        }


@dataclass
class ThresholdAdjustment:
    base_threshold_db: float
    adjusted_threshold_db: float
    adjustment_factor: float
    reasons: List[str]
    temperature_effect: float
    humidity_effect: float
    wind_effect: float
    precipitation_effect: float
    time_period_effect: float
    season_effect: float
    congestion_effect: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_threshold_db": self.base_threshold_db,
            "adjusted_threshold_db": self.adjusted_threshold_db,
            "adjustment_factor": self.adjustment_factor,
            "reasons": self.reasons,
            "temperature_effect": self.temperature_effect,
            "humidity_effect": self.humidity_effect,
            "wind_effect": self.wind_effect,
            "precipitation_effect": self.precipitation_effect,
            "time_period_effect": self.time_period_effect,
            "season_effect": self.season_effect,
            "congestion_effect": self.congestion_effect
        }


@dataclass
class StressAdjustment:
    base_stress_score: float
    adjusted_stress_score: float
    environment_factors: Dict[str, float]
    recommendations: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_stress_score": self.base_stress_score,
            "adjusted_stress_score": self.adjusted_stress_score,
            "environment_factors": self.environment_factors,
            "recommendations": self.recommendations
        }


@dataclass
class AdaptiveRecommendation:
    strategy_id: str
    strategy_name: str
    category: str
    priority: int
    environment_triggers: Dict[str, Any]
    estimated_effect: float
    implementation_cost: str
    time_to_implement: str
    recommended_for_changchun: bool
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "strategy_name": self.strategy_name,
            "category": self.category,
            "priority": self.priority,
            "environment_triggers": self.environment_triggers,
            "estimated_effect": self.estimated_effect,
            "implementation_cost": self.implementation_cost,
            "time_to_implement": self.time_to_implement,
            "recommended_for_changchun": self.recommended_for_changchun
        }


@register_service(EnvironmentAdaptiveSettings, lifecycle=Lifecycle.SINGLETON)
class EnvironmentAdaptiveManager:
    def __init__(self, settings: Optional[EnvironmentAdaptiveSettings] = None):
        self.settings = settings or get_settings().adaptive
        self.logger = get_logger("adaptive_manager")
        
        self._history_data: deque = deque(maxlen=1000)
        self._lock = RLock()
        
        self._last_adjustment_time: Optional[datetime] = None
        self._current_threshold: float = self.settings.base_noise_threshold_db
        
        self._changchun_strategies: Dict[str, AdaptiveRecommendation] = {}
        self._initialize_changchun_strategies()
        
        self.logger.info(
            f"EnvironmentAdaptiveManager initialized. "
            f"Base threshold: {self.settings.base_noise_threshold_db} dB, "
            f"Changchun-specific adaptations enabled"
        )
    
    def _initialize_changchun_strategies(self) -> None:
        changchun_strategies = [
            AdaptiveRecommendation(
                strategy_id="winter_vehicle_tuning",
                strategy_name="冬季车辆噪音抑制",
                category="traffic",
                priority=1,
                environment_triggers={
                    "temperature_range": (-30.0, 5.0),
                    "season": "winter",
                    "city": "changchun"
                },
                estimated_effect=3.5,
                implementation_cost="medium",
                time_to_implement="1-2 weeks",
                recommended_for_changchun=True
            ),
            AdaptiveRecommendation(
                strategy_id="summer_mosquito_proofing",
                strategy_name="夏季通风与隔音平衡",
                category="urban_planning",
                priority=2,
                environment_triggers={
                    "temperature_range": (20.0, 35.0),
                    "humidity_range": (60.0, 90.0),
                    "season": "summer",
                    "city": "changchun"
                },
                estimated_effect=2.8,
                implementation_cost="low",
                time_to_implement="1-3 days",
                recommended_for_changchun=True
            ),
            AdaptiveRecommendation(
                strategy_id="morning_peak_signal_tuning",
                strategy_name="早高峰信号灯优化",
                category="traffic",
                priority=1,
                environment_triggers={
                    "time_period": "morning_peak",
                    "congestion_level": 0.6
                },
                estimated_effect=4.0,
                implementation_cost="low",
                time_to_implement="immediate",
                recommended_for_changchun=True
            ),
            AdaptiveRecommendation(
                strategy_id="evening_peak_public_transport",
                strategy_name="晚高峰公共交通优先",
                category="traffic",
                priority=1,
                environment_triggers={
                    "time_period": "evening_peak",
                    "vehicle_count": 500
                },
                estimated_effect=3.2,
                implementation_cost="medium",
                time_to_implement="1 week",
                recommended_for_changchun=True
            ),
            AdaptiveRecommendation(
                strategy_id="construction_time_limit",
                strategy_name="施工时段限制",
                category="time_control",
                priority=2,
                environment_triggers={
                    "time_period": "night",
                    "noise_type": "construction"
                },
                estimated_effect=5.0,
                implementation_cost="low",
                time_to_implement="immediate",
                recommended_for_changchun=True
            ),
            AdaptiveRecommendation(
                strategy_id="rainy_day_traffic_control",
                strategy_name="雨天交通管控",
                category="traffic",
                priority=2,
                environment_triggers={
                    "precipitation": 1.0,
                    "time_period": "peak"
                },
                estimated_effect=2.5,
                implementation_cost="low",
                time_to_implement="immediate",
                recommended_for_changchun=True
            ),
            AdaptiveRecommendation(
                strategy_id="winter_heating_noise_control",
                strategy_name="冬季供暖设备噪音控制",
                category="urban_planning",
                priority=2,
                environment_triggers={
                    "temperature_range": (-20.0, 0.0),
                    "season": "winter"
                },
                estimated_effect=3.0,
                implementation_cost="medium",
                time_to_implement="2-4 weeks",
                recommended_for_changchun=True
            ),
            AdaptiveRecommendation(
                strategy_id="pedestrian_zone_expansion",
                strategy_name="夏季步行区扩展",
                category="urban_planning",
                priority=3,
                environment_triggers={
                    "temperature_range": (18.0, 28.0),
                    "season": ["spring", "summer", "autumn"]
                },
                estimated_effect=2.0,
                implementation_cost="high",
                time_to_implement="1-3 months",
                recommended_for_changchun=True
            )
        ]
        
        for strategy in changchun_strategies:
            self._changchun_strategies[strategy.strategy_id] = strategy
        
        self.logger.info(f"Initialized {len(self._changchun_strategies)} Changchun-specific strategies")
    
    def update_environment_data(self, data: EnvironmentData) -> None:
        with self._lock:
            self._history_data.append(data)
            
            self.logger.debug(
                f"Updated environment data. Temperature: {data.temperature}°C, "
                f"Humidity: {data.humidity}%, Wind: {data.wind_speed} m/s"
            )
    
    def get_time_period(self, timestamp: Optional[datetime] = None) -> TimePeriod:
        if timestamp is None:
            timestamp = datetime.now()
        
        hour = timestamp.hour
        weekday = timestamp.weekday()
        
        if 0 <= hour < 6:
            return TimePeriod.NIGHT
        elif 7 <= hour < 9:
            return TimePeriod.MORNING_PEAK
        elif 17 <= hour < 19:
            return TimePeriod.EVENING_PEAK
        elif 6 <= hour < 22:
            return TimePeriod.DAYTIME
        else:
            return TimePeriod.NIGHT
    
    def get_season(self, timestamp: Optional[datetime] = None) -> Season:
        if timestamp is None:
            timestamp = datetime.now()
        
        month = timestamp.month
        
        if month in [3, 4, 5]:
            return Season.SPRING
        elif month in [6, 7, 8]:
            return Season.SUMMER
        elif month in [9, 10, 11]:
            return Season.AUTUMN
        else:
            return Season.WINTER
    
    def _normalize_value(
        self,
        value: float,
        min_value: float,
        max_value: float
    ) -> float:
        clamped = max(min_value, min(max_value, value))
        return (clamped - min_value) / (max_value - min_value)
    
    def calculate_threshold_adjustment(
        self,
        env_data: Optional[EnvironmentData] = None,
        congestion_level: float = 0.0,
        pedestrian_count: int = 0,
        vehicle_count: int = 0
    ) -> ThresholdAdjustment:
        trace_key = performance_logger.start("threshold_adjustment")
        
        try:
            if env_data is None:
                with self._lock:
                    if self._history_data:
                        env_data = self._history_data[-1]
                    else:
                        env_data = EnvironmentData()
            
            base_threshold = self.settings.base_noise_threshold_db
            
            reasons = []
            effects = {
                "temperature": 0.0,
                "humidity": 0.0,
                "wind": 0.0,
                "precipitation": 0.0,
                "time_period": 0.0,
                "season": 0.0,
                "congestion": 0.0
            }
            
            temp_normalized = self._normalize_value(
                env_data.temperature,
                self.settings.temp_range_min,
                self.settings.temp_range_max
            )
            temp_effect = (temp_normalized - 0.5) * self.settings.temperature_factor * 20
            effects["temperature"] = temp_effect
            
            if temp_effect > 0.3:
                reasons.append(f"高温 (+{temp_effect:.1f}dB): 高温天气居民更敏感")
            elif temp_effect < -0.3:
                reasons.append(f"低温 ({temp_effect:.1f}dB): 低温环境噪音传导不同")
            
            humidity_normalized = self._normalize_value(
                env_data.humidity,
                self.settings.humidity_range_min,
                self.settings.humidity_range_max
            )
            humidity_effect = (humidity_normalized - 0.5) * self.settings.humidity_factor * 10
            effects["humidity"] = humidity_effect
            
            if humidity_effect > 0.2:
                reasons.append(f"高湿 (+{humidity_effect:.1f}dB): 高湿度增强噪音传导")
            
            wind_effect = env_data.wind_speed * self.settings.wind_factor
            effects["wind"] = wind_effect
            
            if wind_effect > 0.3:
                reasons.append(f"强风 (+{wind_effect:.1f}dB): 风力放大噪音影响")
            
            precip_effect = env_data.precipitation * self.settings.precipitation_factor
            effects["precipitation"] = precip_effect
            
            if precip_effect > 0.1:
                reasons.append(f"降水 (+{precip_effect:.1f}dB): 降水天气改变噪音特性")
            
            time_period = self.get_time_period(env_data.timestamp)
            time_effect = 0.0
            
            if time_period == TimePeriod.NIGHT:
                time_effect = -self.settings.night_threshold * 10
                reasons.append(f"夜间 ({time_effect:.1f}dB): 夜间应严格控制噪音")
            elif time_period == TimePeriod.MORNING_PEAK:
                time_effect = self.settings.morning_peak_threshold * 10
                reasons.append(f"早高峰 (+{time_effect:.1f}dB): 早高峰噪音容忍度略高")
            elif time_period == TimePeriod.EVENING_PEAK:
                time_effect = self.settings.evening_peak_threshold * 10
                reasons.append(f"晚高峰 (+{time_effect:.1f}dB): 晚高峰噪音容忍度略高")
            
            effects["time_period"] = time_effect
            
            season = self.get_season(env_data.timestamp)
            season_effect = 0.0
            changchun_factors = self.settings.changchun_specific
            
            if season == Season.WINTER:
                season_effect = -changchun_factors.get("winter_temp_factor", 1.5) * 0.5
                reasons.append(f"冬季 ({season_effect:.1f}dB): 长春市冬季供暖设备噪音需注意")
            elif season == Season.SUMMER:
                if env_data.humidity > 60:
                    season_effect = changchun_factors.get("summer_humidity_factor", 1.3) * 0.3
                    reasons.append(f"夏季高湿 (+{season_effect:.1f}dB): 长春市夏季潮湿天气影响")
            
            effects["season"] = season_effect
            
            congestion_effect = congestion_level * self.settings.congestion_factor * 10
            pedestrian_effect = min(pedestrian_count / 1000.0, 1.0) * self.settings.pedestrian_factor * 10
            vehicle_effect = min(vehicle_count / 1000.0, 1.0) * self.settings.vehicle_factor * 10
            
            total_congestion_effect = congestion_effect + pedestrian_effect + vehicle_effect
            effects["congestion"] = total_congestion_effect
            
            if total_congestion_effect > 0.2:
                reasons.append(f"人流车流 (+{total_congestion_effect:.1f}dB): 交通拥堵增强噪音影响")
            
            total_effect = sum(effects.values())
            adjustment_factor = 1.0 + (total_effect / 50.0)
            
            adjusted_threshold = base_threshold + total_effect
            adjusted_threshold = max(30.0, min(90.0, adjusted_threshold))
            
            if not reasons:
                reasons.append("当前环境无需特殊调整，使用基准阈值")
            
            adjustment = ThresholdAdjustment(
                base_threshold_db=base_threshold,
                adjusted_threshold_db=adjusted_threshold,
                adjustment_factor=adjustment_factor,
                reasons=reasons,
                temperature_effect=effects["temperature"],
                humidity_effect=effects["humidity"],
                wind_effect=effects["wind"],
                precipitation_effect=effects["precipitation"],
                time_period_effect=effects["time_period"],
                season_effect=effects["season"],
                congestion_effect=effects["congestion"]
            )
            
            with self._lock:
                self._current_threshold = adjusted_threshold
                self._last_adjustment_time = datetime.now()
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "base_threshold": base_threshold,
                    "adjusted_threshold": adjusted_threshold,
                    "total_effect": total_effect
                }
            )
            
            self.logger.info(
                f"Threshold adjustment: {base_threshold:.1f} dB -> {adjusted_threshold:.1f} dB. "
                f"Reasons: {len(reasons)}"
            )
            
            return adjustment
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Threshold adjustment failed: {str(e)}")
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Failed to calculate threshold adjustment: {str(e)}",
                cause=e
            )
    
    def adjust_stress_score(
        self,
        base_stress_score: float,
        env_data: Optional[EnvironmentData] = None,
        congestion_level: float = 0.0
    ) -> StressAdjustment:
        if env_data is None:
            with self._lock:
                if self._history_data:
                    env_data = self._history_data[-1]
                else:
                    env_data = EnvironmentData()
        
        factors = {}
        recommendations = []
        
        temp_factor = 1.0
        if env_data.temperature > 30:
            temp_factor = 1.1
            factors["high_temperature"] = 0.1
            recommendations.append("高温天气建议增加室内空调和隔音设施")
        elif env_data.temperature < -10:
            temp_factor = 0.95
            factors["low_temperature"] = -0.05
            recommendations.append("冬季注意供暖设备噪音控制")
        
        humidity_factor = 1.0
        if env_data.humidity > 70:
            humidity_factor = 1.05
            factors["high_humidity"] = 0.05
            recommendations.append("高湿度天气建议使用除湿设备")
        
        wind_factor = 1.0
        if env_data.wind_speed > 10:
            wind_factor = 1.08
            factors["strong_wind"] = 0.08
            recommendations.append("强风天气注意户外噪音防护")
        
        precipitation_factor = 1.0
        if env_data.precipitation > 0:
            precipitation_factor = 0.95
            factors["precipitation"] = -0.05
            recommendations.append("降水天气噪音影响相对降低")
        
        congestion_factor = 1.0
        if congestion_level > 0.6:
            congestion_factor = 1.15
            factors["high_congestion"] = 0.15
            recommendations.append("交通拥堵时段建议减少户外活动")
        
        time_factor = 1.0
        time_period = self.get_time_period(env_data.timestamp)
        if time_period == TimePeriod.NIGHT:
            time_factor = 1.2
            factors["night_time"] = 0.2
            recommendations.append("夜间噪音对心理健康影响更大，需特别关注")
        
        total_factor = temp_factor * humidity_factor * wind_factor * \
                      precipitation_factor * congestion_factor * time_factor
        
        adjusted_score = min(1.0, base_stress_score * total_factor)
        
        return StressAdjustment(
            base_stress_score=base_stress_score,
            adjusted_stress_score=adjusted_score,
            environment_factors=factors,
            recommendations=recommendations if recommendations else ["当前环境条件良好"]
        )
    
    def get_recommended_strategies(
        self,
        env_data: Optional[EnvironmentData] = None,
        noise_type: str = "traffic",
        congestion_level: float = 0.0,
        limit: int = 5
    ) -> List[AdaptiveRecommendation]:
        if env_data is None:
            with self._lock:
                if self._history_data:
                    env_data = self._history_data[-1]
                else:
                    env_data = EnvironmentData()
        
        matched_strategies = []
        time_period = self.get_time_period(env_data.timestamp)
        season = self.get_season(env_data.timestamp)
        
        for strategy_id, strategy in self._changchun_strategies.items():
            triggers = strategy.environment_triggers
            match_score = 0
            
            if "temperature_range" in triggers:
                temp_range = triggers["temperature_range"]
                if isinstance(temp_range, (list, tuple)) and len(temp_range) == 2:
                    if temp_range[0] <= env_data.temperature <= temp_range[1]:
                        match_score += 2
            
            if "humidity_range" in triggers:
                humidity_range = triggers["humidity_range"]
                if isinstance(humidity_range, (list, tuple)) and len(humidity_range) == 2:
                    if humidity_range[0] <= env_data.humidity <= humidity_range[1]:
                        match_score += 1
            
            if "season" in triggers:
                target_season = triggers["season"]
                if (isinstance(target_season, str) and target_season == season.value) or \
                   (isinstance(target_season, list) and season.value in target_season):
                    match_score += 2
            
            if "time_period" in triggers:
                target_period = triggers["time_period"]
                if target_period in [time_period.value, "peak"]:
                    if target_period == "peak" and time_period in [TimePeriod.MORNING_PEAK, TimePeriod.EVENING_PEAK]:
                        match_score += 2
                    elif target_period == time_period.value:
                        match_score += 2
            
            if "congestion_level" in triggers:
                if congestion_level >= triggers["congestion_level"]:
                    match_score += 1
            
            if "precipitation" in triggers:
                if env_data.precipitation >= triggers["precipitation"]:
                    match_score += 1
            
            if "noise_type" in triggers:
                if triggers["noise_type"] == noise_type:
                    match_score += 1
            
            if match_score > 0:
                matched_strategies.append((match_score, strategy))
        
        matched_strategies.sort(key=lambda x: (x[0], x[1].priority), reverse=True)
        
        return [strategy for _, strategy in matched_strategies[:limit]]
    
    def get_current_threshold(self) -> float:
        return self._current_threshold
    
    def get_health_report(self) -> Dict[str, Any]:
        with self._lock:
            data_count = len(self._history_data)
            if data_count == 0:
                return {
                    "status": "no_data",
                    "message": "No environment data collected yet"
                }
            
            recent_data = list(self._history_data)[-100:]
            temps = [d.temperature for d in recent_data]
            humidities = [d.humidity for d in recent_data]
            wind_speeds = [d.wind_speed for d in recent_data]
            
            return {
                "status": "active",
                "current_threshold_db": self._current_threshold,
                "base_threshold_db": self.settings.base_noise_threshold_db,
                "last_adjustment_time": self._last_adjustment_time.isoformat() if self._last_adjustment_time else None,
                "environment_summary": {
                    "samples_analyzed": data_count,
                    "avg_temperature_c": np.mean(temps),
                    "min_temperature_c": np.min(temps),
                    "max_temperature_c": np.max(temps),
                    "avg_humidity_pct": np.mean(humidities),
                    "avg_wind_speed_ms": np.mean(wind_speeds),
                    "current_season": self.get_season().value,
                    "current_time_period": self.get_time_period().value
                },
                "changchun_specific_factors": self.settings.changchun_specific,
                "available_strategies_count": len(self._changchun_strategies)
            }


def get_adaptive_manager() -> EnvironmentAdaptiveManager:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(EnvironmentAdaptiveManager)
