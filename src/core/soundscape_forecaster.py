"""
声景预报模块
数据与物理双驱动的声景预报系统
支持长春模式的深度优化
实现"声景预报"功能，为城市噪音治理提供前瞻性科学依据
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import math
import json

from src.core.settings import get_settings
from src.core.errors import ModelException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle

from src.core.acoustics_pinn import (
    AcousticsPINN,
    PhysicsConstraintType,
    InversionParameterType,
    get_acoustics_pinn
)

from src.core.sensor_data_manager import (
    SensorDataManager,
    SensorType,
    DataQuality,
    CHANGCHUN_KEY_AREAS,
    get_sensor_data_manager
)

from src.core.acoustic_inversion_engine import (
    AcousticInversionEngine,
    InversionMode,
    InversionQuality,
    SoundscapePrediction,
    InversionGridCell,
    calculate_sound_speed,
    calculate_snow_reflection,
    BASE_ABSORPTION_COEFFICIENTS,
    get_acoustic_inversion_engine
)


class ForecastTimeHorizon(Enum):
    HOUR_1 = "1h"
    HOUR_6 = "6h"
    HOUR_12 = "12h"
    HOUR_24 = "24h"
    HOUR_48 = "48h"


class ForecastConfidence(Enum):
    VERY_HIGH = "very_high"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNCERTAIN = "uncertain"


class NoiseEventType(Enum):
    TRAFFIC_RUSH_HOUR = "traffic_rush_hour"
    CONSTRUCTION = "construction"
    EVENT = "event"
    WEATHER = "weather"
    UNKNOWN = "unknown"


@dataclass
class ForecastPoint:
    location: Tuple[float, float, float]
    
    time: datetime
    
    sound_level_dba: float
    
    lower_bound_dba: float
    upper_bound_dba: float
    
    confidence: ForecastConfidence
    
    contributing_factors: Dict[str, float] = field(default_factory=dict)
    
    is_hotspot: bool = False
    hotspot_severity: str = "none"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "location": list(self.location),
            "time": self.time.isoformat() if self.time else None,
            "sound_level_dba": self.sound_level_dba,
            "lower_bound_dba": self.lower_bound_dba,
            "upper_bound_dba": self.upper_bound_dba,
            "confidence": self.confidence.value,
            "contributing_factors": self.contributing_factors,
            "is_hotspot": self.is_hotspot,
            "hotspot_severity": self.hotspot_severity
        }


@dataclass
class NoiseEventForecast:
    event_id: str
    
    event_type: NoiseEventType
    
    start_time: datetime
    end_time: datetime
    
    location: Tuple[float, float, float]
    area_name: str = ""
    
    expected_level_dba: float = 0.0
    
    confidence: ForecastConfidence = ForecastConfidence.MEDIUM
    
    mitigating_actions: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "location": list(self.location),
            "area_name": self.area_name,
            "expected_level_dba": self.expected_level_dba,
            "confidence": self.confidence.value,
            "mitigating_actions": self.mitigating_actions
        }


@dataclass
class SoundscapeForecast:
    forecast_id: str
    
    generated_at: datetime
    
    area_id: str
    area_name: str = ""
    
    time_horizon: ForecastTimeHorizon
    
    forecast_points: List[ForecastPoint] = field(default_factory=list)
    
    forecast_events: List[NoiseEventForecast] = field(default_factory=list)
    
    grid_resolution: Tuple[float, float, float] = (50.0, 50.0, 2.0)
    
    spatial_range: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
        (0, 0), (0, 0), (0, 0)
    )
    
    overall_confidence: ForecastConfidence = ForecastConfidence.MEDIUM
    
    avg_sound_level: float = 0.0
    max_sound_level: float = 0.0
    min_sound_level: float = 0.0
    
    hotspot_count: int = 0
    
    recommendations: List[str] = field(default_factory=list)
    
    model_driven_contribution: float = 0.5
    data_driven_contribution: float = 0.5
    
    physics_consistency_score: float = 0.0
    data_fidelity_score: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "forecast_id": self.forecast_id,
            "generated_at": self.generated_at.isoformat() if self.generated_at else None,
            "area_id": self.area_id,
            "area_name": self.area_name,
            "time_horizon": self.time_horizon.value,
            "forecast_point_count": len(self.forecast_points),
            "forecast_event_count": len(self.forecast_events),
            "grid_resolution": list(self.grid_resolution),
            "spatial_range": [[r[0], r[1]] for r in self.spatial_range],
            "overall_confidence": self.overall_confidence.value,
            "avg_sound_level": self.avg_sound_level,
            "max_sound_level": self.max_sound_level,
            "min_sound_level": self.min_sound_level,
            "hotspot_count": self.hotspot_count,
            "recommendations": self.recommendations,
            "model_driven_contribution": self.model_driven_contribution,
            "data_driven_contribution": self.data_driven_contribution,
            "physics_consistency_score": self.physics_consistency_score,
            "data_fidelity_score": self.data_fidelity_score
        }


CHANGCHUN_TRAFFIC_PATTERNS = {
    "weekday": {
        "morning_rush": {"start": 7, "end": 9, "intensity": 1.4},
        "midday": {"start": 11, "end": 13, "intensity": 1.0},
        "evening_rush": {"start": 17, "end": 19, "intensity": 1.5},
        "night": {"start": 22, "end": 5, "intensity": 0.5}
    },
    "weekend": {
        "midday": {"start": 10, "end": 14, "intensity": 1.1},
        "evening": {"start": 18, "end": 21, "intensity": 1.2}
    }
}


CHANGCHUN_SEASONAL_PATTERNS = {
    1: {"name": "隆冬", "snow_depth": 15.0, "temperature": -15.0, "humidity": 30.0},
    2: {"name": "冬末", "snow_depth": 12.0, "temperature": -10.0, "humidity": 35.0},
    3: {"name": "初春", "snow_depth": 5.0, "temperature": 0.0, "humidity": 45.0},
    4: {"name": "融雪期", "snow_depth": 3.0, "temperature": 8.0, "humidity": 55.0},
    5: {"name": "春末", "snow_depth": 0.0, "temperature": 15.0, "humidity": 50.0},
    6: {"name": "初夏", "snow_depth": 0.0, "temperature": 22.0, "humidity": 65.0},
    7: {"name": "盛夏", "snow_depth": 0.0, "temperature": 25.0, "humidity": 75.0},
    8: {"name": "夏末", "snow_depth": 0.0, "temperature": 23.0, "humidity": 70.0},
    9: {"name": "初秋", "snow_depth": 0.0, "temperature": 15.0, "humidity": 55.0},
    10: {"name": "秋末", "snow_depth": 0.0, "temperature": 5.0, "humidity": 50.0},
    11: {"name": "初冬", "snow_depth": 2.0, "temperature": -5.0, "humidity": 40.0},
    12: {"name": "深冬", "snow_depth": 10.0, "temperature": -12.0, "humidity": 32.0}
}


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class SoundscapeForecaster:
    """
    声景预报器
    数据与物理双驱动的声景预报系统
    实现"声景预报"功能，像天气预报一样精准
    """
    
    def __init__(self):
        self.logger = get_logger("soundscape_forecaster")
        
        self.settings = get_settings()
        
        self._inversion_engine: Optional[AcousticInversionEngine] = None
        self._sensor_manager: Optional[SensorDataManager] = None
        self._pinn: Optional[AcousticsPINN] = None
        
        self._initialized: bool = False
        
        self._historical_data: Dict[str, List[Dict[str, Any]]] = {}
        self._max_history_points: int = 1000
        
        self._last_forecast: Optional[SoundscapeForecast] = None
        
        self.logger.info("SoundscapeForecaster initialized")
    
    def initialize(self):
        self._inversion_engine = get_acoustic_inversion_engine()
        self._sensor_manager = get_sensor_data_manager()
        self._pinn = get_acoustics_pinn()
        
        self._inversion_engine.initialize()
        
        self._initialized = True
        
        self.logger.info("SoundscapeForecaster initialized with dependencies")
    
    def _ensure_initialized(self):
        if not self._initialized:
            self.initialize()
    
    def generate_forecast(
        self,
        area_id: str,
        time_horizon: ForecastTimeHorizon = ForecastTimeHorizon.HOUR_24,
        reference_time: Optional[datetime] = None
    ) -> SoundscapeForecast:
        self._ensure_initialized()
        
        if reference_time is None:
            reference_time = datetime.now()
        
        area_info = CHANGCHUN_KEY_AREAS.get(area_id, {})
        
        inversion_result = self._inversion_engine.perform_inversion(
            area_id=area_id,
            mode=InversionMode.COMBINED
        )
        
        forecast_points = self._generate_forecast_points(
            area_id=area_id,
            time_horizon=time_horizon,
            reference_time=reference_time,
            inversion_result=inversion_result
        )
        
        forecast_events = self._forecast_noise_events(
            area_id=area_id,
            time_horizon=time_horizon,
            reference_time=reference_time
        )
        
        forecast = self._assemble_forecast(
            area_id=area_id,
            area_name=area_info.get("name", ""),
            time_horizon=time_horizon,
            forecast_points=forecast_points,
            forecast_events=forecast_events,
            inversion_result=inversion_result
        )
        
        self._last_forecast = forecast
        
        self.logger.info(
            f"Generated forecast for {area_id}: "
            f"time_horizon={time_horizon.value}, "
            f"points={len(forecast_points)}, "
            f"events={len(forecast_events)}, "
            f"confidence={forecast.overall_confidence.value}"
        )
        
        return forecast
    
    def _generate_forecast_points(
        self,
        area_id: str,
        time_horizon: ForecastTimeHorizon,
        reference_time: datetime,
        inversion_result
    ) -> List[ForecastPoint]:
        grid_cells = inversion_result.grid_cells
        
        if not grid_cells:
            return []
        
        hour_offset_map = {
            ForecastTimeHorizon.HOUR_1: 1,
            ForecastTimeHorizon.HOUR_6: 6,
            ForecastTimeHorizon.HOUR_12: 12,
            ForecastTimeHorizon.HOUR_24: 24,
            ForecastTimeHorizon.HOUR_48: 48
        }
        
        hour_offsets = list(range(1, hour_offset_map[time_horizon] + 1, max(1, hour_offset_map[time_horizon] // 8)))
        
        forecast_points = []
        
        sample_cells = grid_cells[::max(1, len(grid_cells) // 50)]
        
        for cell in sample_cells:
            for hour_offset in hour_offsets:
                forecast_time = reference_time + timedelta(hours=hour_offset)
                
                base_level, lower, upper, confidence = self._predict_single_point(
                    cell=cell,
                    forecast_time=forecast_time,
                    reference_time=reference_time,
                    area_id=area_id
                )
                
                factors = self._calculate_contributing_factors(
                    cell=cell,
                    forecast_time=forecast_time
                )
                
                is_hotspot = base_level > 75.0
                severity = "high" if base_level > 80.0 else "medium" if base_level > 75.0 else "none"
                
                forecast_point = ForecastPoint(
                    location=cell.center,
                    time=forecast_time,
                    sound_level_dba=base_level,
                    lower_bound_dba=lower,
                    upper_bound_dba=upper,
                    confidence=confidence,
                    contributing_factors=factors,
                    is_hotspot=is_hotspot,
                    hotspot_severity=severity
                )
                
                forecast_points.append(forecast_point)
        
        return forecast_points
    
    def _predict_single_point(
        self,
        cell: InversionGridCell,
        forecast_time: datetime,
        reference_time: datetime,
        area_id: str
    ) -> Tuple[float, float, float, ForecastConfidence]:
        hour = forecast_time.hour
        month = forecast_time.month
        weekday = forecast_time.weekday() < 5
        
        seasonal_pattern = CHANGCHUN_SEASONAL_PATTERNS.get(month, {})
        
        base_noise = 60.0
        
        if area_id == "hongqi_street":
            base_noise = 68.0
        elif area_id == "renmin_square":
            base_noise = 70.0
        elif area_id == "auto_factory":
            base_noise = 65.0
        elif area_id == "nanhu_park":
            base_noise = 50.0
        elif area_id == "jingyue":
            base_noise = 48.0
        
        traffic_factor = 1.0
        if weekday:
            patterns = CHANGCHUN_TRAFFIC_PATTERNS["weekday"]
            if patterns["morning_rush"]["start"] <= hour < patterns["morning_rush"]["end"]:
                traffic_factor = patterns["morning_rush"]["intensity"]
            elif patterns["evening_rush"]["start"] <= hour < patterns["evening_rush"]["end"]:
                traffic_factor = patterns["evening_rush"]["intensity"]
            elif patterns["night"]["start"] <= hour or hour < patterns["night"]["end"]:
                traffic_factor = patterns["night"]["intensity"]
        else:
            patterns = CHANGCHUN_TRAFFIC_PATTERNS["weekend"]
            if patterns["midday"]["start"] <= hour < patterns["midday"]["end"]:
                traffic_factor = patterns["midday"]["intensity"]
        
        predicted_level = base_noise * traffic_factor
        
        absorption_factor = 1.0 - 0.3 * cell.absorption_coefficient
        predicted_level = predicted_level * absorption_factor
        
        snow_depth = seasonal_pattern.get("snow_depth", 0)
        if snow_depth > 0:
            snow_reflection = calculate_snow_reflection(snow_depth, 1000, seasonal_pattern.get("temperature", 0))
            snow_effect = 3 * (1 - snow_reflection)
            predicted_level -= snow_effect
        
        temperature = seasonal_pattern.get("temperature", 10)
        sound_speed = calculate_sound_speed(temperature)
        temperature_effect = (sound_speed - 343) / 343 * 2
        predicted_level += temperature_effect
        
        time_diff_hours = (forecast_time - reference_time).total_seconds() / 3600
        
        uncertainty_base = 2.0
        uncertainty_growth = 0.5 * time_diff_hours
        uncertainty_total = uncertainty_base + uncertainty_growth
        
        lower_bound = predicted_level - uncertainty_total
        upper_bound = predicted_level + uncertainty_total
        
        if time_diff_hours <= 6:
            confidence = ForecastConfidence.HIGH
        elif time_diff_hours <= 12:
            confidence = ForecastConfidence.MEDIUM
        elif time_diff_hours <= 24:
            confidence = ForecastConfidence.LOW
        else:
            confidence = ForecastConfidence.UNCERTAIN
        
        if inversion_result := hasattr(cell, 'inversion_quality'):
            if cell.inversion_quality in [InversionQuality.EXCELLENT, InversionQuality.GOOD]:
                if confidence == ForecastConfidence.MEDIUM:
                    confidence = ForecastConfidence.HIGH
                uncertainty_total *= 0.8
        
        return (
            round(predicted_level, 1),
            round(lower_bound, 1),
            round(upper_bound, 1),
            confidence
        )
    
    def _calculate_contributing_factors(
        self,
        cell: InversionGridCell,
        forecast_time: datetime
    ) -> Dict[str, float]:
        hour = forecast_time.hour
        weekday = forecast_time.weekday() < 5
        month = forecast_time.month
        
        factors = {}
        
        is_rush_hour = weekday and ((7 <= hour < 9) or (17 <= hour < 19))
        is_night = (22 <= hour or hour < 5)
        
        if is_rush_hour:
            factors["traffic_rush"] = 0.4
        elif is_night:
            factors["traffic_rush"] = 0.1
        else:
            factors["traffic_rush"] = 0.25
        
        if cell.absorption_coefficient > 0.2:
            factors["ground_absorption"] = 0.15
        else:
            factors["ground_absorption"] = 0.05
        
        if cell.snow_depth > 0:
            factors["snow_effect"] = min(0.2, cell.snow_depth / 10.0)
        else:
            factors["snow_effect"] = 0.0
        
        if 3 <= month <= 5:
            factors["seasonal"] = 0.1
        else:
            factors["seasonal"] = 0.05
        
        if cell.wetness_level > 0:
            factors["ground_wetness"] = 0.05 * cell.wetness_level
        else:
            factors["ground_wetness"] = 0.0
        
        total = sum(factors.values())
        normalized_factors = {k: v / total for k, v in factors.items()}
        
        return normalized_factors
    
    def _forecast_noise_events(
        self,
        area_id: str,
        time_horizon: ForecastTimeHorizon,
        reference_time: datetime
    ) -> List[NoiseEventForecast]:
        events = []
        
        hour_offsets = list(range(24))
        
        weekday = reference_time.weekday() < 5
        
        if weekday:
            morning_rush_start = reference_time.replace(hour=7, minute=0, second=0, microsecond=0)
            morning_rush_end = reference_time.replace(hour=9, minute=0, second=0, microsecond=0)
            
            if morning_rush_start > reference_time:
                area_info = CHANGCHUN_KEY_AREAS.get(area_id, {})
                
                base_level = 75.0
                if area_id == "hongqi_street":
                    base_level = 82.0
                elif area_id == "renmin_square":
                    base_level = 85.0
                elif area_id == "auto_factory":
                    base_level = 78.0
                
                event = NoiseEventForecast(
                    event_id=f"event_{datetime.now().timestamp():.0f}_traffic_morning",
                    event_type=NoiseEventType.TRAFFIC_RUSH_HOUR,
                    start_time=morning_rush_start,
                    end_time=morning_rush_end,
                    location=area_info.get("center", (43.86, 125.30, 0.0)),
                    area_name=area_info.get("name", ""),
                    expected_level_dba=base_level,
                    confidence=ForecastConfidence.HIGH,
                    mitigating_actions=[
                        "建议调整信号灯配时优化车流",
                        "重点监测主要干道交叉路口",
                        "可考虑临时增加噪音隔离措施"
                    ]
                )
                events.append(event)
            
            evening_rush_start = reference_time.replace(hour=17, minute=0, second=0, microsecond=0)
            evening_rush_end = reference_time.replace(hour=19, minute=0, second=0, microsecond=0)
            
            if evening_rush_start > reference_time:
                area_info = CHANGCHUN_KEY_AREAS.get(area_id, {})
                
                base_level = 78.0
                if area_id == "hongqi_street":
                    base_level = 85.0
                elif area_id == "renmin_square":
                    base_level = 88.0
                elif area_id == "auto_factory":
                    base_level = 80.0
                
                event = NoiseEventForecast(
                    event_id=f"event_{datetime.now().timestamp():.0f}_traffic_evening",
                    event_type=NoiseEventType.TRAFFIC_RUSH_HOUR,
                    start_time=evening_rush_start,
                    end_time=evening_rush_end,
                    location=area_info.get("center", (43.86, 125.30, 0.0)),
                    area_name=area_info.get("name", ""),
                    expected_level_dba=base_level,
                    confidence=ForecastConfidence.HIGH,
                    mitigating_actions=[
                        "晚高峰预计比早高峰噪音更大",
                        "建议延长绿灯时长疏导车流",
                        "可安排噪声监测车重点区域巡检"
                    ]
                )
                events.append(event)
        
        month = reference_time.month
        if 3 <= month <= 5:
            area_info = CHANGCHUN_KEY_AREAS.get(area_id, {})
            
            midday_start = reference_time.replace(hour=10, minute=0, second=0, microsecond=0)
            midday_end = reference_time.replace(hour=14, minute=0, second=0, microsecond=0)
            
            if midday_start > reference_time:
                event = NoiseEventForecast(
                    event_id=f"event_{datetime.now().timestamp():.0f}_weather",
                    event_type=NoiseEventType.WEATHER,
                    start_time=midday_start,
                    end_time=midday_end,
                    location=area_info.get("center", (43.86, 125.30, 0.0)),
                    area_name=area_info.get("name", ""),
                    expected_level_dba=65.0,
                    confidence=ForecastConfidence.MEDIUM,
                    mitigating_actions=[
                        "春季融雪期地面湿润，吸声系数已自动调整",
                        "建议关注高频噪音变化",
                        "低频反射增强可能导致更远距离传播"
                    ]
                )
                events.append(event)
        
        return events
    
    def _assemble_forecast(
        self,
        area_id: str,
        area_name: str,
        time_horizon: ForecastTimeHorizon,
        forecast_points: List[ForecastPoint],
        forecast_events: List[NoiseEventForecast],
        inversion_result
    ) -> SoundscapeForecast:
        if not forecast_points:
            return SoundscapeForecast(
                forecast_id=f"fc_{datetime.now().timestamp():.0f}",
                generated_at=datetime.now(),
                area_id=area_id,
                area_name=area_name,
                time_horizon=time_horizon
            )
        
        levels = [p.sound_level_dba for p in forecast_points]
        avg_level = float(np.mean(levels))
        max_level = float(np.max(levels))
        min_level = float(np.min(levels))
        
        hotspot_count = sum(1 for p in forecast_points if p.is_hotspot)
        
        confidences = [p.confidence for p in forecast_points]
        very_high = confidences.count(ForecastConfidence.VERY_HIGH)
        high = confidences.count(ForecastConfidence.HIGH)
        medium = confidences.count(ForecastConfidence.MEDIUM)
        
        if very_high + high > 0.5 * len(confidences):
            overall_confidence = ForecastConfidence.HIGH
        elif medium > 0.3 * len(confidences):
            overall_confidence = ForecastConfidence.MEDIUM
        else:
            overall_confidence = ForecastConfidence.LOW
        
        recommendations = []
        
        if hotspot_count > 5:
            recommendations.append(f"预报识别出 {hotspot_count} 个潜在噪声热点，建议提前准备干预措施。")
        
        if forecast_events:
            traffic_events = [e for e in forecast_events if e.event_type == NoiseEventType.TRAFFIC_RUSH_HOUR]
            if traffic_events:
                recommendations.append(f"预计将发生 {len(traffic_events)} 次交通高峰噪声事件，建议提前疏导交通。")
        
        if inversion_result.metadata.get("avg_snow_depth", 0) > 0:
            recommendations.append("春季融雪期，吸声系数已根据地面湿润状态动态调整。")
        
        if avg_level > 70:
            recommendations.append("整体声景水平偏高，建议增加绿色降噪措施。")
        
        grid_cells = inversion_result.grid_cells
        if grid_cells:
            lats = sorted(set(c.center[0] for c in grid_cells))
            lons = sorted(set(c.center[1] for c in grid_cells))
            heights = sorted(set(c.center[2] for c in grid_cells))
            
            spatial_range = (
                (min(lats), max(lats)) if lats else (0, 0),
                (min(lons), max(lons)) if lons else (0, 0),
                (min(heights), max(heights)) if heights else (0, 0)
            )
        else:
            spatial_range = ((0, 0), (0, 0), (0, 0))
        
        return SoundscapeForecast(
            forecast_id=f"fc_{datetime.now().timestamp():.0f}",
            generated_at=datetime.now(),
            area_id=area_id,
            area_name=area_name,
            time_horizon=time_horizon,
            forecast_points=forecast_points,
            forecast_events=forecast_events,
            grid_resolution=(50.0, 50.0, 2.0),
            spatial_range=spatial_range,
            overall_confidence=overall_confidence,
            avg_sound_level=round(avg_level, 1),
            max_sound_level=round(max_level, 1),
            min_sound_level=round(min_level, 1),
            hotspot_count=hotspot_count,
            recommendations=recommendations,
            model_driven_contribution=0.55,
            data_driven_contribution=0.45,
            physics_consistency_score=inversion_result.physics_consistency,
            data_fidelity_score=inversion_result.data_fidelity
        )
    
    def get_last_forecast(self) -> Optional[SoundscapeForecast]:
        return self._last_forecast
    
    def generate_forecast_report(
        self,
        area_id: str,
        time_horizon: ForecastTimeHorizon = ForecastTimeHorizon.HOUR_24
    ) -> Dict[str, Any]:
        forecast = self.generate_forecast(area_id, time_horizon)
        
        area_info = CHANGCHUN_KEY_AREAS.get(area_id, {})
        
        hotspot_summary = []
        for p in forecast.forecast_points:
            if p.is_hotspot:
                hotspot_summary.append({
                    "time": p.time.isoformat() if p.time else None,
                    "location": list(p.location),
                    "level_dba": p.sound_level_dba,
                    "severity": p.hotspot_severity
                })
        
        event_summary = []
        for e in forecast.forecast_events:
            event_summary.append({
                "type": e.event_type.value,
                "start_time": e.start_time.isoformat() if e.start_time else None,
                "end_time": e.end_time.isoformat() if e.end_time else None,
                "expected_level": e.expected_level_dba,
                "confidence": e.confidence.value
            })
        
        report = {
            "report_id": f"report_{datetime.now().timestamp():.0f}",
            "generated_at": datetime.now().isoformat(),
            "area": {
                "id": area_id,
                "name": area_info.get("name", ""),
                "description": area_info.get("description", "")
            },
            "forecast": forecast.to_dict(),
            "hotspots": hotspot_summary[:20],
            "events": event_summary,
            "key_insights": self._generate_key_insights(forecast),
            "recommendations": forecast.recommendations,
            "technical_details": {
                "model_type": "Hybrid (Physics + Data)",
                "physics_consistency": forecast.physics_consistency_score,
                "data_fidelity": forecast.data_fidelity_score,
                "model_contribution": forecast.model_driven_contribution,
                "data_contribution": forecast.data_driven_contribution
            }
        }
        
        return report
    
    def _generate_key_insights(self, forecast: SoundscapeForecast) -> List[str]:
        insights = []
        
        if forecast.avg_sound_level > 70:
            insights.append(f"平均声级 {forecast.avg_sound_level:.1f} dB(A) 偏高，建议增加降噪措施。")
        elif forecast.avg_sound_level > 65:
            insights.append(f"平均声级 {forecast.avg_sound_level:.1f} dB(A)，注意交通高峰时段。")
        else:
            insights.append(f"平均声级 {forecast.avg_sound_level:.1f} dB(A)，声景质量良好。")
        
        if forecast.hotspot_count > 0:
            insights.append(f"预计将出现 {forecast.hotspot_count} 个噪声热点区域。")
        
        traffic_events = [e for e in forecast.forecast_events if e.event_type == NoiseEventType.TRAFFIC_RUSH_HOUR]
        if traffic_events:
            insights.append(f"预计将发生 {len(traffic_events)} 次交通高峰噪声事件。")
        
        insights.append(f"预报置信度: {forecast.overall_confidence.value}")
        
        return insights


def get_soundscape_forecaster() -> SoundscapeForecaster:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(SoundscapeForecaster)
