"""
季节性环境耦合计算模块
针对长春4月气候特征进行动态修正
- 实时气温调整声速与衰减系数
- 地面湿润度和残余积雪覆盖判断
- 湿润增益因子（1.5-2.0倍吸声系数）
- 低频反射增强、高频吸收增加的物理特性
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union
import math

from src.core.settings import get_settings
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


class SurfaceWetnessLevel(Enum):
    DRY = "dry"
    SLIGHTLY_WET = "slightly_wet"
    MODERATELY_WET = "moderately_wet"
    HEAVILY_WET = "heavily_wet"
    FLOODED = "flooded"


class SnowCoverStatus(Enum):
    NONE = "none"
    PATCHY = "patchy"
    PARTIAL = "partial"
    FULL = "full"
    MELTING = "melting"


@dataclass
class SeasonalEnvironmentalFactors:
    timestamp: datetime = field(default_factory=datetime.now)
    
    air_temperature: float = 20.0
    relative_humidity: float = 50.0
    air_pressure: float = 1013.25
    
    sound_speed: float = 343.0
    air_absorption_1khz: float = 0.005
    
    surface_wetness: SurfaceWetnessLevel = SurfaceWetnessLevel.DRY
    wetness_factor: float = 0.0
    
    snow_cover_status: SnowCoverStatus = SnowCoverStatus.NONE
    snow_depth_cm: float = 0.0
    snow_density: float = 0.3
    
    melting_status: bool = False
    melting_rate_cm_hour: float = 0.0
    
    surface_water_depth_mm: float = 0.0
    
    ground_temperature: float = 5.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "air_temperature": self.air_temperature,
            "relative_humidity": self.relative_humidity,
            "air_pressure": self.air_pressure,
            "sound_speed": self.sound_speed,
            "air_absorption_1khz": self.air_absorption_1khz,
            "surface_wetness": self.surface_wetness.value,
            "wetness_factor": self.wetness_factor,
            "snow_cover_status": self.snow_cover_status.value,
            "snow_depth_cm": self.snow_depth_cm,
            "snow_density": self.snow_density,
            "melting_status": self.melting_status,
            "melting_rate_cm_hour": self.melting_rate_cm_hour,
            "surface_water_depth_mm": self.surface_water_depth_mm,
            "ground_temperature": self.ground_temperature
        }


@dataclass
class WetnessAdjustedCoefficients:
    original_absorption: float
    adjusted_absorption: float
    
    original_reflection: float
    adjusted_reflection: float
    
    wetness_gain_factor: float
    frequency_dependent_factor: float
    
    low_freq_reflection_enhancement: float
    high_freq_absorption_increase: float
    
    effective_absorption: float
    effective_reflection: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_absorption": self.original_absorption,
            "adjusted_absorption": self.adjusted_absorption,
            "original_reflection": self.original_reflection,
            "adjusted_reflection": self.adjusted_reflection,
            "wetness_gain_factor": self.wetness_gain_factor,
            "frequency_dependent_factor": self.frequency_dependent_factor,
            "low_freq_reflection_enhancement": self.low_freq_reflection_enhancement,
            "high_freq_absorption_increase": self.high_freq_absorption_increase,
            "effective_absorption": self.effective_absorption,
            "effective_reflection": self.effective_reflection
        }


WETNESS_LEVEL_THRESHOLDS = {
    SurfaceWetnessLevel.DRY: {
        "min_humidity": 0.0,
        "max_humidity": 60.0,
        "min_water_depth": 0.0,
        "max_water_depth": 0.1,
        "wetness_factor": 0.0,
        "absorption_gain_min": 1.0,
        "absorption_gain_max": 1.1
    },
    SurfaceWetnessLevel.SLIGHTLY_WET: {
        "min_humidity": 60.0,
        "max_humidity": 75.0,
        "min_water_depth": 0.1,
        "max_water_depth": 0.5,
        "wetness_factor": 0.25,
        "absorption_gain_min": 1.1,
        "absorption_gain_max": 1.5
    },
    SurfaceWetnessLevel.MODERATELY_WET: {
        "min_humidity": 75.0,
        "max_humidity": 85.0,
        "min_water_depth": 0.5,
        "max_water_depth": 2.0,
        "wetness_factor": 0.5,
        "absorption_gain_min": 1.3,
        "absorption_gain_max": 1.8
    },
    SurfaceWetnessLevel.HEAVILY_WET: {
        "min_humidity": 85.0,
        "max_humidity": 95.0,
        "min_water_depth": 2.0,
        "max_water_depth": 5.0,
        "wetness_factor": 0.75,
        "absorption_gain_min": 1.5,
        "absorption_gain_max": 2.0
    },
    SurfaceWetnessLevel.FLOODED: {
        "min_humidity": 95.0,
        "max_humidity": 100.0,
        "min_water_depth": 5.0,
        "max_water_depth": 100.0,
        "wetness_factor": 1.0,
        "absorption_gain_min": 1.8,
        "absorption_gain_max": 2.5
    }
}


CHANGCHUN_APRIL_MELTING_PATTERN = {
    0: {"temp_range": (-5, 0), "melting_rate": 0.0, "wetness": SurfaceWetnessLevel.DRY},
    1: {"temp_range": (-6, -1), "melting_rate": 0.0, "wetness": SurfaceWetnessLevel.DRY},
    2: {"temp_range": (-7, -2), "melting_rate": 0.0, "wetness": SurfaceWetnessLevel.DRY},
    3: {"temp_range": (-7, -2), "melting_rate": 0.0, "wetness": SurfaceWetnessLevel.DRY},
    4: {"temp_range": (-6, -1), "melting_rate": 0.0, "wetness": SurfaceWetnessLevel.DRY},
    5: {"temp_range": (-4, 1), "melting_rate": 0.1, "wetness": SurfaceWetnessLevel.SLIGHTLY_WET},
    6: {"temp_range": (-2, 4), "melting_rate": 0.3, "wetness": SurfaceWetnessLevel.SLIGHTLY_WET},
    7: {"temp_range": (0, 7), "melting_rate": 0.8, "wetness": SurfaceWetnessLevel.MODERATELY_WET},
    8: {"temp_range": (3, 10), "melting_rate": 1.5, "wetness": SurfaceWetnessLevel.MODERATELY_WET},
    9: {"temp_range": (5, 13), "melting_rate": 2.0, "wetness": SurfaceWetnessLevel.HEAVILY_WET},
    10: {"temp_range": (7, 15), "melting_rate": 2.5, "wetness": SurfaceWetnessLevel.HEAVILY_WET},
    11: {"temp_range": (8, 16), "melting_rate": 2.8, "wetness": SurfaceWetnessLevel.HEAVILY_WET},
    12: {"temp_range": (9, 17), "melting_rate": 3.0, "wetness": SurfaceWetnessLevel.HEAVILY_WET},
    13: {"temp_range": (8, 16), "melting_rate": 2.5, "wetness": SurfaceWetnessLevel.MODERATELY_WET},
    14: {"temp_range": (6, 14), "melting_rate": 1.5, "wetness": SurfaceWetnessLevel.MODERATELY_WET},
    15: {"temp_range": (4, 11), "melting_rate": 0.8, "wetness": SurfaceWetnessLevel.SLIGHTLY_WET},
    16: {"temp_range": (2, 8), "melting_rate": 0.3, "wetness": SurfaceWetnessLevel.SLIGHTLY_WET},
    17: {"temp_range": (0, 5), "melting_rate": 0.1, "wetness": SurfaceWetnessLevel.SLIGHTLY_WET},
    18: {"temp_range": (-2, 2), "melting_rate": 0.0, "wetness": SurfaceWetnessLevel.DRY},
    19: {"temp_range": (-4, 0), "melting_rate": 0.0, "wetness": SurfaceWetnessLevel.DRY},
    20: {"temp_range": (-5, -1), "melting_rate": 0.0, "wetness": SurfaceWetnessLevel.DRY},
    21: {"temp_range": (-6, -2), "melting_rate": 0.0, "wetness": SurfaceWetnessLevel.DRY},
    22: {"temp_range": (-7, -3), "melting_rate": 0.0, "wetness": SurfaceWetnessLevel.DRY},
    23: {"temp_range": (-7, -3), "melting_rate": 0.0, "wetness": SurfaceWetnessLevel.DRY},
}


GROUND_TYPE_WETNESS_SENSITIVITY = {
    "asphalt": {
        "description": "沥青路面",
        "wetness_sensitivity": 1.5,
        "base_absorption_1khz": 0.05,
        "max_absorption_gain": 2.0,
        "low_freq_reflection_enhancement": 1.15,
        "high_freq_absorption_increase": 1.8,
    },
    "concrete": {
        "description": "混凝土路面",
        "wetness_sensitivity": 1.3,
        "base_absorption_1khz": 0.05,
        "max_absorption_gain": 1.8,
        "low_freq_reflection_enhancement": 1.1,
        "high_freq_absorption_increase": 1.6,
    },
    "grass": {
        "description": "草地",
        "wetness_sensitivity": 1.8,
        "base_absorption_1khz": 0.40,
        "max_absorption_gain": 2.0,
        "low_freq_reflection_enhancement": 1.05,
        "high_freq_absorption_increase": 2.0,
    },
    "dirt": {
        "description": "泥土路面",
        "wetness_sensitivity": 2.0,
        "base_absorption_1khz": 0.25,
        "max_absorption_gain": 2.5,
        "low_freq_reflection_enhancement": 1.08,
        "high_freq_absorption_increase": 2.2,
    },
    "gravel": {
        "description": "碎石路面",
        "wetness_sensitivity": 1.6,
        "base_absorption_1khz": 0.20,
        "max_absorption_gain": 1.9,
        "low_freq_reflection_enhancement": 1.03,
        "high_freq_absorption_increase": 1.7,
    },
    "snow": {
        "description": "积雪",
        "wetness_sensitivity": 2.2,
        "base_absorption_1khz": 0.25,
        "max_absorption_gain": 2.5,
        "low_freq_reflection_enhancement": 1.02,
        "high_freq_absorption_increase": 2.0,
    },
}


def calculate_sound_speed(temperature: float, humidity: float = 50.0, pressure: float = 101325.0) -> float:
    T_kelvin = temperature + 273.15
    gamma = 1.4
    R = 287.0
    
    c_ideal = math.sqrt(gamma * R * T_kelvin)
    
    def saturation_vapor_pressure(T):
        if T >= 0:
            a = 6.1121
            b = 18.678
            c = 257.14
            d = 234.5
        else:
            a = 6.1115
            b = 23.036
            c = 279.82
            d = 333.7
        
        exponent = (b - T / d) * T / (c + T)
        Ps = a * math.exp(exponent)
        return Ps * 100.0
    
    Ps = saturation_vapor_pressure(temperature)
    Xw = (humidity / 100.0) * Ps / pressure
    correction = 1 + 0.0008 * Xw
    
    return c_ideal * correction


def calculate_air_absorption(
    frequency: float,
    temperature: float,
    humidity: float,
    pressure: float = 101325.0
) -> float:
    T = temperature + 273.15
    T0 = 293.15
    T01 = 273.16
    ps0 = 101325.0
    
    def saturation_vapor_pressure(T_celsius):
        if T_celsius >= 0:
            a = 6.1121
            b = 18.678
            c = 257.14
            d = 234.5
        else:
            a = 6.1115
            b = 23.036
            c = 279.82
            d = 333.7
        
        exponent = (b - T_celsius / d) * T_celsius / (c + T_celsius)
        Ps = a * math.exp(exponent)
        return Ps * 100.0
    
    Ps = saturation_vapor_pressure(temperature)
    h = (humidity / 100.0) * (Ps / ps0) * (pressure / ps0)
    
    frN = (pressure / ps0) * math.sqrt(T0 / T) * (
        9 + 280 * h * math.exp(-4.17 * (math.pow(T0 / T, 1.0/3.0) - 1))
    )
    
    frO = (pressure / ps0) * (
        24 + 4.04e4 * h * (0.02 + h) / (0.391 + h)
    )
    
    alpha = 8.686 * frequency * frequency * (
        1.84e-11 / (pressure / ps0) * math.sqrt(T0 / T) +
        math.pow(T / T0, -2.5) * (
            0.01278 * math.exp(-2239.1 / T) / (frO + frequency * frequency / frO) +
            0.1068 * math.exp(-3352 / T) / (frN + frequency * frequency / frN)
        )
    )
    
    return max(0.0, alpha)


def determine_wetness_level(
    relative_humidity: float,
    surface_water_depth_mm: float,
    air_temperature: float
) -> SurfaceWetnessLevel:
    for level in reversed(SurfaceWetnessLevel):
        thresholds = WETNESS_LEVEL_THRESHOLDS.get(level, {})
        
        if not thresholds:
            continue
        
        humidity_ok = (
            thresholds.get("min_humidity", 0.0) <= relative_humidity <= thresholds.get("max_humidity", 100.0)
        )
        
        water_depth_ok = (
            thresholds.get("min_water_depth", 0.0) <= surface_water_depth_mm < thresholds.get("max_water_depth", 100.0)
        )
        
        if humidity_ok or water_depth_ok:
            return level
    
    return SurfaceWetnessLevel.DRY


def determine_snow_cover_status(
    snow_depth_cm: float,
    melting_rate: float,
    air_temperature: float
) -> SnowCoverStatus:
    if snow_depth_cm <= 0:
        return SnowCoverStatus.NONE
    
    if melting_rate > 0.5 and air_temperature > 0:
        return SnowCoverStatus.MELTING
    
    if snow_depth_cm > 10.0:
        return SnowCoverStatus.FULL
    elif snow_depth_cm > 5.0:
        return SnowCoverStatus.PARTIAL
    else:
        return SnowCoverStatus.PATCHY


def calculate_wetness_gain_factor(
    wetness_level: SurfaceWetnessLevel,
    ground_type: str,
    frequency: float
) -> float:
    thresholds = WETNESS_LEVEL_THRESHOLDS.get(wetness_level, {})
    sensitivity = GROUND_TYPE_WETNESS_SENSITIVITY.get(ground_type, {})
    
    base_gain_min = thresholds.get("absorption_gain_min", 1.0)
    base_gain_max = thresholds.get("absorption_gain_max", 1.0)
    ground_sensitivity = sensitivity.get("wetness_sensitivity", 1.0)
    
    base_gain = (base_gain_min + base_gain_max) / 2.0
    
    if frequency <= 250:
        freq_factor = 0.8
    elif frequency <= 500:
        freq_factor = 0.9
    elif frequency <= 1000:
        freq_factor = 1.0
    elif frequency <= 2000:
        freq_factor = 1.1
    elif frequency <= 4000:
        freq_factor = 1.2
    else:
        freq_factor = 1.3
    
    effective_gain = base_gain * ground_sensitivity * freq_factor
    
    max_allowed = sensitivity.get("max_absorption_gain", 2.0)
    return min(effective_gain, max_allowed)


def apply_spring_melting_adjustment(
    base_coefficients: WetnessAdjustedCoefficients,
    hour_of_day: int,
    snow_depth_cm: float
) -> WetnessAdjustedCoefficients:
    pattern = CHANGCHUN_APRIL_MELTING_PATTERN.get(hour_of_day, {})
    
    if not pattern:
        return base_coefficients
    
    melting_rate = pattern.get("melting_rate", 0.0)
    wetness = pattern.get("wetness", SurfaceWetnessLevel.DRY)
    
    if melting_rate > 0 and snow_depth_cm > 0:
        melting_factor = min(1.0, melting_rate / 3.0)
        
        additional_absorption = melting_factor * 0.15
        base_coefficients.adjusted_absorption = min(
            0.95,
            base_coefficients.adjusted_absorption + additional_absorption
        )
        base_coefficients.adjusted_reflection = 1.0 - base_coefficients.adjusted_absorption
        
        base_coefficients.low_freq_reflection_enhancement = min(
            1.25,
            base_coefficients.low_freq_reflection_enhancement * (1 + melting_factor * 0.15)
        )
        base_coefficients.high_freq_absorption_increase = min(
            2.5,
            base_coefficients.high_freq_absorption_increase * (1 + melting_factor * 0.2)
        )
        
        base_coefficients.effective_absorption = base_coefficients.adjusted_absorption
        base_coefficients.effective_reflection = base_coefficients.adjusted_reflection
    
    return base_coefficients


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class SeasonalEnvironmentCoupling:
    def __init__(self):
        self.logger = get_logger("seasonal_environment_coupling")
        
        self.settings = get_settings()
        
        self._current_factors: Optional[SeasonalEnvironmentalFactors] = None
        
        self._last_update_time: Optional[datetime] = None
        
        self.logger.info("SeasonalEnvironmentCoupling initialized for Changchun April")
    
    def calculate_environmental_factors(
        self,
        air_temperature: float,
        relative_humidity: float,
        air_pressure: float = 1013.25,
        snow_depth_cm: float = 0.0,
        surface_water_depth_mm: float = 0.0,
        hour_of_day: Optional[int] = None,
        month: Optional[int] = None
    ) -> SeasonalEnvironmentalFactors:
        trace_key = performance_logger.start("calculate_env_factors")
        
        try:
            if hour_of_day is None:
                hour_of_day = datetime.now().hour
            
            if month is None:
                month = datetime.now().month
            
            is_april = (month == 4)
            
            sound_speed = calculate_sound_speed(
                air_temperature,
                relative_humidity,
                air_pressure * 100.0
            )
            
            air_absorption_1khz = calculate_air_absorption(
                1000.0,
                air_temperature,
                relative_humidity,
                air_pressure * 100.0
            )
            
            if is_april:
                april_pattern = CHANGCHUN_APRIL_MELTING_PATTERN.get(hour_of_day, {})
                if april_pattern:
                    temp_range = april_pattern.get("temp_range", (-5, 5))
                    if not (temp_range[0] <= air_temperature <= temp_range[1]):
                        air_temperature = (temp_range[0] + temp_range[1]) / 2
                    
                    melting_rate = april_pattern.get("melting_rate", 0.0)
                    wetness_level = april_pattern.get("wetness", SurfaceWetnessLevel.DRY)
                else:
                    melting_rate = 0.0
                    wetness_level = SurfaceWetnessLevel.DRY
            else:
                wetness_level = determine_wetness_level(
                    relative_humidity,
                    surface_water_depth_mm,
                    air_temperature
                )
                melting_rate = 0.0
            
            snow_status = determine_snow_cover_status(
                snow_depth_cm,
                melting_rate,
                air_temperature
            )
            
            thresholds = WETNESS_LEVEL_THRESHOLDS.get(wetness_level, {})
            wetness_factor = thresholds.get("wetness_factor", 0.0)
            
            if is_april and snow_depth_cm > 0 and melting_rate > 0:
                surface_water_depth_mm = snow_depth_cm * 10.0 * min(1.0, melting_rate / 3.0)
            
            factors = SeasonalEnvironmentalFactors(
                timestamp=datetime.now(),
                air_temperature=air_temperature,
                relative_humidity=relative_humidity,
                air_pressure=air_pressure,
                sound_speed=sound_speed,
                air_absorption_1khz=air_absorption_1khz,
                surface_wetness=wetness_level,
                wetness_factor=wetness_factor,
                snow_cover_status=snow_status,
                snow_depth_cm=snow_depth_cm,
                melting_status=(melting_rate > 0.0),
                melting_rate_cm_hour=melting_rate,
                surface_water_depth_mm=surface_water_depth_mm,
                ground_temperature=air_temperature - 2.0
            )
            
            self._current_factors = factors
            self._last_update_time = datetime.now()
            
            performance_logger.end(trace_key, success=True)
            
            self.logger.debug(
                f"Environmental factors calculated: "
                f"T={air_temperature:.1f}°C, "
                f"H={relative_humidity:.1f}%, "
                f"c={sound_speed:.1f}m/s, "
                f"wetness={wetness_level.value}, "
                f"snow={snow_status.value} ({snow_depth_cm:.1f}cm), "
                f"melting={melting_rate:.2f}cm/h"
            )
            
            return factors
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to calculate environmental factors: {str(e)}")
            raise
    
    def adjust_absorption_coefficients(
        self,
        base_absorption: float,
        ground_type: str,
        frequency: float,
        environmental_factors: Optional[SeasonalEnvironmentalFactors] = None
    ) -> WetnessAdjustedCoefficients:
        if environmental_factors is None:
            environmental_factors = self._current_factors
        
        if environmental_factors is None:
            return WetnessAdjustedCoefficients(
                original_absorption=base_absorption,
                adjusted_absorption=base_absorption,
                original_reflection=1.0 - base_absorption,
                adjusted_reflection=1.0 - base_absorption,
                wetness_gain_factor=1.0,
                frequency_dependent_factor=1.0,
                low_freq_reflection_enhancement=1.0,
                high_freq_absorption_increase=1.0,
                effective_absorption=base_absorption,
                effective_reflection=1.0 - base_absorption
            )
        
        wetness_gain = calculate_wetness_gain_factor(
            environmental_factors.surface_wetness,
            ground_type,
            frequency
        )
        
        sensitivity = GROUND_TYPE_WETNESS_SENSITIVITY.get(ground_type, {})
        
        if frequency <= 250:
            freq_absorption_factor = 0.8
            low_freq_enhancement = sensitivity.get("low_freq_reflection_enhancement", 1.0)
        elif frequency <= 500:
            freq_absorption_factor = 0.9
            low_freq_enhancement = sensitivity.get("low_freq_reflection_enhancement", 1.0) * 0.95
        elif frequency <= 1000:
            freq_absorption_factor = 1.0
            low_freq_enhancement = 1.0
        elif frequency <= 2000:
            freq_absorption_factor = 1.1
            low_freq_enhancement = 1.0
        elif frequency <= 4000:
            freq_absorption_factor = 1.2
            low_freq_enhancement = 1.0
        else:
            freq_absorption_factor = 1.3
            low_freq_enhancement = 1.0
        
        high_freq_increase = sensitivity.get("high_freq_absorption_increase", 1.0)
        if frequency > 1000:
            high_freq_factor = high_freq_increase
        else:
            high_freq_factor = 1.0
        
        effective_gain = wetness_gain * freq_absorption_factor * high_freq_factor
        
        adjusted_absorption = base_absorption * effective_gain
        adjusted_absorption = min(0.95, max(0.01, adjusted_absorption))
        
        adjusted_reflection = 1.0 - adjusted_absorption
        
        effective_absorption = adjusted_absorption
        effective_reflection = adjusted_reflection
        
        coefficients = WetnessAdjustedCoefficients(
            original_absorption=base_absorption,
            adjusted_absorption=adjusted_absorption,
            original_reflection=1.0 - base_absorption,
            adjusted_reflection=adjusted_reflection,
            wetness_gain_factor=wetness_gain,
            frequency_dependent_factor=freq_absorption_factor,
            low_freq_reflection_enhancement=low_freq_enhancement,
            high_freq_absorption_increase=high_freq_factor,
            effective_absorption=effective_absorption,
            effective_reflection=effective_reflection
        )
        
        if environmental_factors.melting_status:
            hour = datetime.now().hour if self._last_update_time is None else self._last_update_time.hour
            coefficients = apply_spring_melting_adjustment(
                coefficients,
                hour,
                environmental_factors.snow_depth_cm
            )
        
        return coefficients
    
    def get_frequency_dependent_response(
        self,
        ground_type: str,
        environmental_factors: Optional[SeasonalEnvironmentalFactors] = None
    ) -> Dict[float, WetnessAdjustedCoefficients]:
        if environmental_factors is None:
            environmental_factors = self._current_factors
        
        sensitivity = GROUND_TYPE_WETNESS_SENSITIVITY.get(ground_type, {})
        base_absorption = sensitivity.get("base_absorption_1khz", 0.1)
        
        frequencies = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
        
        response = {}
        for freq in frequencies:
            freq_ratio = 1.0
            if freq < 500:
                freq_ratio = 0.7
            elif freq < 1000:
                freq_ratio = 0.85
            elif freq < 2000:
                freq_ratio = 1.0
            elif freq < 4000:
                freq_ratio = 1.15
            else:
                freq_ratio = 1.3
            
            freq_base_absorption = base_absorption * freq_ratio
            freq_base_absorption = min(0.9, max(0.01, freq_base_absorption))
            
            response[freq] = self.adjust_absorption_coefficients(
                freq_base_absorption,
                ground_type,
                freq,
                environmental_factors
            )
        
        return response
    
    def get_changchun_april_report(
        self,
        hour_of_day: Optional[int] = None,
        snow_depth_cm: float = 5.0,
        air_temperature: Optional[float] = None
    ) -> Dict[str, Any]:
        if hour_of_day is None:
            hour_of_day = datetime.now().hour
        
        pattern = CHANGCHUN_APRIL_MELTING_PATTERN.get(hour_of_day, {})
        
        if air_temperature is None:
            temp_range = pattern.get("temp_range", (-5, 5))
            air_temperature = (temp_range[0] + temp_range[1]) / 2
        
        melting_rate = pattern.get("melting_rate", 0.0)
        wetness_level = pattern.get("wetness", SurfaceWetnessLevel.DRY)
        
        factors = self.calculate_environmental_factors(
            air_temperature=air_temperature,
            relative_humidity=65.0,
            snow_depth_cm=snow_depth_cm,
            hour_of_day=hour_of_day,
            month=4
        )
        
        ground_types = ["asphalt", "concrete", "grass", "dirt"]
        ground_responses = {}
        
        for gt in ground_types:
            response = self.get_frequency_dependent_response(gt, factors)
            gt_info = GROUND_TYPE_WETNESS_SENSITIVITY.get(gt, {})
            
            freq_summary = {}
            for freq, coeff in response.items():
                freq_summary[freq] = {
                    "original_alpha": coeff.original_absorption,
                    "adjusted_alpha": coeff.adjusted_absorption,
                    "gain_factor": coeff.wetness_gain_factor,
                    "effective_alpha": coeff.effective_absorption
                }
            
            ground_responses[gt] = {
                "name": gt_info.get("description", gt),
                "wetness_sensitivity": gt_info.get("wetness_sensitivity", 1.0),
                "frequency_response": freq_summary
            }
        
        return {
            "report_time": datetime.now().isoformat(),
            "hour_of_day": hour_of_day,
            "is_april": True,
            
            "environmental_factors": factors.to_dict(),
            
            "melting_pattern": {
                "temperature_range": pattern.get("temp_range"),
                "melting_rate_cm_hour": melting_rate,
                "wetness_level": wetness_level.value if wetness_level else None
            },
            
            "ground_responses": ground_responses,
            
            "key_observations": self._generate_key_observations(factors, ground_responses),
            
            "acoustic_implications": self._generate_acoustic_implications(factors)
        }
    
    def _generate_key_observations(
        self,
        factors: SeasonalEnvironmentalFactors,
        ground_responses: Dict[str, Any]
    ) -> List[str]:
        observations = []
        
        if factors.melting_status:
            observations.append(
                f"当前处于融雪期，融化速率 {factors.melting_rate_cm_hour:.2f} cm/h，"
                f"地面湿润度 {factors.surface_wetness.value}"
            )
        
        wetness_factor = factors.wetness_factor
        if wetness_factor >= 0.75:
            observations.append("地面高度湿润，吸声系数增益可达2.0倍")
        elif wetness_factor >= 0.5:
            observations.append("地面中等湿润，吸声系数增益约1.5-1.8倍")
        elif wetness_factor >= 0.25:
            observations.append("地面轻微湿润，吸声系数增益约1.1-1.5倍")
        
        for gt_name, gt_data in ground_responses.items():
            freq_response = gt_data.get("frequency_response", {})
            if 1000 in freq_response:
                coeff = freq_response[1000]
                gain = coeff.get("gain_factor", 1.0)
                if gain > 1.5:
                    observations.append(
                        f"{gt_data.get('name', gt_name)}的1kHz吸声系数增益达{gain:.2f}倍"
                    )
        
        if not observations:
            observations.append("地面条件干燥，声学特性无显著变化")
        
        return observations
    
    def _generate_acoustic_implications(
        self,
        factors: SeasonalEnvironmentalFactors
    ) -> List[str]:
        implications = []
        
        if factors.melting_status:
            implications.append(
                "融雪期间：低频反射增强（+10-15%），高频吸收增加（+60-80%）。"
                "城市声景呈现'低频轰鸣、高频柔和'的特点。"
            )
        
        if factors.surface_wetness in [SurfaceWetnessLevel.HEAVILY_WET, SurfaceWetnessLevel.FLOODED]:
            implications.append(
                "高度湿润地面：沥青路面反射特性接近水面，低频能量显著增强。"
                "交通噪音的低频分量传播距离增加。"
            )
        
        if factors.snow_cover_status in [SnowCoverStatus.FULL, SnowCoverStatus.PARTIAL]:
            implications.append(
                "积雪覆盖：雪地对高频吸声效果显著，但对低频影响较小。"
                "整体声环境相对安静，但低频交通噪音仍可远距离传播。"
            )
        
        if factors.snow_cover_status == SnowCoverStatus.MELTING:
            implications.append(
                "融雪状态：积雪逐渐融化，形成水膜。"
                "声学特性处于动态变化中，建议增加监测频率。"
            )
        
        if factors.air_temperature > 5 and factors.melting_rate_cm_hour > 0:
            implications.append(
                "白天融雪高峰期：地表形成水膜，反射系数增加。"
                "交通噪音的干涉效应可能增强，声级波动加剧。"
            )
        
        if not implications:
            implications.append(
                "当前声学条件稳定，可按常规方案进行噪音评估。"
            )
        
        return implications
    
    def get_current_factors(self) -> Optional[SeasonalEnvironmentalFactors]:
        return self._current_factors


def get_seasonal_environment_coupling() -> SeasonalEnvironmentCoupling:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(SeasonalEnvironmentCoupling)
