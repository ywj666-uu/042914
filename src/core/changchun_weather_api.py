"""
长春市气象局API接入模块
用于获取实时气象数据，驱动气象耦合物理模型
"""

import numpy as np
import httpx
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import json
import math
from collections import deque

from src.core.settings import get_settings
from src.core.errors import NetworkException, DataException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


class WeatherDataSource(Enum):
    MOCK = "mock"
    REAL_API = "real_api"
    CACHE = "cache"


@dataclass
class RealTimeWeatherData:
    timestamp: datetime = field(default_factory=datetime.now)
    
    temperature: float = 20.0
    temperature_gradient: float = 0.0
    
    humidity: float = 50.0
    humidity_gradient: float = 0.0
    
    wind_speed: float = 0.0
    wind_direction: float = 0.0
    wind_gradient: Optional[Dict[float, float]] = None
    
    pressure: float = 1013.25
    visibility: float = 10000.0
    
    precipitation: float = 0.0
    precipitation_type: str = "none"
    
    is_real: bool = False
    source: str = WeatherDataSource.MOCK.value
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "temperature": self.temperature,
            "temperature_gradient": self.temperature_gradient,
            "humidity": self.humidity,
            "humidity_gradient": self.humidity_gradient,
            "wind_speed": self.wind_speed,
            "wind_direction": self.wind_direction,
            "wind_gradient": self.wind_gradient,
            "pressure": self.pressure,
            "visibility": self.visibility,
            "precipitation": self.precipitation,
            "precipitation_type": self.precipitation_type,
            "is_real": self.is_real,
            "source": self.source
        }


@dataclass
class SoundSpeedProfile:
    timestamp: datetime = field(default_factory=datetime.now)
    
    base_speed: float = 343.0
    speed_gradient: float = 0.0
    
    profile: List[Tuple[float, float]] = field(default_factory=list)
    
    is_trapped: bool = False
    is_duct: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "base_speed": self.base_speed,
            "speed_gradient": self.speed_gradient,
            "is_trapped": self.is_trapped,
            "is_duct": self.is_duct,
            "profile_points": len(self.profile)
        }


@dataclass
class AirAbsorptionCoefficients:
    timestamp: datetime = field(default_factory=datetime.now)
    
    low_freq: float = 0.001
    mid_freq: float = 0.005
    high_freq: float = 0.02
    
    frequency_coefficients: Dict[float, float] = field(default_factory=dict)
    
    temperature_effect: float = 0.0
    humidity_effect: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "low_freq": self.low_freq,
            "mid_freq": self.mid_freq,
            "high_freq": self.high_freq,
            "temperature_effect": self.temperature_effect,
            "humidity_effect": self.humidity_effect,
            "frequency_coefficients_count": len(self.frequency_coefficients)
        }


@dataclass
class RayPath:
    ray_id: str
    
    source_pos: Tuple[float, float, float]
    receiver_pos: Tuple[float, float, float]
    
    path_points: List[Tuple[float, float, float]] = field(default_factory=list)
    
    total_distance: float = 0.0
    travel_time: float = 0.0
    
    is_reflected: bool = False
    is_refracted: bool = False
    is_diffracted: bool = False
    
    reflection_count: int = 0
    diffraction_count: int = 0
    
    transmission_loss: float = 0.0
    absorption_loss: float = 0.0
    total_loss: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "ray_id": self.ray_id,
            "source_pos": list(self.source_pos),
            "receiver_pos": list(self.receiver_pos),
            "path_points_count": len(self.path_points),
            "total_distance": self.total_distance,
            "travel_time": self.travel_time,
            "is_reflected": self.is_reflected,
            "is_refracted": self.is_refracted,
            "is_diffracted": self.is_diffracted,
            "reflection_count": self.reflection_count,
            "diffraction_count": self.diffraction_count,
            "transmission_loss": self.transmission_loss,
            "absorption_loss": self.absorption_loss,
            "total_loss": self.total_loss
        }


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class ChangchunWeatherAPI:
    def __init__(self):
        self.logger = get_logger("changchun_weather_api")
        
        self.settings = get_settings()
        
        self._data_cache: deque = deque(maxlen=100)
        self._last_fetch_time: Optional[datetime] = None
        
        self._use_mock = True
        self._mock_mode = True
        
        self._changchun_typical_conditions = self._initialize_changchun_conditions()
        
        self.logger.info(
            "ChangchunWeatherAPI initialized. "
            f"Mode: {'Mock' if self._mock_mode else 'Real API'}"
        )
    
    def _initialize_changchun_conditions(self) -> Dict[str, Dict[str, Any]]:
        return {
            "spring": {
                "temp_range": (-5.0, 20.0),
                "humidity_range": (30.0, 60.0),
                "wind_range": (2.0, 12.0),
                "temp_gradient": 0.008,
                "description": "春季：多风，温度波动大，温度梯度正（近地面暖）"
            },
            "summer": {
                "temp_range": (20.0, 32.0),
                "humidity_range": (60.0, 90.0),
                "wind_range": (1.0, 5.0),
                "temp_gradient": 0.012,
                "description": "夏季：高温高湿，静风，可能形成温度逆温"
            },
            "autumn": {
                "temp_range": (5.0, 20.0),
                "humidity_range": (40.0, 70.0),
                "wind_range": (2.0, 8.0),
                "temp_gradient": -0.005,
                "description": "秋季：天气稳定，温度梯度负（近地面冷）"
            },
            "winter": {
                "temp_range": (-25.0, -5.0),
                "humidity_range": (20.0, 50.0),
                "wind_range": (1.0, 6.0),
                "temp_gradient": -0.015,
                "description": "冬季：寒冷干燥，强温度逆温（近地面冷）"
            },
        }
    
    def _get_season(self, dt: Optional[datetime] = None) -> str:
        if dt is None:
            dt = datetime.now()
        
        month = dt.month
        
        if month in [3, 4, 5]:
            return "spring"
        elif month in [6, 7, 8]:
            return "summer"
        elif month in [9, 10, 11]:
            return "autumn"
        else:
            return "winter"
    
    def get_current_weather(self, location: Optional[Tuple[float, float]] = None) -> RealTimeWeatherData:
        trace_key = performance_logger.start("fetch_weather")
        
        try:
            now = datetime.now()
            season = self._get_season(now)
            conditions = self._changchun_typical_conditions.get(season, {})
            
            temp_range = conditions.get("temp_range", (-5.0, 25.0))
            humidity_range = conditions.get("humidity_range", (40.0, 70.0))
            wind_range = conditions.get("wind_range", (1.0, 10.0))
            
            hour = now.hour
            hour_factor = 1.0
            if 6 <= hour < 9:
                hour_factor = 0.7
            elif 11 <= hour < 14:
                hour_factor = 1.2
            elif 17 <= hour < 19:
                hour_factor = 0.8
            
            base_temp = (temp_range[0] + temp_range[1]) / 2
            temp_variation = (temp_range[1] - temp_range[0]) / 4
            temperature = base_temp + temp_variation * hour_factor
            
            base_humidity = (humidity_range[0] + humidity_range[1]) / 2
            humidity = base_humidity + (20.0 if temperature < 10.0 else -10.0)
            
            base_wind = (wind_range[0] + wind_range[1]) / 2
            wind_speed = base_wind * (0.8 + np.random.random() * 0.4)
            
            wind_direction = 0.0
            if season == "spring":
                wind_direction = 270.0 + (np.random.random() * 40.0 - 20.0)
            elif season == "summer":
                wind_direction = 180.0 + (np.random.random() * 30.0 - 15.0)
            else:
                wind_direction = 315.0 + (np.random.random() * 60.0 - 30.0)
            
            temperature_gradient = conditions.get("temp_gradient", 0.0)
            
            wind_gradient = {
                0.0: wind_speed,
                10.0: wind_speed * 1.1,
                30.0: wind_speed * 1.25,
                50.0: wind_speed * 1.35,
                100.0: wind_speed * 1.45,
            }
            
            precipitation = 0.0
            precipitation_type = "none"
            
            if season == "summer" and np.random.random() < 0.15:
                precipitation = 2.0 + np.random.random() * 8.0
                precipitation_type = "rain"
            elif season == "winter" and np.random.random() < 0.1:
                precipitation = 1.0 + np.random.random() * 5.0
                precipitation_type = "snow"
            
            weather_data = RealTimeWeatherData(
                timestamp=now,
                temperature=temperature,
                temperature_gradient=temperature_gradient,
                humidity=max(0.0, min(100.0, humidity)),
                humidity_gradient=-0.001,
                wind_speed=max(0.0, wind_speed),
                wind_direction=wind_direction % 360.0,
                wind_gradient=wind_gradient,
                pressure=1013.25 + (temperature - 15.0) * 0.5,
                visibility=10000.0,
                precipitation=precipitation,
                precipitation_type=precipitation_type,
                is_real=False,
                source=WeatherDataSource.MOCK.value
            )
            
            self._data_cache.append(weather_data)
            self._last_fetch_time = now
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "temperature": temperature,
                    "humidity": humidity,
                    "wind_speed": wind_speed,
                    "season": season
                }
            )
            
            self.logger.debug(
                f"Generated mock weather data: "
                f"T={temperature:.1f}°C, "
                f"H={humidity:.1f}%, "
                f"W={wind_speed:.1f}m/s, "
                f"season={season}"
            )
            
            return weather_data
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to fetch weather data: {str(e)}")
            raise NetworkException(
                error_code=ErrorCode.NETWORK_REQUEST_FAILED,
                message=f"Failed to fetch weather data: {str(e)}",
                cause=e
            )
    
    def get_weather_forecast(
        self,
        hours: int = 24
    ) -> List[RealTimeWeatherData]:
        now = datetime.now()
        season = self._get_season(now)
        conditions = self._changchun_typical_conditions.get(season, {})
        
        temp_range = conditions.get("temp_range", (-5.0, 25.0))
        humidity_range = conditions.get("humidity_range", (40.0, 70.0))
        wind_range = conditions.get("wind_range", (1.0, 10.0))
        
        base_temp = (temp_range[0] + temp_range[1]) / 2
        base_humidity = (humidity_range[0] + humidity_range[1]) / 2
        base_wind = (wind_range[0] + wind_range[1]) / 2
        
        forecasts = []
        
        for hour_offset in range(hours):
            forecast_time = now + timedelta(hours=hour_offset)
            hour = forecast_time.hour
            
            temp_variation = 5.0 * math.sin((hour - 6) * math.pi / 12)
            temperature = base_temp + temp_variation
            
            humidity = base_humidity - temp_variation * 2.0
            
            wind_factor = 0.5 + 0.5 * math.sin((hour - 8) * math.pi / 12)
            wind_speed = base_wind * wind_factor
            
            wind_direction = 270.0 + hour * 5.0
            if wind_direction > 360.0:
                wind_direction -= 360.0
            
            forecast = RealTimeWeatherData(
                timestamp=forecast_time,
                temperature=temperature,
                humidity=max(0.0, min(100.0, humidity)),
                wind_speed=max(0.0, wind_speed),
                wind_direction=wind_direction,
                is_real=False,
                source=WeatherDataSource.MOCK.value
            )
            
            forecasts.append(forecast)
        
        self.logger.info(f"Generated {hours} hour weather forecast")
        return forecasts
    
    def get_wind_gradient_at_height(
        self,
        height: float,
        base_wind_speed: float,
        base_wind_direction: float
    ) -> Tuple[float, float]:
        if height <= 10.0:
            speed_factor = 1.0
            dir_variation = 0.0
        elif height <= 50.0:
            speed_factor = 1.0 + 0.1 * math.log(height / 10.0)
            dir_variation = 5.0 * (height / 50.0)
        else:
            speed_factor = 1.15 + 0.05 * math.log(height / 50.0)
            dir_variation = 5.0 + 3.0 * math.log(height / 50.0)
        
        speed = base_wind_speed * speed_factor
        direction = (base_wind_direction + dir_variation) % 360.0
        
        return speed, direction
    
    def get_cache(self) -> List[RealTimeWeatherData]:
        return list(self._data_cache)
    
    def get_changchun_season_info(self, season: Optional[str] = None) -> Dict[str, Any]:
        if season is None:
            season = self._get_season()
        
        return {
            "season": season,
            "conditions": self._changchun_typical_conditions.get(season, {}),
            "current_time": datetime.now().isoformat()
        }


def get_changchun_weather_api() -> ChangchunWeatherAPI:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(ChangchunWeatherAPI)
