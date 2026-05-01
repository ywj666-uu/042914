"""
气象耦合物理模型
根据温度、风速风向、相对湿度动态计算声波传播参数
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import math

from src.core.settings import get_settings
from src.core.errors import ModelException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle

from src.core.changchun_weather_api import (
    RealTimeWeatherData,
    SoundSpeedProfile,
    AirAbsorptionCoefficients,
    RayPath,
    ChangchunWeatherAPI
)


class FrequencyBand(Enum):
    BAND_63_HZ = 63
    BAND_125_HZ = 125
    BAND_250_HZ = 250
    BAND_500_HZ = 500
    BAND_1000_HZ = 1000
    BAND_2000_HZ = 2000
    BAND_4000_HZ = 4000
    BAND_8000_HZ = 8000
    BAND_16000_HZ = 16000


class RayType(Enum):
    DIRECT = "direct"
    REFLECTED = "reflected"
    REFRACTED = "refracted"
    DIFFRACTED = "diffracted"


@dataclass
class SoundRay:
    ray_id: str
    start_pos: Tuple[float, float, float]
    initial_direction: Tuple[float, float, float]
    
    points: List[Tuple[float, float, float]] = field(default_factory=list)
    sound_speeds: List[float] = field(default_factory=list)
    
    travel_time: float = 0.0
    total_distance: float = 0.0
    
    is_valid: bool = True
    hit_ground: bool = False
    hit_obstacle: bool = False
    exits_boundary: bool = False
    
    final_pos: Optional[Tuple[float, float, float]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "ray_id": self.ray_id,
            "start_pos": list(self.start_pos),
            "points_count": len(self.points),
            "travel_time": self.travel_time,
            "total_distance": self.total_distance,
            "is_valid": self.is_valid,
            "hit_ground": self.hit_ground,
            "hit_obstacle": self.hit_obstacle,
            "exits_boundary": self.exits_boundary
        }


@dataclass
class SoundWavefront:
    timestamp: datetime = field(default_factory=datetime.now)
    wavefront_id: str = ""
    
    source_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    frequency: float = 1000.0
    
    rays: List[SoundRay] = field(default_factory=list)
    
    max_distance: float = 0.0
    min_distance: float = 0.0
    
    isotropic_distortion: float = 0.0
    ducting_effect: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "wavefront_id": self.wavefront_id,
            "source_pos": list(self.source_pos),
            "frequency": self.frequency,
            "rays_count": len(self.rays),
            "max_distance": self.max_distance,
            "min_distance": self.min_distance,
            "isotropic_distortion": self.isotropic_distortion,
            "ducting_effect": self.ducting_effect
        }


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class MeteorologicalCouplingModel:
    def __init__(self):
        self.logger = get_logger("meteorological_coupling")
        
        self.settings = get_settings()
        
        self._standard_temp = 20.0
        self._standard_pressure = 101325.0
        self._standard_sound_speed = 343.0
        
        self._weather_api: Optional[ChangchunWeatherAPI] = None
        
        self._frequency_bands = [
            FrequencyBand.BAND_63_HZ,
            FrequencyBand.BAND_125_HZ,
            FrequencyBand.BAND_250_HZ,
            FrequencyBand.BAND_500_HZ,
            FrequencyBand.BAND_1000_HZ,
            FrequencyBand.BAND_2000_HZ,
            FrequencyBand.BAND_4000_HZ,
            FrequencyBand.BAND_8000_HZ,
        ]
        
        self.logger.info("MeteorologicalCouplingModel initialized")
    
    def _get_weather_api(self) -> ChangchunWeatherAPI:
        if self._weather_api is None:
            from src.core.changchun_weather_api import get_changchun_weather_api
            self._weather_api = get_changchun_weather_api()
        return self._weather_api
    
    def calculate_sound_speed(
        self,
        temperature: float,
        humidity: float = 50.0,
        pressure: float = 101325.0
    ) -> float:
        T_kelvin = temperature + 273.15
        
        gamma = 1.4
        R = 287.0
        
        c_ideal = math.sqrt(gamma * R * T_kelvin)
        
        Ps = self._saturation_vapor_pressure(temperature)
        Xw = (humidity / 100.0) * Ps / pressure
        
        correction = 1 + 0.0008 * Xw
        
        sound_speed = c_ideal * correction
        
        return sound_speed
    
    def _saturation_vapor_pressure(self, temperature: float) -> float:
        T = temperature
        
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
    
    def calculate_sound_speed_gradient(
        self,
        temperature_gradient: float,
        wind_gradient: float = 0.0,
        temperature: float = 20.0
    ) -> float:
        c0 = self.calculate_sound_speed(temperature)
        
        dc_dT = 0.606
        
        dc_dt = dc_dT * temperature_gradient
        
        dc_dz = dc_dt + wind_gradient
        
        return dc_dz
    
    def calculate_sound_speed_profile(
        self,
        weather_data: RealTimeWeatherData,
        max_height: float = 500.0,
        step: float = 10.0
    ) -> SoundSpeedProfile:
        trace_key = performance_logger.start("calculate_speed_profile")
        
        try:
            heights = np.arange(0.0, max_height + step, step)
            profile: List[Tuple[float, float]] = []
            
            base_speed = self.calculate_sound_speed(
                weather_data.temperature,
                weather_data.humidity,
                weather_data.pressure * 100.0
            )
            
            temp_gradient = weather_data.temperature_gradient
            wind_gradient_data = weather_data.wind_gradient or {}
            
            overall_gradient = 0.0
            is_trapped = False
            is_duct = False
            
            for h in heights:
                T_h = weather_data.temperature + temp_gradient * h
                
                wind_speed_h = weather_data.wind_speed
                for h_layer in sorted(wind_gradient_data.keys()):
                    if h >= float(h_layer):
                        wind_speed_h = wind_gradient_data[float(h_layer)]
                
                c_h = self.calculate_sound_speed(
                    T_h,
                    weather_data.humidity,
                    weather_data.pressure * 100.0
                )
                
                c_eff = c_h + wind_speed_h * 0.5
                
                profile.append((float(h), float(c_eff)))
            
            if len(profile) >= 2:
                speed_gradients = []
                for i in range(1, len(profile)):
                    dh = profile[i][0] - profile[i-1][0]
                    dc = profile[i][1] - profile[i-1][1]
                    if dh > 0:
                        speed_gradients.append(dc / dh)
                
                overall_gradient = np.mean(speed_gradients) if speed_gradients else 0.0
                
                if overall_gradient < -0.05:
                    is_trapped = True
                    is_duct = True
                elif overall_gradient > 0.05:
                    is_trapped = False
                    is_duct = False
            
            speed_profile = SoundSpeedProfile(
                timestamp=weather_data.timestamp,
                base_speed=base_speed,
                speed_gradient=overall_gradient,
                profile=profile,
                is_trapped=is_trapped,
                is_duct=is_duct
            )
            
            performance_logger.end(trace_key, success=True)
            
            self.logger.debug(
                f"Calculated sound speed profile: "
                f"base_speed={base_speed:.2f} m/s, "
                f"gradient={overall_gradient:.4f} s^-1, "
                f"trapped={is_trapped}, duct={is_duct}"
            )
            
            return speed_profile
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to calculate sound speed profile: {str(e)}")
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"Failed to calculate sound speed profile: {str(e)}",
                cause=e
            )
    
    def calculate_air_absorption(
        self,
        frequency: float,
        temperature: float,
        humidity: float,
        pressure: float = 101325.0
    ) -> float:
        T = temperature + 273.15
        T0 = 293.15
        T01 = 273.16
        
        ps0 = 101325.0
        
        Ps = self._saturation_vapor_pressure(temperature)
        h = (humidity / 100.0) * (Ps / ps0) * (pressure / ps0)
        
        frN = (pressure / ps0) * (
            (T0 / T) ** 0.5
        ) * (
            9 + 280 * h * math.exp(-4.17 * ((T0 / T) ** (1/3) - 1))
        )
        
        frO = (pressure / ps0) * (
            24 + 4.04e4 * h * (0.02 + h) / (0.391 + h)
        )
        
        alpha = (
            8.686 * frequency * frequency * (
                1.84e-11 / (pressure / ps0) * math.sqrt(T0 / T) +
                (T / T0) ** (-5/2) * (
                    0.01278 * math.exp(-2239.1 / T) / (frO + frequency * frequency / frO) +
                    0.1068 * math.exp(-3352 / T) / (frN + frequency * frequency / frN)
                )
            )
        )
        
        return max(0.0, alpha)
    
    def calculate_air_absorption_coefficients(
        self,
        weather_data: RealTimeWeatherData
    ) -> AirAbsorptionCoefficients:
        trace_key = performance_logger.start("calculate_absorption")
        
        try:
            freq_coefficients: Dict[float, float] = {}
            
            for band in self._frequency_bands:
                freq = band.value
                alpha = self.calculate_air_absorption(
                    freq,
                    weather_data.temperature,
                    weather_data.humidity,
                    weather_data.pressure * 100.0
                )
                freq_coefficients[freq] = alpha
            
            low_freq = np.mean([
                freq_coefficients.get(63, 0.001),
                freq_coefficients.get(125, 0.001),
                freq_coefficients.get(250, 0.001)
            ])
            
            mid_freq = np.mean([
                freq_coefficients.get(500, 0.005),
                freq_coefficients.get(1000, 0.005)
            ])
            
            high_freq = np.mean([
                freq_coefficients.get(2000, 0.02),
                freq_coefficients.get(4000, 0.02),
                freq_coefficients.get(8000, 0.02)
            ])
            
            alpha_0 = self.calculate_air_absorption(
                1000.0,
                20.0,
                50.0,
                101325.0
            )
            
            alpha_temp = self.calculate_air_absorption(
                1000.0,
                weather_data.temperature,
                50.0,
                weather_data.pressure * 100.0
            )
            
            alpha_humidity = self.calculate_air_absorption(
                1000.0,
                20.0,
                weather_data.humidity,
                101325.0
            )
            
            temp_effect = (alpha_temp - alpha_0) / alpha_0 if alpha_0 > 0 else 0.0
            humidity_effect = (alpha_humidity - alpha_0) / alpha_0 if alpha_0 > 0 else 0.0
            
            coefficients = AirAbsorptionCoefficients(
                timestamp=weather_data.timestamp,
                low_freq=float(low_freq),
                mid_freq=float(mid_freq),
                high_freq=float(high_freq),
                frequency_coefficients=freq_coefficients,
                temperature_effect=float(temp_effect),
                humidity_effect=float(humidity_effect)
            )
            
            performance_logger.end(trace_key, success=True)
            
            self.logger.debug(
                f"Calculated air absorption coefficients: "
                f"low={low_freq:.6f}, mid={mid_freq:.6f}, high={high_freq:.6f}"
            )
            
            return coefficients
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to calculate air absorption coefficients: {str(e)}")
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"Failed to calculate air absorption coefficients: {str(e)}",
                cause=e
            )
    
    def calculate_absorption_loss(
        self,
        distance: float,
        frequency: float,
        absorption_coeff: float
    ) -> float:
        alpha_db_per_m = absorption_coeff * 0.1
        
        loss_db = alpha_db_per_m * distance
        
        return max(0.0, loss_db)
    
    def trace_ray(
        self,
        ray_id: str,
        start_pos: Tuple[float, float, float],
        direction: Tuple[float, float, float],
        speed_profile: SoundSpeedProfile,
        weather_data: RealTimeWeatherData,
        max_distance: float = 5000.0,
        max_reflections: int = 5
    ) -> SoundRay:
        dir_mag = math.sqrt(sum(d ** 2 for d in direction))
        if dir_mag > 0:
            direction = tuple(d / dir_mag for d in direction)
        
        ray = SoundRay(
            ray_id=ray_id,
            start_pos=start_pos,
            initial_direction=direction
        )
        
        ray.points.append(start_pos)
        ray.sound_speeds.append(speed_profile.base_speed)
        
        current_pos = list(start_pos)
        current_dir = list(direction)
        
        step_size = 1.0
        distance_traveled = 0.0
        time_traveled = 0.0
        
        profile_dict = {}
        for h, c in speed_profile.profile:
            profile_dict[h] = c
        
        while distance_traveled < max_distance:
            height = current_pos[2] if current_pos[2] > 0 else 0.0
            
            speeds_nearby = []
            for h_key in sorted(profile_dict.keys()):
                if h_key <= height + 10.0:
                    speeds_nearby = [(h_key, profile_dict[h_key])]
                else:
                    break
            
            if speeds_nearby:
                c_current = speeds_nearby[-1][1]
            else:
                c_current = self.calculate_sound_speed(
                    weather_data.temperature,
                    weather_data.humidity,
                    weather_data.pressure * 100.0
                )
            
            temp_gradient = weather_data.temperature_gradient
            
            dc_dz = 0.606 * temp_gradient
            
            if dc_dz != 0:
                kappa = dc_dz / c_current
                
                R_curve = 1.0 / abs(kappa) if abs(kappa) > 1e-10 else float('inf')
                
                if kappa > 0:
                    curve_dir = 1.0
                else:
                    curve_dir = -1.0
            else:
                R_curve = float('inf')
                curve_dir = 0.0
            
            if R_curve < float('inf'):
                theta = step_size / R_curve
                
                cos_theta = math.cos(theta)
                sin_theta = math.sin(theta)
                
                new_dir_x = current_dir[0] * cos_theta
                new_dir_y = current_dir[1] * cos_theta
                new_dir_z = current_dir[2] * cos_theta + curve_dir * sin_theta
                
                dir_mag = math.sqrt(new_dir_x**2 + new_dir_y**2 + new_dir_z**2)
                if dir_mag > 0:
                    new_dir_x /= dir_mag
                    new_dir_y /= dir_mag
                    new_dir_z /= dir_mag
                
                current_dir = [new_dir_x, new_dir_y, new_dir_z]
            
            wind_direction_rad = math.radians(weather_data.wind_direction)
            wind_component = (
                weather_data.wind_speed * (
                    math.cos(wind_direction_rad) * current_dir[0] +
                    math.sin(wind_direction_rad) * current_dir[1]
                )
            )
            
            effective_speed = c_current + wind_component * 0.5
            
            step_time = step_size / effective_speed
            
            new_pos = (
                current_pos[0] + current_dir[0] * step_size,
                current_pos[1] + current_dir[1] * step_size,
                current_pos[2] + current_dir[2] * step_size
            )
            
            if new_pos[2] <= 0.0:
                new_pos = (new_pos[0], new_pos[1], 0.0)
                current_dir = (current_dir[0], current_dir[1], -current_dir[2])
                ray.hit_ground = True
            
            ray.points.append(new_pos)
            ray.sound_speeds.append(c_current)
            
            distance_traveled += step_size
            time_traveled += step_time
            
            current_pos = list(new_pos)
        
        ray.total_distance = distance_traveled
        ray.travel_time = time_traveled
        ray.final_pos = ray.points[-1] if ray.points else None
        
        return ray
    
    def calculate_wavefront(
        self,
        source_pos: Tuple[float, float, float],
        frequency: float,
        weather_data: RealTimeWeatherData,
        speed_profile: SoundSpeedProfile,
        num_rays: int = 36,
        max_distance: float = 5000.0
    ) -> SoundWavefront:
        trace_key = performance_logger.start("calculate_wavefront")
        
        try:
            wavefront = SoundWavefront(
                wavefront_id=f"wf_{datetime.now().timestamp()}",
                source_pos=source_pos,
                frequency=frequency
            )
            
            rays: List[SoundRay] = []
            
            for i in range(num_rays):
                azimuth = 2 * math.pi * i / num_rays
                elevation = 0.0
                
                direction = (
                    math.cos(azimuth) * math.cos(elevation),
                    math.sin(azimuth) * math.cos(elevation),
                    math.sin(elevation)
                )
                
                ray = self.trace_ray(
                    ray_id=f"ray_{i}",
                    start_pos=source_pos,
                    direction=direction,
                    speed_profile=speed_profile,
                    weather_data=weather_data,
                    max_distance=max_distance
                )
                
                rays.append(ray)
            
            wavefront.rays = rays
            
            distances = [ray.total_distance for ray in rays]
            wavefront.max_distance = max(distances) if distances else 0.0
            wavefront.min_distance = min(distances) if distances else 0.0
            
            if wavefront.max_distance > 0:
                distortion = (wavefront.max_distance - wavefront.min_distance) / wavefront.max_distance
                wavefront.isotropic_distortion = distortion
            
            wavefront.ducting_effect = speed_profile.is_duct
            
            performance_logger.end(trace_key, success=True)
            
            self.logger.debug(
                f"Generated wavefront with {num_rays} rays: "
                f"distortion={wavefront.isotropic_distortion:.3f}, "
                f"ducting={wavefront.ducting_effect}"
            )
            
            return wavefront
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to calculate wavefront: {str(e)}")
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"Failed to calculate wavefront: {str(e)}",
                cause=e
            )
    
    def calculate_transmission_loss(
        self,
        distance: float,
        source_height: float,
        receiver_height: float,
        weather_data: RealTimeWeatherData,
        frequency: float = 1000.0,
        terrain_type: str = "urban"
    ) -> float:
        c0 = self.calculate_sound_speed(
            weather_data.temperature,
            weather_data.humidity,
            weather_data.pressure * 100.0
        )
        
        alpha = self.calculate_air_absorption(
            frequency,
            weather_data.temperature,
            weather_data.humidity,
            weather_data.pressure * 100.0
        )
        
        geometric_spreading = 20 * math.log10(distance / 1.0)
        
        absorption_loss = self.calculate_absorption_loss(distance, frequency, alpha)
        
        temp_gradient = weather_data.temperature_gradient
        
        if temp_gradient > 0.002:
            ground_effect = 1.5 * distance / 1000.0
        elif temp_gradient < -0.002:
            ground_effect = -2.0 * distance / 1000.0
        else:
            ground_effect = 0.0
        
        wind_component = weather_data.wind_speed * 0.3
        
        if terrain_type == "urban":
            terrain_factor = 3.0
        elif terrain_type == "grass":
            terrain_factor = 1.0
        elif terrain_type == "water":
            terrain_factor = -1.0
        else:
            terrain_factor = 1.5
        
        total_loss = (
            geometric_spreading +
            absorption_loss +
            ground_effect +
            terrain_factor +
            wind_component
        )
        
        return max(0.0, total_loss)
    
    def get_changchun_weather_adjustment(
        self,
        season: Optional[str] = None
    ) -> Dict[str, Any]:
        weather_api = self._get_weather_api()
        season_info = weather_api.get_changchun_season_info(season)
        
        conditions = season_info.get("conditions", {})
        
        temp_range = conditions.get("temp_range", (20.0, 25.0))
        avg_temp = (temp_range[0] + temp_range[1]) / 2
        
        humidity_range = conditions.get("humidity_range", (50.0, 60.0))
        avg_humidity = (humidity_range[0] + humidity_range[1]) / 2
        
        wind_range = conditions.get("wind_range", (2.0, 5.0))
        avg_wind = (wind_range[0] + wind_range[1]) / 2
        
        temp_gradient = conditions.get("temp_gradient", 0.0)
        
        sound_speed = self.calculate_sound_speed(avg_temp, avg_humidity)
        
        alpha_1k = self.calculate_air_absorption(1000.0, avg_temp, avg_humidity)
        alpha_4k = self.calculate_air_absorption(4000.0, avg_temp, avg_humidity)
        
        dc_dz = self.calculate_sound_speed_gradient(
            temp_gradient,
            0.0,
            avg_temp
        )
        
        if temp_gradient > 0.005:
            refraction_type = "downward"
            refraction_desc = "声波向下弯曲，近地面传播增强"
        elif temp_gradient < -0.005:
            refraction_type = "upward"
            refraction_desc = "声波向上弯曲，产生声学阴影区"
        else:
            refraction_type = "neutral"
            refraction_desc = "折射效应不明显，近似直线传播"
        
        high_freq_attenuation = (alpha_4k - alpha_1k) / alpha_1k if alpha_1k > 0 else 0.0
        
        return {
            "season": season_info["season"],
            "description": conditions.get("description", "未知"),
            "average_temperature": avg_temp,
            "average_humidity": avg_humidity,
            "average_wind_speed": avg_wind,
            "temperature_gradient": temp_gradient,
            
            "sound_speed": sound_speed,
            "sound_speed_gradient": dc_dz,
            
            "absorption_1khz": alpha_1k,
            "absorption_4khz": alpha_4k,
            "high_freq_attenuation_ratio": high_freq_attenuation,
            
            "refraction_type": refraction_type,
            "refraction_description": refraction_desc,
            
            "acoustic_implications": {
                "wind_effect": f"平均风速 {avg_wind:.1f} m/s，顺风方向传播增强",
                "humidity_effect": f"高频衰减相对变化: {high_freq_attenuation*100:.1f}%",
                "refraction_effect": refraction_desc
            }
        }


def get_meteorological_coupling_model() -> MeteorologicalCouplingModel:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(MeteorologicalCouplingModel)
