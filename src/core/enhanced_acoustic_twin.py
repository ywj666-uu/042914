"""
长春市特化声学数字孪生系统 - 增强版
整合气象耦合物理模型、CIM城市信息模型、地面效应修正算法
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import math
import json

from src.core.settings import get_settings
from src.core.errors import ModelException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle

from src.core.changchun_weather_api import (
    ChangchunWeatherAPI,
    RealTimeWeatherData,
    SoundSpeedProfile,
    AirAbsorptionCoefficients,
    get_changchun_weather_api
)

from src.core.meteorological_coupling import (
    MeteorologicalCouplingModel,
    SoundRay,
    SoundWavefront,
    get_meteorological_coupling_model
)

from src.core.changchun_cim_model import (
    ChangchunCIMModel,
    CIMBuilding,
    BuildingSurface,
    SurfaceGridCell,
    SurfaceMaterial,
    AcousticInteractionResult,
    get_changchun_cim_model
)

from src.core.ground_effect_model import (
    GroundEffectModel,
    GroundType,
    GroundCondition,
    GroundAcousticProperties,
    GroundEffectResult,
    get_ground_effect_model
)


class AcousticDuctingType(Enum):
    NONE = "none"
    DOWNWARD_TRAPPING = "downward_trapping"
    UPWARD_REFRACTION = "upward_refraction"
    WIND_INDUCED = "wind_induced"


@dataclass
class EnhancedSoundLevelPoint:
    point_id: str
    
    position: Tuple[float, float, float]
    
    total_sound_level: float = 0.0
    
    direct_component: float = 0.0
    reflected_component: float = 0.0
    ground_reflected_component: float = 0.0
    diffracted_component: float = 0.0
    
    meteorological_attenuation: float = 0.0
    air_absorption_loss: float = 0.0
    barrier_attenuation: float = 0.0
    ground_effect_loss: float = 0.0
    
    frequency_spectrum: Dict[float, float] = field(default_factory=dict)
    
    is_in_acoustic_shadow: bool = False
    is_duct_enhanced: bool = False
    
    ducting_type: AcousticDuctingType = AcousticDuctingType.NONE
    
    source_contributions: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "point_id": self.point_id,
            "position": list(self.position),
            "total_sound_level": self.total_sound_level,
            "direct_component": self.direct_component,
            "reflected_component": self.reflected_component,
            "ground_reflected_component": self.ground_reflected_component,
            "diffracted_component": self.diffracted_component,
            "meteorological_attenuation": self.meteorological_attenuation,
            "air_absorption_loss": self.air_absorption_loss,
            "barrier_attenuation": self.barrier_attenuation,
            "ground_effect_loss": self.ground_effect_loss,
            "is_in_acoustic_shadow": self.is_in_acoustic_shadow,
            "is_duct_enhanced": self.is_duct_enhanced,
            "ducting_type": self.ducting_type.value
        }


@dataclass
class EnhancedSoundLevelGrid:
    grid_id: str
    name: str = ""
    
    min_point: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_point: Tuple[float, float, float] = (100.0, 100.0, 100.0)
    
    resolution: float = 10.0
    z_height: float = 1.5
    
    data_2d: np.ndarray = field(default_factory=lambda: np.zeros((10, 10)))
    
    points: List[EnhancedSoundLevelPoint] = field(default_factory=list)
    
    min_level: float = 0.0
    max_level: float = 0.0
    avg_level: float = 0.0
    
    hotspots: List[Tuple[float, float, float]] = field(default_factory=list)
    acoustic_shadows: List[Tuple[float, float, float]] = field(default_factory=list)
    duct_enhanced_areas: List[Tuple[float, float, float]] = field(default_factory=list)
    
    generation_time: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "grid_id": self.grid_id,
            "name": self.name,
            "min_point": list(self.min_point),
            "max_point": list(self.max_point),
            "resolution": self.resolution,
            "z_height": self.z_height,
            "grid_shape": list(self.data_2d.shape),
            "min_level": self.min_level,
            "max_level": self.max_level,
            "avg_level": self.avg_level,
            "hotspots_count": len(self.hotspots),
            "acoustic_shadows_count": len(self.acoustic_shadows),
            "duct_enhanced_count": len(self.duct_enhanced_areas),
            "generation_time": self.generation_time.isoformat() if self.generation_time else None
        }


@dataclass
class EnhancedInterventionSimulation:
    simulation_id: str
    name: str
    description: str
    
    intervention_type: str
    
    parameters: Dict[str, Any] = field(default_factory=dict)
    
    baseline_noise: float = 0.0
    predicted_noise: float = 0.0
    estimated_db_reduction: float = 0.0
    
    affected_area_percent: float = 0.0
    
    frequency_impact: Dict[float, float] = field(default_factory=dict)
    
    meteorological_adjustment: float = 0.0
    ground_adjustment: float = 0.0
    
    confidence: float = 0.7
    
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "simulation_id": self.simulation_id,
            "name": self.name,
            "description": self.description,
            "intervention_type": self.intervention_type,
            "parameters": self.parameters,
            "baseline_noise": self.baseline_noise,
            "predicted_noise": self.predicted_noise,
            "estimated_db_reduction": self.estimated_db_reduction,
            "affected_area_percent": self.affected_area_percent,
            "meteorological_adjustment": self.meteorological_adjustment,
            "ground_adjustment": self.ground_adjustment,
            "confidence": self.confidence,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None
        }


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class EnhancedChangchunAcousticTwin:
    def __init__(self):
        self.logger = get_logger("enhanced_changchun_acoustic_twin")
        
        self.settings = get_settings()
        
        self._weather_api: Optional[ChangchunWeatherAPI] = None
        self._meteorological_model: Optional[MeteorologicalCouplingModel] = None
        self._cim_model: Optional[ChangchunCIMModel] = None
        self._ground_model: Optional[GroundEffectModel] = None
        
        self._current_weather: Optional[RealTimeWeatherData] = None
        self._speed_profile: Optional[SoundSpeedProfile] = None
        self._absorption_coeffs: Optional[AirAbsorptionCoefficients] = None
        
        self._ground_type: GroundType = GroundType.ASPHALT
        self._ground_condition: GroundCondition = GroundCondition.DRY
        
        self._sound_sources: Dict[str, Dict[str, Any]] = {}
        self._grids: Dict[str, EnhancedSoundLevelGrid] = {}
        
        self._ducking_status: AcousticDuctingType = AcousticDuctingType.NONE
        
        self.logger.info("EnhancedChangchunAcousticTwin initialized")
    
    def _get_weather_api(self) -> ChangchunWeatherAPI:
        if self._weather_api is None:
            self._weather_api = get_changchun_weather_api()
        return self._weather_api
    
    def _get_meteorological_model(self) -> MeteorologicalCouplingModel:
        if self._meteorological_model is None:
            self._meteorological_model = get_meteorological_coupling_model()
        return self._meteorological_model
    
    def _get_cim_model(self) -> ChangchunCIMModel:
        if self._cim_model is None:
            self._cim_model = get_changchun_cim_model()
        return self._cim_model
    
    def _get_ground_model(self) -> GroundEffectModel:
        if self._ground_model is None:
            self._ground_model = get_ground_effect_model()
        return self._ground_model
    
    def update_weather_data(self) -> RealTimeWeatherData:
        trace_key = performance_logger.start("update_weather")
        
        try:
            weather_api = self._get_weather_api()
            self._current_weather = weather_api.get_current_weather()
            
            meteo_model = self._get_meteorological_model()
            
            self._speed_profile = meteo_model.calculate_sound_speed_profile(
                self._current_weather
            )
            
            self._absorption_coeffs = meteo_model.calculate_air_absorption_coefficients(
                self._current_weather
            )
            
            if self._speed_profile.is_duct:
                self._ducking_status = AcousticDuctingType.DOWNWARD_TRAPPING
            elif self._speed_profile.speed_gradient > 0.02:
                self._ducking_status = AcousticDuctingType.WIND_INDUCED
            elif self._speed_profile.speed_gradient < -0.02:
                self._ducking_status = AcousticDuctingType.UPWARD_REFRACTION
            else:
                self._ducking_status = AcousticDuctingType.NONE
            
            now = datetime.now()
            hour = now.hour
            season = self._get_season(now)
            
            ground_model = self._get_ground_model()
            
            if season == "spring" and self._current_weather.temperature > -5:
                condition, melting_rate, moisture = ground_model.get_changchun_spring_melting_condition(
                    hour, self._current_weather.temperature
                )
                self._ground_condition = condition
                
                if melting_rate > 0:
                    self.logger.info(
                        f"Spring melting conditions detected: "
                        f"condition={condition.value}, "
                        f"melting_rate={melting_rate:.2f}, "
                        f"moisture={moisture:.2f}"
                    )
            else:
                if self._current_weather.precipitation > 5.0:
                    self._ground_condition = GroundCondition.WET
                elif self._current_weather.humidity > 80:
                    self._ground_condition = GroundCondition.DAMP
                else:
                    self._ground_condition = GroundCondition.DRY
            
            performance_logger.end(trace_key, success=True)
            
            self.logger.info(
                f"Weather data updated: "
                f"T={self._current_weather.temperature:.1f}°C, "
                f"H={self._current_weather.humidity:.1f}%, "
                f"W={self._current_weather.wind_speed:.1f}m/s, "
                f"ducting={self._ducking_status.value}, "
                f"ground={self._ground_condition.value}"
            )
            
            return self._current_weather
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to update weather data: {str(e)}")
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"Failed to update weather data: {str(e)}",
                cause=e
            )
    
    def _get_season(self, dt: datetime) -> str:
        month = dt.month
        if month in [3, 4, 5]:
            return "spring"
        elif month in [6, 7, 8]:
            return "summer"
        elif month in [9, 10, 11]:
            return "autumn"
        else:
            return "winter"
    
    def add_sound_source(
        self,
        source_id: str,
        position: Tuple[float, float, float],
        sound_power: float,
        source_type: str = "traffic",
        frequency_spectrum: Optional[Dict[float, float]] = None
    ):
        if frequency_spectrum is None:
            if source_type == "traffic":
                frequency_spectrum = {
                    63: 85.0,
                    125: 87.0,
                    250: 88.0,
                    500: 86.0,
                    1000: 84.0,
                    2000: 80.0,
                    4000: 75.0,
                    8000: 70.0
                }
            elif source_type == "industrial":
                frequency_spectrum = {
                    63: 90.0,
                    125: 88.0,
                    250: 86.0,
                    500: 84.0,
                    1000: 82.0,
                    2000: 78.0,
                    4000: 74.0,
                    8000: 70.0
                }
            else:
                frequency_spectrum = {
                    63: 80.0,
                    125: 82.0,
                    250: 84.0,
                    500: 85.0,
                    1000: 83.0,
                    2000: 80.0,
                    4000: 76.0,
                    8000: 72.0
                }
        
        self._sound_sources[source_id] = {
            "position": position,
            "sound_power": sound_power,
            "source_type": source_type,
            "frequency_spectrum": frequency_spectrum
        }
        
        self.logger.debug(f"Added sound source {source_id}: type={source_type}, power={sound_power} dB")
    
    def calculate_sound_level_at_point(
        self,
        receiver_position: Tuple[float, float, float],
        source_id: Optional[str] = None,
        ground_type: Optional[GroundType] = None,
        frequency: float = 1000.0
    ) -> EnhancedSoundLevelPoint:
        trace_key = performance_logger.start("calculate_sound_level")
        
        try:
            if self._current_weather is None:
                self.update_weather_data()
            
            if ground_type is None:
                ground_type = self._ground_type
            
            effective_ground_type = ground_type
            effective_condition = self._ground_condition
            
            if self._ground_condition in [GroundCondition.SNOW_COVERED, GroundCondition.SNOW_MELTING]:
                if source_id:
                    source_info = self._sound_sources.get(source_id, {})
                    if source_info.get("source_type") == "traffic":
                        pass
                    else:
                        effective_ground_type = GroundType.SNOW
            
            ground_model = self._get_ground_model()
            meteo_model = self._get_meteorological_model()
            
            if source_id is None:
                total_level = 0.0
                all_contributions = {}
                
                for sid, source in self._sound_sources.items():
                    point = self._calculate_single_source(
                        sid,
                        source,
                        receiver_position,
                        effective_ground_type,
                        effective_condition,
                        frequency,
                        ground_model,
                        meteo_model
                    )
                    all_contributions[sid] = point.total_sound_level
                    
                    if total_level == 0:
                        total_level = point.total_sound_level
                    else:
                        total_level = 10 * math.log10(
                            10 ** (total_level / 10) +
                            10 ** (point.total_sound_level / 10)
                        )
                
                result_point = EnhancedSoundLevelPoint(
                    point_id=f"point_{receiver_position[0]:.2f}_{receiver_position[1]:.2f}",
                    position=receiver_position,
                    total_sound_level=total_level,
                    source_contributions=all_contributions
                )
            else:
                source = self._sound_sources.get(source_id)
                if source is None:
                    raise ValueError(f"Sound source {source_id} not found")
                
                result_point = self._calculate_single_source(
                    source_id,
                    source,
                    receiver_position,
                    effective_ground_type,
                    effective_condition,
                    frequency,
                    ground_model,
                    meteo_model
                )
            
            performance_logger.end(trace_key, success=True)
            
            return result_point
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to calculate sound level: {str(e)}")
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"Failed to calculate sound level: {str(e)}",
                cause=e
            )
    
    def _calculate_single_source(
        self,
        source_id: str,
        source: Dict[str, Any],
        receiver_position: Tuple[float, float, float],
        ground_type: GroundType,
        ground_condition: GroundCondition,
        frequency: float,
        ground_model: GroundEffectModel,
        meteo_model: MeteorologicalCouplingModel
    ) -> EnhancedSoundLevelPoint:
        source_pos = source["position"]
        sound_power = source["sound_power"]
        spectrum = source.get("frequency_spectrum", {})
        
        dx = receiver_position[0] - source_pos[0]
        dy = receiver_position[1] - source_pos[1]
        dz = receiver_position[2] - source_pos[2]
        
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        
        if distance < 0.1:
            distance = 0.1
        
        geometric_spreading = 20 * math.log10(distance / 1.0)
        
        alpha = meteo_model.calculate_air_absorption(
            frequency,
            self._current_weather.temperature,
            self._current_weather.humidity,
            self._current_weather.pressure * 100.0
        )
        
        air_absorption = ground_model.calculate_absorption_loss(distance, frequency, alpha)
        
        source_height = source_pos[2] if len(source_pos) > 2 else 1.5
        receiver_height = receiver_position[2] if len(receiver_position) > 2 else 1.5
        
        ground_effect = ground_model.calculate_ground_effect(
            source_height=source_height,
            receiver_height=receiver_height,
            distance=distance,
            ground_type=ground_type,
            ground_condition=ground_condition,
            frequency=frequency,
            sound_speed=self._speed_profile.base_speed if self._speed_profile else 343.0
        )
        
        if self._ducking_status == AcousticDuctingType.DOWNWARD_TRAPPING:
            ducting_adjustment = -2.0 * distance / 1000.0
        elif self._ducking_status == AcousticDuctingType.UPWARD_REFRACTION:
            ducting_adjustment = 3.0 * distance / 1000.0
        elif self._ducking_status == AcousticDuctingType.WIND_INDUCED:
            wind_direction = math.radians(self._current_weather.wind_direction)
            sound_direction = math.atan2(dy, dx)
            
            direction_diff = abs(sound_direction - wind_direction)
            if direction_diff > math.pi:
                direction_diff = 2 * math.pi - direction_diff
            
            if direction_diff < math.pi / 4:
                ducting_adjustment = -1.0 * distance / 1000.0
            elif direction_diff > 3 * math.pi / 4:
                ducting_adjustment = 1.5 * distance / 1000.0
            else:
                ducting_adjustment = 0.0
        else:
            ducting_adjustment = 0.0
        
        cim_model = self._get_cim_model()
        
        barrier_attenuation = 0.0
        reflected_component = 0.0
        
        center_lat = (source_pos[0] + receiver_position[0]) / 2
        center_lon = (source_pos[1] + receiver_position[1]) / 2
        
        buildings = cim_model.get_buildings_in_area(
            (center_lat, center_lon, 0.0),
            distance / 2
        )
        
        for building in buildings:
            bx, by, bz = building.base_point
            bw = building.width
            bd = building.depth
            bh = building.height
            
            if (min(source_pos[0], receiver_position[0]) < bx + bw and
                max(source_pos[0], receiver_position[0]) > bx and
                min(source_pos[1], receiver_position[1]) < by + bd and
                max(source_pos[1], receiver_position[1]) > by):
                
                obstacle_height = bh
                edge_position = (bx + bw / 2, by + bd / 2, bh)
                
                barrier_attenuation = cim_model.calculate_diffraction_loss(
                    source_pos,
                    receiver_position,
                    obstacle_height,
                    edge_position
                )
                
                break
        
        direct_level = sound_power - geometric_spreading - air_absorption - ducting_adjustment
        
        reflection_coeff = 1.0 - ground_effect.moisture_factor * 0.1
        ground_reflected = direct_level - ground_effect.ground_reflection_loss
        
        if spectrum:
            freq_power = spectrum.get(frequency, sound_power)
            if freq_power != sound_power:
                freq_ratio = 10 ** ((freq_power - sound_power) / 10)
                direct_level = sound_power + 10 * math.log10(freq_ratio) - geometric_spreading - air_absorption
        
        total_level = direct_level - barrier_attenuation
        
        if ground_effect.interference_pattern == "constructive":
            interference_adjustment = min(3.0, ground_effect.interference_gain_db)
        else:
            interference_adjustment = max(-6.0, ground_effect.interference_gain_db)
        
        total_level += interference_adjustment
        
        is_in_shadow = (
            barrier_attenuation > 10.0 or
            self._ducking_status == AcousticDuctingType.UPWARD_REFRACTION
        )
        
        is_duct_enhanced = (
            self._ducking_status == AcousticDuctingType.DOWNWARD_TRAPPING or
            (self._ducking_status == AcousticDuctingType.WIND_INDUCED and ducting_adjustment < 0)
        )
        
        result = EnhancedSoundLevelPoint(
            point_id=f"{source_id}_{receiver_position[0]:.2f}_{receiver_position[1]:.2f}",
            position=receiver_position,
            total_sound_level=max(0.0, total_level),
            direct_component=direct_level,
            reflected_component=reflected_component if reflection_coeff > 0.5 else 0.0,
            ground_reflected_component=ground_reflected,
            meteorological_attenuation=abs(ducting_adjustment),
            air_absorption_loss=air_absorption,
            barrier_attenuation=barrier_attenuation,
            ground_effect_loss=ground_effect.total_ground_effect_loss,
            is_in_acoustic_shadow=is_in_shadow,
            is_duct_enhanced=is_duct_enhanced,
            ducting_type=self._ducking_status,
            source_contributions={source_id: total_level}
        )
        
        return result
    
    def generate_sound_level_grid(
        self,
        grid_id: str,
        min_point: Tuple[float, float, float],
        max_point: Tuple[float, float, float],
        resolution: float = 10.0,
        z_height: float = 1.5,
        name: str = "",
        ground_type: Optional[GroundType] = None,
        frequency: float = 1000.0
    ) -> EnhancedSoundLevelGrid:
        trace_key = performance_logger.start("generate_sound_grid")
        
        try:
            if self._current_weather is None:
                self.update_weather_data()
            
            x_steps = int(max(1, (max_point[0] - min_point[0]) / resolution)) + 1
            y_steps = int(max(1, (max_point[1] - min_point[1]) / resolution)) + 1
            
            grid_data = np.zeros((x_steps, y_steps))
            points = []
            
            hotspots = []
            acoustic_shadows = []
            duct_enhanced = []
            
            for i in range(x_steps):
                for j in range(y_steps):
                    x = min_point[0] + i * resolution
                    y = min_point[1] + j * resolution
                    
                    point = self.calculate_sound_level_at_point(
                        (x, y, z_height),
                        ground_type=ground_type,
                        frequency=frequency
                    )
                    
                    grid_data[i, j] = point.total_sound_level
                    points.append(point)
                    
                    if point.total_sound_level > 75.0:
                        hotspots.append((x, y, point.total_sound_level))
                    
                    if point.is_in_acoustic_shadow:
                        acoustic_shadows.append((x, y, point.total_sound_level))
                    
                    if point.is_duct_enhanced:
                        duct_enhanced.append((x, y, point.total_sound_level))
            
            min_level = float(np.min(grid_data))
            max_level = float(np.max(grid_data))
            avg_level = float(np.mean(grid_data))
            
            grid = EnhancedSoundLevelGrid(
                grid_id=grid_id,
                name=name,
                min_point=min_point,
                max_point=max_point,
                resolution=resolution,
                z_height=z_height,
                data_2d=grid_data,
                points=points,
                min_level=min_level,
                max_level=max_level,
                avg_level=avg_level,
                hotspots=hotspots,
                acoustic_shadows=acoustic_shadows,
                duct_enhanced_areas=duct_enhanced
            )
            
            self._grids[grid_id] = grid
            
            performance_logger.end(trace_key, success=True)
            
            self.logger.info(
                f"Generated sound level grid {grid_id}: "
                f"shape={grid_data.shape}, "
                f"range=[{min_level:.1f}, {max_level:.1f}] dB, "
                f"hotspots={len(hotspots)}, "
                f"shadows={len(acoustic_shadows)}, "
                f"duct_enhanced={len(duct_enhanced)}"
            )
            
            return grid
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to generate sound level grid: {str(e)}")
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"Failed to generate sound level grid: {str(e)}",
                cause=e
            )
    
    def simulate_intervention(
        self,
        simulation: EnhancedInterventionSimulation
    ) -> EnhancedInterventionSimulation:
        trace_key = performance_logger.start("simulate_intervention")
        
        try:
            if self._current_weather is None:
                self.update_weather_data()
            
            intervention_type = simulation.intervention_type
            params = simulation.parameters
            
            baseline = simulation.baseline_noise
            if baseline <= 0:
                baseline = 75.0
            
            reduction = 0.0
            affected_area = 0.0
            meteo_adjustment = 0.0
            ground_adjustment = 0.0
            
            freq_impact = {}
            
            if intervention_type == "green_wave":
                cycle_reduction = params.get("cycle_reduction", 5.0)
                queue_reduction = params.get("queue_reduction", 15.0)
                
                base_reduction = cycle_reduction * 0.3 + queue_reduction * 0.1
                
                if self._ground_condition in [GroundCondition.WET, GroundCondition.SNOW_MELTING]:
                    ground_adjustment = 0.5
                    base_reduction *= 0.9
                
                if self._ducking_status == AcousticDuctingType.DOWNWARD_TRAPPING:
                    meteo_adjustment = -0.5
                    base_reduction *= 1.1
                
                reduction = base_reduction
                affected_area = 60.0
                
                freq_impact = {
                    63: reduction * 0.3,
                    125: reduction * 0.5,
                    250: reduction * 0.7,
                    500: reduction * 0.9,
                    1000: reduction * 1.0,
                    2000: reduction * 1.1,
                    4000: reduction * 0.9,
                    8000: reduction * 0.7
                }
            
            elif intervention_type == "sound_barrier":
                barrier_height = params.get("barrier_height", 3.0)
                barrier_length = params.get("barrier_length", 100.0)
                barrier_material = params.get("barrier_material", "concrete")
                
                base_reduction = barrier_height * 2.0 + min(10.0, barrier_length / 20.0)
                
                if barrier_material == "acoustic":
                    base_reduction *= 1.3
                elif barrier_material == "vegetation":
                    base_reduction *= 0.7
                    if self._ground_condition in [GroundCondition.WET, GroundCondition.SNOW_MELTING]:
                        base_reduction *= 1.2
                
                if self._ducking_status == AcousticDuctingType.UPWARD_REFRACTION:
                    meteo_adjustment = 1.0
                    base_reduction *= 1.2
                
                reduction = min(20.0, base_reduction)
                affected_area = 40.0
                
                freq_impact = {
                    63: reduction * 0.3,
                    125: reduction * 0.5,
                    250: reduction * 0.8,
                    500: reduction * 1.0,
                    1000: reduction * 1.1,
                    2000: reduction * 1.0,
                    4000: reduction * 0.8,
                    8000: reduction * 0.5
                }
            
            elif intervention_type == "traffic_diversion":
                diversion_percent = params.get("diversion_percent", 30.0)
                
                base_reduction = 10 * math.log10(1.0 - diversion_percent / 100.0)
                base_reduction = abs(base_reduction)
                
                if self._ducking_status == AcousticDuctingType.DOWNWARD_TRAPPING:
                    meteo_adjustment = -0.3
                    base_reduction *= 1.2
                
                reduction = base_reduction
                affected_area = 75.0
                
                freq_impact = {
                    63: reduction * 0.8,
                    125: reduction * 0.9,
                    250: reduction * 1.0,
                    500: reduction * 1.0,
                    1000: reduction * 0.9,
                    2000: reduction * 0.8,
                    4000: reduction * 0.6,
                    8000: reduction * 0.4
                }
            
            elif intervention_type == "vegetation":
                vegetation_width = params.get("vegetation_width", 10.0)
                vegetation_density = params.get("vegetation_density", "medium")
                
                density_factor = {"low": 0.5, "medium": 1.0, "high": 1.5}[vegetation_density]
                base_reduction = vegetation_width * 0.3 * density_factor
                
                if self._ground_condition in [GroundCondition.WET, GroundCondition.SNOW_MELTING]:
                    ground_adjustment = 0.5
                    base_reduction *= 1.3
                
                reduction = min(10.0, base_reduction)
                affected_area = 30.0
                
                freq_impact = {
                    63: reduction * 0.2,
                    125: reduction * 0.4,
                    250: reduction * 0.7,
                    500: reduction * 1.0,
                    1000: reduction * 1.1,
                    2000: reduction * 1.0,
                    4000: reduction * 0.9,
                    8000: reduction * 0.7
                }
            
            else:
                reduction = 3.0
                affected_area = 20.0
                freq_impact = {f: reduction * 0.8 for f in [63, 125, 250, 500, 1000, 2000, 4000, 8000]}
            
            predicted = baseline - reduction
            
            confidence = 0.7
            if self._current_weather:
                if self._current_weather.wind_speed > 8.0:
                    confidence *= 0.9
                if abs(self._current_weather.temperature_gradient) > 0.01:
                    confidence *= 0.95
            
            result = EnhancedInterventionSimulation(
                simulation_id=simulation.simulation_id,
                name=simulation.name,
                description=simulation.description,
                intervention_type=simulation.intervention_type,
                parameters=simulation.parameters,
                baseline_noise=baseline,
                predicted_noise=predicted,
                estimated_db_reduction=reduction,
                affected_area_percent=affected_area,
                frequency_impact=freq_impact,
                meteorological_adjustment=meteo_adjustment,
                ground_adjustment=ground_adjustment,
                confidence=min(1.0, confidence)
            )
            
            performance_logger.end(trace_key, success=True)
            
            self.logger.info(
                f"Simulation {simulation.simulation_id}: "
                f"type={intervention_type}, "
                f"baseline={baseline:.1f}dB, "
                f"predicted={predicted:.1f}dB, "
                f"reduction={reduction:.1f}dB, "
                f"meteo_adj={meteo_adjustment:+.1f}dB, "
                f"ground_adj={ground_adjustment:+.1f}dB, "
                f"confidence={confidence:.2f}"
            )
            
            return result
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to simulate intervention: {str(e)}")
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"Failed to simulate intervention: {str(e)}",
                cause=e
            )
    
    def get_current_status(self) -> Dict[str, Any]:
        return {
            "weather_data": self._current_weather.to_dict() if self._current_weather else None,
            "sound_speed_profile": self._speed_profile.to_dict() if self._speed_profile else None,
            "air_absorption_coefficients": self._absorption_coeffs.to_dict() if self._absorption_coeffs else None,
            "acoustic_ducting": {
                "status": self._ducking_status.value,
                "description": self._get_ducting_description()
            },
            "ground_status": {
                "type": self._ground_type.value,
                "condition": self._ground_condition.value
            },
            "sound_sources_count": len(self._sound_sources),
            "grids_count": len(self._grids)
        }
    
    def _get_ducting_description(self) -> str:
        if self._ducking_status == AcousticDuctingType.DOWNWARD_TRAPPING:
            return "声波向下弯曲，传播距离延长，近地面声级增强"
        elif self._ducking_status == AcousticDuctingType.UPWARD_REFRACTION:
            return "声波向上弯曲，产生声学阴影区，声级降低"
        elif self._ducking_status == AcousticDuctingType.WIND_INDUCED:
            return "风引起的折射，顺风方向传播增强，逆风方向衰减"
        else:
            return "无明显声导管效应，近似直线传播"
    
    def get_changchun_specific_report(self) -> Dict[str, Any]:
        if self._current_weather is None:
            self.update_weather_data()
        
        season = self._get_season(datetime.now())
        
        meteo_model = self._get_meteorological_model()
        ground_model = self._get_ground_model()
        cim_model = self._get_cim_model()
        
        meteo_adjustment = meteo_model.get_changchun_weather_adjustment(season)
        ground_profile = ground_model.get_changchun_ground_profile("road", season, datetime.now().hour)
        
        areas = []
        for area_id in ["hongqi_street", "nanhu_park", "renmin_square"]:
            area_info = cim_model.get_area_acoustic_profile(area_id)
            if area_info:
                areas.append({
                    "area_id": area_id,
                    "name": area_info.get("name", ""),
                    "typical_noise_level": area_info.get("typical_noise_level_db"),
                    "description": area_info.get("description", "")
                })
        
        return {
            "report_time": datetime.now().isoformat(),
            "season": season,
            
            "weather_status": {
                "temperature": self._current_weather.temperature,
                "humidity": self._current_weather.humidity,
                "wind_speed": self._current_weather.wind_speed,
                "temperature_gradient": self._current_weather.temperature_gradient
            },
            
            "acoustic_ducting": {
                "status": self._ducking_status.value,
                "description": self._get_ducting_description()
            },
            
            "ground_condition": {
                "type": self._ground_type.value,
                "condition": self._ground_condition.value,
                "melting_conditions": ground_profile
            },
            
            "meteorological_adjustment": meteo_adjustment,
            
            "key_areas": areas,
            
            "recommendations": self._generate_changchun_recommendations()
        }
    
    def _generate_changchun_recommendations(self) -> List[str]:
        recommendations = []
        
        season = self._get_season(datetime.now())
        
        if season == "spring":
            recommendations.append("春季融雪期间：地面湿润，反射增强，需考虑地面反射对声级的影响")
            
            if self._ground_condition in [GroundCondition.SNOW_MELTING, GroundCondition.WET]:
                recommendations.append("融雪高峰期：建议增加监测频率，地面声学参数变化迅速")
        
        if self._ducking_status == AcousticDuctingType.DOWNWARD_TRAPPING:
            recommendations.append("当前存在声导管效应：声波传播距离延长，需扩大降噪干预覆盖范围")
        
        if self._ducking_status == AcousticDuctingType.UPWARD_REFRACTION:
            recommendations.append("当前存在向上折射：声学阴影区扩大，降噪效果可能减弱")
        
        if self._current_weather and self._current_weather.wind_speed > 8.0:
            recommendations.append(f"当前风速 {self._current_weather.wind_speed:.1f} m/s：需考虑风对声传播的显著影响")
        
        if not recommendations:
            recommendations.append("当前声学条件稳定，可按常规方案进行噪音管理")
        
        return recommendations


def get_enhanced_changchun_acoustic_twin() -> EnhancedChangchunAcousticTwin:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(EnhancedChangchunAcousticTwin)
