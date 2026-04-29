"""
地面效应修正算法 - 针对长春春季融雪湿润地面
动态调整草地、沥青与湿润地面的声波反射参数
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

from src.core.changchun_weather_api import RealTimeWeatherData


class GroundType(Enum):
    ASPHALT = "asphalt"
    CONCRETE = "concrete"
    GRASS = "grass"
    DIRT = "dirt"
    GRAVEL = "gravel"
    WATER = "water"
    SNOW = "snow"
    ICE = "ice"
    WOOD = "wood"
    METAL = "metal"
    RUBBER = "rubber"


class GroundCondition(Enum):
    DRY = "dry"
    DAMP = "damp"
    WET = "wet"
    FLOODED = "flooded"
    SNOW_COVERED = "snow_covered"
    SNOW_MELTING = "snow_melting"
    ICE_COVERED = "ice_covered"


@dataclass
class GroundAcousticProperties:
    ground_type: GroundType
    condition: GroundCondition
    
    reflection_coefficient: float = 0.9
    absorption_coefficient: float = 0.1
    
    impedance_real: float = 1.0
    impedance_imag: float = 0.0
    
    porosity: float = 0.0
    flow_resistivity: float = 1.0e6
    
    roughness: float = 0.0
    
    frequency_response: Dict[float, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "ground_type": self.ground_type.value,
            "condition": self.condition.value,
            "reflection_coefficient": self.reflection_coefficient,
            "absorption_coefficient": self.absorption_coefficient,
            "impedance_real": self.impedance_real,
            "impedance_imag": self.impedance_imag,
            "porosity": self.porosity,
            "flow_resistivity": self.flow_resistivity,
            "roughness": self.roughness
        }


@dataclass
class GroundEffectResult:
    result_id: str = ""
    
    source_height: float = 0.0
    receiver_height: float = 0.0
    distance: float = 0.0
    
    ground_type: GroundType = GroundType.ASPHALT
    ground_condition: GroundCondition = GroundCondition.DRY
    
    direct_path_loss: float = 0.0
    ground_reflection_loss: float = 0.0
    
    interference_pattern: str = "constructive"
    interference_gain_db: float = 0.0
    
    total_ground_effect_loss: float = 0.0
    effective_ground_factor: float = 1.0
    
    frequency_dependent_effect: Dict[float, float] = field(default_factory=dict)
    
    is_melting_season: bool = False
    moisture_factor: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "result_id": self.result_id,
            "source_height": self.source_height,
            "receiver_height": self.receiver_height,
            "distance": self.distance,
            "ground_type": self.ground_type.value,
            "ground_condition": self.ground_condition.value,
            "direct_path_loss": self.direct_path_loss,
            "ground_reflection_loss": self.ground_reflection_loss,
            "interference_pattern": self.interference_pattern,
            "interference_gain_db": self.interference_gain_db,
            "total_ground_effect_loss": self.total_ground_effect_loss,
            "effective_ground_factor": self.effective_ground_factor,
            "is_melting_season": self.is_melting_season,
            "moisture_factor": self.moisture_factor
        }


@dataclass
class MeltingSeasonConditions:
    is_melting: bool = False
    
    snow_cover_depth: float = 0.0
    snow_density: float = 0.3
    
    surface_water_depth: float = 0.0
    
    ground_temperature: float = 0.0
    ambient_temperature: float = 0.0
    
    melting_rate: float = 0.0
    
    condition_transition_hour: int = 0
    
    typical_conditions: Dict[int, GroundCondition] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_melting": self.is_melting,
            "snow_cover_depth": self.snow_cover_depth,
            "snow_density": self.snow_density,
            "surface_water_depth": self.surface_water_depth,
            "ground_temperature": self.ground_temperature,
            "ambient_temperature": self.ambient_temperature,
            "melting_rate": self.melting_rate
        }


GROUND_BASE_PROPERTIES: Dict[GroundType, Dict[str, Any]] = {
    GroundType.ASPHALT: {
        "reflection_dry": 0.95,
        "absorption_dry": 0.05,
        "reflection_wet": 0.98,
        "absorption_wet": 0.02,
        "flow_resistivity": 1.0e9,
        "porosity": 0.01,
        "roughness": 0.001,
        "impedance_real": 50.0,
        "impedance_imag": 5.0
    },
    GroundType.CONCRETE: {
        "reflection_dry": 0.92,
        "absorption_dry": 0.08,
        "reflection_wet": 0.96,
        "absorption_wet": 0.04,
        "flow_resistivity": 5.0e8,
        "porosity": 0.05,
        "roughness": 0.002,
        "impedance_real": 40.0,
        "impedance_imag": 8.0
    },
    GroundType.GRASS: {
        "reflection_dry": 0.70,
        "absorption_dry": 0.30,
        "reflection_wet": 0.85,
        "absorption_wet": 0.15,
        "flow_resistivity": 2.0e5,
        "porosity": 0.60,
        "roughness": 0.05,
        "impedance_real": 15.0,
        "impedance_imag": 10.0
    },
    GroundType.DIRT: {
        "reflection_dry": 0.75,
        "absorption_dry": 0.25,
        "reflection_wet": 0.90,
        "absorption_wet": 0.10,
        "flow_resistivity": 1.0e6,
        "porosity": 0.35,
        "roughness": 0.02,
        "impedance_real": 25.0,
        "impedance_imag": 12.0
    },
    GroundType.GRAVEL: {
        "reflection_dry": 0.80,
        "absorption_dry": 0.20,
        "reflection_wet": 0.92,
        "absorption_wet": 0.08,
        "flow_resistivity": 5.0e4,
        "porosity": 0.40,
        "roughness": 0.03,
        "impedance_real": 20.0,
        "impedance_imag": 8.0
    },
    GroundType.WATER: {
        "reflection_dry": 0.99,
        "absorption_dry": 0.01,
        "reflection_wet": 0.99,
        "absorption_wet": 0.01,
        "flow_resistivity": 1.5e6,
        "porosity": 0.0,
        "roughness": 0.0001,
        "impedance_real": 1.5,
        "impedance_imag": 0.0
    },
    GroundType.SNOW: {
        "reflection_dry": 0.75,
        "absorption_dry": 0.25,
        "reflection_wet": 0.80,
        "absorption_wet": 0.20,
        "flow_resistivity": 1.0e4,
        "porosity": 0.75,
        "roughness": 0.02,
        "impedance_real": 5.0,
        "impedance_imag": 15.0
    },
    GroundType.ICE: {
        "reflection_dry": 0.97,
        "absorption_dry": 0.03,
        "reflection_wet": 0.98,
        "absorption_wet": 0.02,
        "flow_resistivity": 1.0e9,
        "porosity": 0.0,
        "roughness": 0.0005,
        "impedance_real": 10.0,
        "impedance_imag": 0.0
    },
    GroundType.WOOD: {
        "reflection_dry": 0.85,
        "absorption_dry": 0.15,
        "reflection_wet": 0.75,
        "absorption_wet": 0.25,
        "flow_resistivity": 1.0e7,
        "porosity": 0.30,
        "roughness": 0.01,
        "impedance_real": 30.0,
        "impedance_imag": 5.0
    },
    GroundType.METAL: {
        "reflection_dry": 0.98,
        "absorption_dry": 0.02,
        "reflection_wet": 0.99,
        "absorption_wet": 0.01,
        "flow_resistivity": 1.0e10,
        "porosity": 0.0,
        "roughness": 0.0001,
        "impedance_real": 80.0,
        "impedance_imag": 10.0
    },
    GroundType.RUBBER: {
        "reflection_dry": 0.90,
        "absorption_dry": 0.10,
        "reflection_wet": 0.88,
        "absorption_wet": 0.12,
        "flow_resistivity": 5.0e8,
        "porosity": 0.01,
        "roughness": 0.005,
        "impedance_real": 35.0,
        "impedance_imag": 20.0
    }
}


CHANGCHUN_SPRING_MELTING_PATTERN: Dict[int, Dict[str, Any]] = {
    0: {"condition": GroundCondition.SNOW_COVERED, "temp_range": (-8, -2), "melting_rate": 0.0, "moisture": 0.0},
    1: {"condition": GroundCondition.SNOW_COVERED, "temp_range": (-9, -3), "melting_rate": 0.0, "moisture": 0.0},
    2: {"condition": GroundCondition.SNOW_COVERED, "temp_range": (-10, -4), "melting_rate": 0.0, "moisture": 0.0},
    3: {"condition": GroundCondition.SNOW_COVERED, "temp_range": (-10, -5), "melting_rate": 0.0, "moisture": 0.0},
    4: {"condition": GroundCondition.SNOW_COVERED, "temp_range": (-10, -5), "melting_rate": 0.0, "moisture": 0.0},
    5: {"condition": GroundCondition.SNOW_MELTING, "temp_range": (-5, 0), "melting_rate": 0.02, "moisture": 0.1},
    6: {"condition": GroundCondition.SNOW_MELTING, "temp_range": (-2, 3), "melting_rate": 0.1, "moisture": 0.25},
    7: {"condition": GroundCondition.SNOW_MELTING, "temp_range": (0, 6), "melting_rate": 0.25, "moisture": 0.4},
    8: {"condition": GroundCondition.SNOW_MELTING, "temp_range": (3, 9), "melting_rate": 0.4, "moisture": 0.55},
    9: {"condition": GroundCondition.WET, "temp_range": (5, 12), "melting_rate": 0.5, "moisture": 0.7},
    10: {"condition": GroundCondition.WET, "temp_range": (7, 14), "melting_rate": 0.45, "moisture": 0.65},
    11: {"condition": GroundCondition.WET, "temp_range": (9, 16), "melting_rate": 0.35, "moisture": 0.6},
    12: {"condition": GroundCondition.DAMP, "temp_range": (10, 17), "melting_rate": 0.2, "moisture": 0.5},
    13: {"condition": GroundCondition.DAMP, "temp_range": (9, 16), "melting_rate": 0.15, "moisture": 0.45},
    14: {"condition": GroundCondition.DAMP, "temp_range": (7, 14), "melting_rate": 0.1, "moisture": 0.4},
    15: {"condition": GroundCondition.DRY, "temp_range": (5, 12), "melting_rate": 0.05, "moisture": 0.3},
    16: {"condition": GroundCondition.DRY, "temp_range": (3, 10), "melting_rate": 0.02, "moisture": 0.25},
    17: {"condition": GroundCondition.SNOW_MELTING, "temp_range": (0, 7), "melting_rate": 0.05, "moisture": 0.35},
    18: {"condition": GroundCondition.SNOW_MELTING, "temp_range": (-3, 4), "melting_rate": 0.02, "moisture": 0.25},
    19: {"condition": GroundCondition.SNOW_COVERED, "temp_range": (-5, 2), "melting_rate": 0.0, "moisture": 0.15},
    20: {"condition": GroundCondition.SNOW_COVERED, "temp_range": (-7, 0), "melting_rate": 0.0, "moisture": 0.1},
    21: {"condition": GroundCondition.SNOW_COVERED, "temp_range": (-8, -1), "melting_rate": 0.0, "moisture": 0.05},
    22: {"condition": GroundCondition.SNOW_COVERED, "temp_range": (-9, -2), "melting_rate": 0.0, "moisture": 0.02},
    23: {"condition": GroundCondition.SNOW_COVERED, "temp_range": (-10, -3), "melting_rate": 0.0, "moisture": 0.0},
}


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class GroundEffectModel:
    def __init__(self):
        self.logger = get_logger("ground_effect_model")
        
        self.settings = get_settings()
        
        self._ground_properties_cache: Dict[Tuple[GroundType, GroundCondition], GroundAcousticProperties] = {}
        
        self._initialize_property_cache()
        
        self.logger.info("GroundEffectModel initialized")
    
    def _initialize_property_cache(self):
        for ground_type in GroundType:
            for condition in [GroundCondition.DRY, GroundCondition.WET]:
                props = self._calculate_ground_properties(ground_type, condition)
                self._ground_properties_cache[(ground_type, condition)] = props
    
    def _calculate_ground_properties(
        self,
        ground_type: GroundType,
        condition: GroundCondition
    ) -> GroundAcousticProperties:
        base = GROUND_BASE_PROPERTIES.get(ground_type, GROUND_BASE_PROPERTIES[GroundType.ASPHALT])
        
        if condition in [GroundCondition.WET, GroundCondition.FLOODED, GroundCondition.SNOW_MELTING]:
            reflection = base["reflection_wet"]
            absorption = base["absorption_wet"]
        else:
            reflection = base["reflection_dry"]
            absorption = base["absorption_dry"]
        
        if condition == GroundCondition.WET:
            reflection = min(1.0, reflection * 1.02)
            absorption = max(0.0, 1.0 - reflection)
        elif condition == GroundCondition.FLOODED:
            reflection = base["reflection_wet"] * 1.05
            absorption = 1.0 - reflection
        elif condition == GroundCondition.SNOW_COVERED:
            snow_base = GROUND_BASE_PROPERTIES[GroundType.SNOW]
            reflection = snow_base["reflection_dry"]
            absorption = snow_base["absorption_dry"]
        elif condition == GroundCondition.SNOW_MELTING:
            reflection = (base["reflection_dry"] + base["reflection_wet"]) / 2.0
            absorption = 1.0 - reflection
        elif condition == GroundCondition.ICE_COVERED:
            ice_base = GROUND_BASE_PROPERTIES[GroundType.ICE]
            reflection = ice_base["reflection_dry"]
            absorption = ice_base["absorption_dry"]
        
        props = GroundAcousticProperties(
            ground_type=ground_type,
            condition=condition,
            reflection_coefficient=reflection,
            absorption_coefficient=absorption,
            impedance_real=base["impedance_real"],
            impedance_imag=base["impedance_imag"],
            porosity=base["porosity"],
            flow_resistivity=base["flow_resistivity"],
            roughness=base["roughness"]
        )
        
        frequencies = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
        for freq in frequencies:
            freq_reflection = self._calculate_frequency_dependent_reflection(
                reflection, ground_type, condition, freq
            )
            props.frequency_response[freq] = freq_reflection
        
        return props
    
    def _calculate_frequency_dependent_reflection(
        self,
        base_reflection: float,
        ground_type: GroundType,
        condition: GroundCondition,
        frequency: float
    ) -> float:
        base = GROUND_BASE_PROPERTIES.get(ground_type, GROUND_BASE_PROPERTIES[GroundType.ASPHALT])
        
        porosity = base["porosity"]
        flow_resistivity = base["flow_resistivity"]
        
        if frequency < 250:
            freq_factor = 0.95
        elif frequency < 1000:
            freq_factor = 1.0
        elif frequency < 4000:
            freq_factor = 0.98
        else:
            freq_factor = 0.92
        
        if porosity > 0.3:
            porosity_factor = 0.9 + 0.1 * (1.0 - porosity)
        else:
            porosity_factor = 1.0
        
        if condition in [GroundCondition.WET, GroundCondition.SNOW_MELTING]:
            if frequency > 2000:
                moisture_factor = 1.05
            else:
                moisture_factor = 1.02
        else:
            moisture_factor = 1.0
        
        effective_reflection = base_reflection * freq_factor * porosity_factor * moisture_factor
        
        return max(0.0, min(1.0, effective_reflection))
    
    def get_ground_properties(
        self,
        ground_type: GroundType,
        condition: GroundCondition = GroundCondition.DRY
    ) -> GroundAcousticProperties:
        cache_key = (ground_type, condition)
        if cache_key in self._ground_properties_cache:
            return self._ground_properties_cache[cache_key]
        
        props = self._calculate_ground_properties(ground_type, condition)
        self._ground_properties_cache[cache_key] = props
        return props
    
    def calculate_ground_effect(
        self,
        source_height: float,
        receiver_height: float,
        distance: float,
        ground_type: GroundType = GroundType.ASPHALT,
        ground_condition: GroundCondition = GroundCondition.DRY,
        frequency: float = 1000.0,
        sound_speed: float = 343.0
    ) -> GroundEffectResult:
        trace_key = performance_logger.start("calculate_ground_effect")
        
        try:
            props = self.get_ground_properties(ground_type, ground_condition)
            
            direct_distance = math.sqrt(
                distance ** 2 +
                (receiver_height - source_height) ** 2
            )
            
            reflected_distance = math.sqrt(
                distance ** 2 +
                (receiver_height + source_height) ** 2
            )
            
            geometric_spreading_direct = 20 * math.log10(direct_distance / 1.0)
            geometric_spreading_reflected = 20 * math.log10(reflected_distance / 1.0)
            
            freq_reflection = self._calculate_frequency_dependent_reflection(
                props.reflection_coefficient,
                ground_type,
                ground_condition,
                frequency
            )
            
            wavelength = sound_speed / frequency
            path_difference = reflected_distance - direct_distance
            
            phase_difference = 2 * math.pi * path_difference / wavelength
            
            grazing_angle = math.atan(
                (source_height + receiver_height) / distance
            )
            
            if grazing_angle < 0.1:
                phase_shift = math.pi
            else:
                phase_shift = 0.0
            
            total_phase = phase_difference + phase_shift
            
            interference_factor = 1 + freq_reflection ** 2 + 2 * freq_reflection * math.cos(total_phase)
            
            if interference_factor > 1:
                pattern = "constructive"
                gain_db = 10 * math.log10(interference_factor)
            else:
                pattern = "destructive"
                gain_db = -10 * math.log10(max(0.01, 1 / interference_factor)) if interference_factor > 0 else -20
            
            reflection_loss = -10 * math.log10(max(0.01, freq_reflection))
            
            if ground_type in [GroundType.GRASS, GroundType.DIRT, GroundType.GRAVEL]:
                if ground_condition in [GroundCondition.WET, GroundCondition.SNOW_MELTING]:
                    excess_attenuation = 0.5 * distance / 100.0
                else:
                    excess_attenuation = 1.0 * distance / 100.0
            elif ground_type in [GroundType.SNOW, GroundType.SNOW_COVERED]:
                excess_attenuation = 2.0 * distance / 100.0
            else:
                excess_attenuation = 0.1 * distance / 100.0
            
            total_ground_loss = reflection_loss + excess_attenuation
            effective_factor = 10 ** (-total_ground_loss / 20.0)
            
            freq_effects = {}
            for freq in [63, 125, 250, 500, 1000, 2000, 4000, 8000]:
                f_r = self._calculate_frequency_dependent_reflection(
                    props.reflection_coefficient,
                    ground_type,
                    ground_condition,
                    freq
                )
                f_loss = -10 * math.log10(max(0.01, f_r))
                freq_effects[freq] = f_loss
            
            is_melting = ground_condition == GroundCondition.SNOW_MELTING
            moisture_factor = 0.0
            
            if is_melting:
                moisture_factor = 0.6
            elif ground_condition == GroundCondition.WET:
                moisture_factor = 0.7
            elif ground_condition == GroundCondition.DAMP:
                moisture_factor = 0.4
            elif ground_condition == GroundCondition.SNOW_COVERED:
                moisture_factor = 0.1
            
            result = GroundEffectResult(
                result_id=f"ground_effect_{datetime.now().timestamp()}",
                source_height=source_height,
                receiver_height=receiver_height,
                distance=distance,
                ground_type=ground_type,
                ground_condition=ground_condition,
                direct_path_loss=geometric_spreading_direct,
                ground_reflection_loss=reflection_loss,
                interference_pattern=pattern,
                interference_gain_db=gain_db,
                total_ground_effect_loss=total_ground_loss,
                effective_ground_factor=effective_factor,
                frequency_dependent_effect=freq_effects,
                is_melting_season=is_melting,
                moisture_factor=moisture_factor
            )
            
            performance_logger.end(trace_key, success=True)
            
            self.logger.debug(
                f"Ground effect calculated: "
                f"type={ground_type.value}, condition={ground_condition.value}, "
                f"distance={distance}m, total_loss={total_ground_loss:.2f}dB, "
                f"interference={pattern} ({gain_db:+.1f}dB)"
            )
            
            return result
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to calculate ground effect: {str(e)}")
            raise ModelException(
                error_code=ErrorCode.MODEL_INFERENCE_ERROR,
                message=f"Failed to calculate ground effect: {str(e)}",
                cause=e
            )
    
    def get_changchun_spring_melting_condition(
        self,
        hour: int,
        ambient_temperature: Optional[float] = None
    ) -> Tuple[GroundCondition, float, float]:
        hour = hour % 24
        
        pattern = CHANGCHUN_SPRING_MELTING_PATTERN.get(hour, {
            "condition": GroundCondition.DRY,
            "melting_rate": 0.0,
            "moisture": 0.0
        })
        
        condition = pattern.get("condition", GroundCondition.DRY)
        melting_rate = pattern.get("melting_rate", 0.0)
        moisture = pattern.get("moisture", 0.0)
        
        if ambient_temperature is not None:
            if ambient_temperature > 5:
                if moisture > 0.3:
                    condition = GroundCondition.WET
                else:
                    condition = GroundCondition.DAMP
                melting_rate = 0.5
                moisture = min(1.0, moisture + 0.2)
            elif ambient_temperature > 0:
                condition = GroundCondition.SNOW_MELTING
                melting_rate = 0.3
                moisture = min(1.0, moisture + 0.1)
            elif ambient_temperature > -5:
                condition = GroundCondition.SNOW_MELTING
                melting_rate = 0.1
                moisture = max(0.0, moisture - 0.1)
            else:
                condition = GroundCondition.SNOW_COVERED
                melting_rate = 0.0
                moisture = max(0.0, moisture - 0.2)
        
        return condition, melting_rate, moisture
    
    def get_changchun_ground_profile(
        self,
        location_type: str = "road",
        season: str = "spring",
        hour: int = 12
    ) -> Dict[str, Any]:
        if location_type == "road":
            ground_type = GroundType.ASPHALT
        elif location_type == "sidewalk":
            ground_type = GroundType.CONCRETE
        elif location_type == "grass":
            ground_type = GroundType.GRASS
        elif location_type == "parking":
            ground_type = GroundType.ASPHALT
        else:
            ground_type = GroundType.CONCRETE
        
        if season == "spring":
            condition, melting_rate, moisture = self.get_changchun_spring_melting_condition(hour)
            is_melting_season = True
        else:
            condition = GroundCondition.DRY
            melting_rate = 0.0
            moisture = 0.0
            is_melting_season = False
        
        props = self.get_ground_properties(ground_type, condition)
        
        sample_effect = self.calculate_ground_effect(
            source_height=1.5,
            receiver_height=1.5,
            distance=100.0,
            ground_type=ground_type,
            ground_condition=condition,
            frequency=1000.0
        )
        
        return {
            "location_type": location_type,
            "season": season,
            "hour": hour,
            
            "ground_type": ground_type.value,
            "ground_condition": condition.value,
            
            "is_melting_season": is_melting_season,
            "melting_rate": melting_rate,
            "moisture_factor": moisture,
            
            "properties": props.to_dict(),
            
            "sample_effect_100m": {
                "total_loss_db": sample_effect.total_ground_effect_loss,
                "interference": sample_effect.interference_pattern,
                "gain_db": sample_effect.interference_gain_db,
                "effective_factor": sample_effect.effective_ground_factor
            },
            
            "acoustic_implications": {
                "spring_melting_effect": self._get_melting_acoustic_effect(condition),
                "reflection_characteristic": self._get_reflection_characteristic(props.reflection_coefficient),
                "interference_risk": self._assess_interference_risk(sample_effect)
            }
        }
    
    def _get_melting_acoustic_effect(self, condition: GroundCondition) -> str:
        if condition == GroundCondition.SNOW_MELTING:
            return "融雪状态：地面湿润，反射系数增加，高频衰减略有增强。需要考虑干湿交替的动态变化。"
        elif condition == GroundCondition.WET:
            return "湿润地面：反射系数高，接近水面。建设性干涉增强，地波传播加强。"
        elif condition == GroundCondition.SNOW_COVERED:
            return "积雪覆盖：多孔介质，吸声系数高，反射系数低。声音传播衰减显著。"
        elif condition == GroundCondition.DAMP:
            return "微湿地面：介于干燥和湿润之间，反射特性逐渐变化。"
        else:
            return "干燥地面：典型的硬质地面反射特性。"
    
    def _get_reflection_characteristic(self, reflection_coeff: float) -> str:
        if reflection_coeff >= 0.95:
            return "近乎镜面反射：声能几乎完全反射，会产生强回声和驻波。"
        elif reflection_coeff >= 0.85:
            return "强反射：反射为主，会产生明显的干涉图案。"
        elif reflection_coeff >= 0.70:
            return "中等反射：反射和吸收平衡，干涉效应中等。"
        elif reflection_coeff >= 0.50:
            return "弱反射：吸收为主，干涉效应较弱。"
        else:
            return "强吸收：声能主要被吸收，几乎无明显反射。"
    
    def _assess_interference_risk(self, effect: GroundEffectResult) -> str:
        if abs(effect.interference_gain_db) > 6:
            return f"高风险：{effect.interference_pattern}干涉增益{effect.interference_gain_db:+.1f}dB，可能导致显著的声级波动。"
        elif abs(effect.interference_gain_db) > 3:
            return f"中等风险：{effect.interference_pattern}干涉增益{effect.interference_gain_db:+.1f}dB，需要在声级计算中考虑。"
        else:
            return f"低风险：{effect.interference_pattern}干涉增益{effect.interference_gain_db:+.1f}dB，对整体声级影响较小。"
    
    def estimate_snow_melting_impact(
        self,
        snow_depth: float,
        ambient_temp: float,
        hour: int = 12
    ) -> Dict[str, Any]:
        if ambient_temp > 0:
            melting_rate = 0.5 * ambient_temp * snow_depth / 10.0
            surface_water = min(0.05, melting_rate * 0.1)
        else:
            melting_rate = 0.0
            surface_water = 0.0
        
        if snow_depth > 0.3:
            effective_ground = GroundType.SNOW
        elif surface_water > 0.01:
            effective_ground = GroundType.WATER
        else:
            effective_ground = GroundType.ASPHALT
        
        if ambient_temp > 5:
            condition = GroundCondition.WET
        elif ambient_temp > 0:
            condition = GroundCondition.SNOW_MELTING
        elif ambient_temp > -5:
            condition = GroundCondition.DAMP
        else:
            condition = GroundCondition.SNOW_COVERED
        
        props = self.get_ground_properties(effective_ground, condition)
        
        return {
            "snow_depth_cm": snow_depth * 100,
            "ambient_temperature": ambient_temp,
            "hour": hour,
            
            "melting_rate_cm_hour": melting_rate * 100,
            "surface_water_depth_mm": surface_water * 1000,
            
            "effective_ground_type": effective_ground.value,
            "effective_condition": condition.value,
            
            "reflection_coefficient": props.reflection_coefficient,
            "absorption_coefficient": props.absorption_coefficient,
            
            "acoustic_impact": {
                "change_from_dry_asphalt": {
                    "reflection_change_pct": (props.reflection_coefficient - 0.95) / 0.95 * 100,
                    "absorption_change_pct": (props.absorption_coefficient - 0.05) / 0.05 * 100,
                },
                "expected_interference": self._get_melting_interference(condition),
                "recommended_adjustments": self._get_melting_adjustments(condition)
            }
        }
    
    def _get_melting_interference(self, condition: GroundCondition) -> str:
        if condition == GroundCondition.WET:
            return "湿润地面会增强反射，可能在声源和接收点高度相近时产生强建设性干涉。"
        elif condition == GroundCondition.SNOW_MELTING:
            return "融雪期间地面特性变化迅速，干涉图案可能在短时间内发生显著变化。"
        elif condition == GroundCondition.SNOW_COVERED:
            return "积雪覆盖时反射弱，干涉效应不明显，以吸声为主。"
        else:
            return "典型的硬质地面干涉模式。"
    
    def _get_melting_adjustments(self, condition: GroundCondition) -> List[str]:
        adjustments = []
        
        if condition == GroundCondition.SNOW_MELTING:
            adjustments.append("需要动态调整地面声学参数，考虑干湿交替的影响")
            adjustments.append("建议在融雪高峰期增加监测频率")
            adjustments.append("高频衰减可能增强，需要调整高频补偿系数")
        elif condition == GroundCondition.WET:
            adjustments.append("反射增强，需要重新计算干涉增益")
            adjustments.append("考虑水面对低频的增强作用")
        elif condition == GroundCondition.SNOW_COVERED:
            adjustments.append("吸声增强，需要降低地波贡献权重")
            adjustments.append("积雪对高频吸声效果显著")
        
        return adjustments


def get_ground_effect_model() -> GroundEffectModel:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(GroundEffectModel)
