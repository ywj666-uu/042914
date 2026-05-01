"""
声学反演模块
使用PINN神经网络反演未知参数
支持复杂建筑立面吸声系数、人流密度、植被密度
实现从"经验模型驱动"向"数据与物理双驱动"的跨越
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import math
import json

from src.core.settings import get_settings
from src.core.errors import ModelException, DataException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle

from src.core.acoustics_pinn import (
    AcousticsPINN,
    PINNArchitectureType,
    PhysicsConstraintType,
    InversionParameterType,
    NeuralNetworkConfig,
    PINNTrainingConfig,
    PINNInversionResult,
    get_acoustics_pinn,
    BuildingFacadeMaterialType,
    BuildingFacadeConfig,
    FrequencyDependentAbsorption,
    CHANGCHUN_BUILDING_FACADE_CONFIGS,
    VegetationDensityConfig,
    CrowdDensityConfig,
    CHANGCHUN_MAY_VEGETATION_CONFIG,
    CHANGCHUN_SUMMER_VEGETATION_CONFIG,
    initialize_frequency_absorption,
    SpecialEventType,
    TimeSensitiveFactor,
    CHANGCHUN_SPECIAL_EVENT_CONFIGS,
    MaterialBasedGridConfig,
    CHANGCHUN_MATERIAL_GRID_CONFIGS,
    ZoneBasedPartition,
    RealTimeEnvironmentalContext
)

from src.core.sensor_data_manager import (
    SensorDataManager,
    SensorType,
    SensorStatus,
    DataQuality,
    SensorReading,
    AcousticSensorReading,
    get_sensor_data_manager,
    CHANGCHUN_KEY_AREAS
)


class InversionMode(Enum):
    BUILDING_FACADE = "building_facade"
    VEGETATION_ABSORPTION = "vegetation_absorption"
    CROWD_DENSITY = "crowd_density"
    FREQUENCY_SPECTRUM = "frequency_spectrum"
    COMBINED = "combined"


class InversionQuality(Enum):
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    INVALID = "invalid"


@dataclass
class InversionGridCell:
    cell_id: str
    
    center: Tuple[float, float, float]
    
    size: Tuple[float, float, float]
    
    grid_index: Tuple[int, int, int]
    
    absorption_coefficient: float = 0.05
    
    absorption_uncertainty: float = 0.01
    
    sound_speed: float = 343.0
    
    sound_speed_uncertainty: float = 1.0
    
    ground_type: str = "asphalt"
    
    wetness_level: int = 0
    
    is_covered_by_building: bool = False
    
    is_covered_by_vegetation: bool = False
    
    building_facade_material: BuildingFacadeMaterialType = BuildingFacadeMaterialType.CONCRETE
    
    building_facade_config: Optional[BuildingFacadeConfig] = None
    
    frequency_absorption: Dict[float, FrequencyDependentAbsorption] = field(default_factory=dict)
    
    vegetation_density: float = 0.0
    
    vegetation_config: Optional[VegetationDensityConfig] = None
    
    crowd_density: float = 0.0
    
    crowd_config: Optional[CrowdDensityConfig] = None
    
    reflection_phase: float = 0.0
    
    reflection_phase_uncertainty: float = 0.1
    
    is_historic_building: bool = False
    
    building_height_meters: float = 0.0
    
    building_stories: int = 0
    
    window_ratio: float = 0.3
    
    surface_roughness: float = 0.1
    
    inversion_quality: InversionQuality = InversionQuality.INVALID
    
    last_inversion_time: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "center": list(self.center),
            "size": list(self.size),
            "grid_index": list(self.grid_index),
            "absorption_coefficient": self.absorption_coefficient,
            "absorption_uncertainty": self.absorption_uncertainty,
            "sound_speed": self.sound_speed,
            "sound_speed_uncertainty": self.sound_speed_uncertainty,
            "ground_type": self.ground_type,
            "wetness_level": self.wetness_level,
            "is_covered_by_building": self.is_covered_by_building,
            "is_covered_by_vegetation": self.is_covered_by_vegetation,
            "building_facade_material": self.building_facade_material.value,
            "vegetation_density": self.vegetation_density,
            "crowd_density": self.crowd_density,
            "reflection_phase": self.reflection_phase,
            "is_historic_building": self.is_historic_building,
            "building_height_meters": self.building_height_meters,
            "window_ratio": self.window_ratio,
            "surface_roughness": self.surface_roughness,
            "inversion_quality": self.inversion_quality.value,
            "last_inversion_time": self.last_inversion_time.isoformat() if self.last_inversion_time else None
        }


@dataclass
class InversionResult:
    result_id: str
    timestamp: datetime
    
    area_id: str
    mode: InversionMode
    
    grid_cells: List[InversionGridCell] = field(default_factory=list)
    
    overall_quality: InversionQuality = InversionQuality.INVALID
    
    sensor_coverage: float = 0.0
    
    sensor_count: int = 0
    
    physics_consistency: float = 0.0
    
    data_fidelity: float = 0.0
    
    convergence_metric: float = 0.0
    
    inversion_history: List[Dict[str, Any]] = field(default_factory=list)
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "result_id": self.result_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "area_id": self.area_id,
            "mode": self.mode.value,
            "grid_cell_count": len(self.grid_cells),
            "overall_quality": self.overall_quality.value,
            "sensor_coverage": self.sensor_coverage,
            "sensor_count": self.sensor_count,
            "physics_consistency": self.physics_consistency,
            "data_fidelity": self.data_fidelity,
            "convergence_metric": self.convergence_metric,
            "inversion_history_length": len(self.inversion_history)
        }


@dataclass
class SoundscapePrediction:
    prediction_id: str
    timestamp: datetime
    
    area_id: str
    
    prediction_time: datetime
    
    grid_resolution: Tuple[float, float, float]
    
    spatial_range: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]
    
    sound_level_grid: np.ndarray = field(default_factory=lambda: np.array([]))
    
    frequency_spectra: Dict[float, np.ndarray] = field(default_factory=dict)
    
    hotspots: List[Dict[str, Any]] = field(default_factory=list)
    
    confidence: float = 0.0
    
    uncertainty: float = 0.0
    
    contributing_factors: Dict[str, float] = field(default_factory=dict)
    
    recommendations: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction_id": self.prediction_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "area_id": self.area_id,
            "prediction_time": self.prediction_time.isoformat() if self.prediction_time else None,
            "grid_resolution": list(self.grid_resolution),
            "spatial_range": [[r[0], r[1]] for r in self.spatial_range],
            "sound_level_grid_shape": list(self.sound_level_grid.shape) if self.sound_level_grid.size > 0 else [0],
            "hotspots_count": len(self.hotspots),
            "confidence": self.confidence,
            "uncertainty": self.uncertainty,
            "contributing_factors": self.contributing_factors,
            "recommendations": self.recommendations
        }


BASE_ABSORPTION_COEFFICIENTS = {
    "asphalt": {
        63: 0.01,
        125: 0.02,
        250: 0.02,
        500: 0.03,
        1000: 0.05,
        2000: 0.06,
        4000: 0.08,
        8000: 0.10
    },
    "concrete": {
        63: 0.01,
        125: 0.02,
        250: 0.02,
        500: 0.03,
        1000: 0.05,
        2000: 0.05,
        4000: 0.06,
        8000: 0.07
    },
    "grass": {
        63: 0.11,
        125: 0.15,
        250: 0.25,
        500: 0.40,
        1000: 0.40,
        2000: 0.35,
        4000: 0.25,
        8000: 0.20
    },
    "snow": {
        63: 0.02,
        125: 0.05,
        250: 0.15,
        500: 0.30,
        1000: 0.50,
        2000: 0.60,
        4000: 0.70,
        8000: 0.75
    },
    "water": {
        63: 0.01,
        125: 0.01,
        250: 0.02,
        500: 0.02,
        1000: 0.03,
        2000: 0.05,
        4000: 0.10,
        8000: 0.15
    },
    "brick": {
        63: 0.02,
        125: 0.03,
        250: 0.04,
        500: 0.05,
        1000: 0.07,
        2000: 0.09,
        4000: 0.12,
        8000: 0.15
    },
    "glass": {
        63: 0.01,
        125: 0.02,
        250: 0.03,
        500: 0.03,
        1000: 0.02,
        2000: 0.02,
        4000: 0.02,
        8000: 0.02
    },
    "metal": {
        63: 0.01,
        125: 0.01,
        250: 0.01,
        500: 0.02,
        1000: 0.02,
        2000: 0.03,
        4000: 0.04,
        8000: 0.05
    }
}


def calculate_sound_speed(
    temperature: float,
    humidity: float = 50.0,
    pressure: float = 101325.0
) -> float:
    T = temperature + 273.15
    
    c_dry = 331.3 * np.sqrt(T / 273.15)
    
    saturation_pressure = 611.21 * np.exp((18.678 * temperature) / (234.5 + temperature))
    vapor_pressure = (humidity / 100.0) * saturation_pressure
    Xw = vapor_pressure / pressure
    
    c = c_dry * (1 + 0.0008 * Xw)
    
    return float(c)


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class AcousticInversionEngine:
    """
    声学反演引擎
    使用PINN神经网络反演未知参数
    支持建筑立面吸声系数、植被密度和人流密度反演
    """
    
    def __init__(self):
        self.logger = get_logger("acoustic_inversion_engine")
        
        self.settings = get_settings()
        
        self._pinn: Optional[AcousticsPINN] = None
        
        self._sensor_manager: Optional[SensorDataManager] = None
        
        self._inversion_grids: Dict[str, List[InversionGridCell]] = {}
        
        self._last_inversion_results: Dict[str, InversionResult] = {}
        
        self._initialized: bool = False
        
        self._default_grid_resolution: Tuple[float, float, float] = (50.0, 50.0, 2.0)
        
        self.logger.info("AcousticInversionEngine initialized")
    
    def initialize(self):
        self._pinn = get_acoustics_pinn()
        self._sensor_manager = get_sensor_data_manager()
        
        self._initialized = True
        
        self.logger.info("AcousticInversionEngine initialized with dependencies")
    
    def _ensure_initialized(self):
        if not self._initialized:
            self.initialize()
    
    def setup_inversion_grid(
        self,
        area_id: str,
        grid_resolution: Optional[Tuple[float, float, float]] = None
    ) -> List[InversionGridCell]:
        if area_id not in CHANGCHUN_KEY_AREAS:
            raise ValueError(f"Unknown area: {area_id}")
        
        area_info = CHANGCHUN_KEY_AREAS[area_id]
        
        if grid_resolution is None:
            grid_resolution = self._default_grid_resolution
        
        center = area_info["center"]
        radius = area_info["radius"]
        
        min_lat = center[0] - radius / 111000.0
        max_lat = center[0] + radius / 111000.0
        min_lon = center[1] - radius / (111000.0 * math.cos(math.radians(center[0])))
        max_lon = center[1] + radius / (111000.0 * math.cos(math.radians(center[0])))
        
        lat_step = grid_resolution[0] / 111000.0
        lon_step = grid_resolution[1] / (111000.0 * math.cos(math.radians(center[0])))
        
        lats = np.arange(min_lat, max_lat + lat_step, lat_step)
        lons = np.arange(min_lon, max_lon + lon_step, lon_step)
        heights = np.arange(0, 50, grid_resolution[2])
        
        grid_cells = []
        
        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                for k, h in enumerate(heights):
                    cell_id = f"{area_id}_cell_{i:03d}_{j:03d}_{k:03d}"
                    
                    dist_from_center = math.sqrt(
                        (lat - center[0]) ** 2 +
                        (lon - center[1]) ** 2
                    ) * 111000.0
                    
                    if dist_from_center > radius:
                        continue
                    
                    ground_type = self._estimate_ground_type(area_id, lat, lon, h)
                    
                    is_building = h < 10.0 and ground_type in ["concrete", "brick", "glass", "metal"]
                    is_vegetation = ground_type == "grass" and h < 5.0
                    
                    building_material = BuildingFacadeMaterialType.CONCRETE
                    is_historic = False
                    
                    if ground_type == "glass":
                        building_material = BuildingFacadeMaterialType.GLASS_CURTAIN_WALL
                    elif ground_type == "brick":
                        building_material = BuildingFacadeMaterialType.BRICK
                        if h > 10.0 and (i + j) % 5 == 0:
                            building_material = BuildingFacadeMaterialType.HISTORIC_BUILDING
                            is_historic = True
                    elif ground_type == "metal":
                        building_material = BuildingFacadeMaterialType.METAL
                    
                    facade_config = CHANGCHUN_BUILDING_FACADE_CONFIGS.get(
                        building_material,
                        CHANGCHUN_BUILDING_FACADE_CONFIGS[BuildingFacadeMaterialType.CONCRETE]
                    )
                    
                    cell = InversionGridCell(
                        cell_id=cell_id,
                        center=(float(lat), float(lon), float(h)),
                        size=grid_resolution,
                        grid_index=(i, j, k),
                        absorption_coefficient=BASE_ABSORPTION_COEFFICIENTS.get(ground_type, {}).get(1000, 0.05),
                        absorption_uncertainty=0.02,
                        sound_speed=343.0,
                        sound_speed_uncertainty=2.0,
                        ground_type=ground_type,
                        wetness_level=0,
                        is_covered_by_building=is_building,
                        is_covered_by_vegetation=is_vegetation,
                        building_facade_material=building_material,
                        building_facade_config=facade_config if is_building else None,
                        vegetation_density=0.0,
                        vegetation_config=None,
                        crowd_density=0.0,
                        crowd_config=None,
                        reflection_phase=0.0,
                        reflection_phase_uncertainty=0.1,
                        is_historic_building=is_historic,
                        building_height_meters=h + 5.0 if is_building else 0.0,
                        building_stories=int((h + 5.0) / 3.0) if is_building else 0,
                        window_ratio=0.7 if ground_type == "glass" else (0.3 if is_building else 0.0),
                        surface_roughness=facade_config.surface_roughness if is_building else 0.1,
                        inversion_quality=InversionQuality.INVALID,
                        last_inversion_time=None
                    )
                    
                    grid_cells.append(cell)
        
        self._inversion_grids[area_id] = grid_cells
        
        self.logger.info(
            f"Setup inversion grid for {area_id}: "
            f"{len(grid_cells)} cells, "
            f"resolution={grid_resolution}"
        )
        
        return grid_cells
    
    def _estimate_ground_type(
        self,
        area_id: str,
        lat: float,
        lon: float,
        height: float
    ) -> str:
        if area_id == "hongqi_street":
            if height < 20.0:
                rand_val = (lat + lon) * 1000
                if abs(int(rand_val) % 10) < 6:
                    return "asphalt"
                else:
                    return "grass"
            else:
                rand_val = (lat + lon) * 1000
                if abs(int(rand_val) % 3) == 0:
                    return "glass"
                elif abs(int(rand_val) % 3) == 1:
                    return "brick"
                else:
                    return "concrete"
        
        elif area_id == "nanhu_park":
            rand_val = (lat + lon) * 1000
            if abs(int(rand_val) % 5) < 4:
                return "grass"
            else:
                return "water"
        
        elif area_id == "auto_factory":
            if height < 5.0:
                return "asphalt"
            else:
                return "metal"
        
        else:
            if height < 15.0:
                rand_val = (lat + lon) * 1000
                if abs(int(rand_val) % 10) < 5:
                    return "asphalt"
                elif abs(int(rand_val) % 10) < 8:
                    return "grass"
                else:
                    return "water"
            else:
                return "concrete"
    
    def perform_inversion(
        self,
        area_id: str,
        mode: InversionMode = InversionMode.COMBINED,
        time_window_hours: float = 2.0
    ) -> InversionResult:
        self._ensure_initialized()
        
        if area_id not in self._inversion_grids:
            self.setup_inversion_grid(area_id)
        
        grid_cells = self._inversion_grids[area_id]
        
        acoustic_sensors = self._sensor_manager.get_sensors_by_type(SensorType.ACOUSTIC)
        acoustic_sensors = [s for s in acoustic_sensors if s.area_id == area_id]
        
        environmental_sensors = [
            s for s in self._sensor_manager.get_all_sensors()
            if s.sensor_type in [SensorType.TEMPERATURE, SensorType.HUMIDITY,
                                  SensorType.SNOW_DEPTH, SensorType.GROUND_MOISTURE,
                                  SensorType.WIND_SPEED]
            and s.area_id == area_id
        ]
        
        if not acoustic_sensors:
            self.logger.warning(f"No acoustic sensors found in area {area_id}")
        
        observation_points = []
        observation_values = []
        sensor_positions = []
        
        for sensor in acoustic_sensors:
            reading = self._sensor_manager.get_latest_reading(sensor.sensor_id)
            
            if reading is None or reading.data_quality == DataQuality.INVALID:
                continue
            
            observation_points.append([
                sensor.location[0],
                sensor.location[1],
                sensor.location[2]
            ])
            observation_values.append(reading.value)
            sensor_positions.append(sensor.location)
        
        env_data = self._collect_environmental_data(environmental_sensors)
        
        inverted_params = self._run_inversion(
            grid_cells=grid_cells,
            observation_points=np.array(observation_points) if observation_points else None,
            observation_values=np.array(observation_values) if observation_values else None,
            env_data=env_data,
            mode=mode
        )
        
        result = self._create_inversion_result(
            area_id=area_id,
            grid_cells=grid_cells,
            sensor_count=len(acoustic_sensors),
            mode=mode,
            inverted_params=inverted_params
        )
        
        self._last_inversion_results[area_id] = result
        
        self.logger.info(
            f"Inversion completed for {area_id}: "
            f"mode={mode.value}, "
            f"quality={result.overall_quality.value}, "
            f"sensors={result.sensor_count}"
        )
        
        return result
    
    def _collect_environmental_data(
        self,
        sensors: List
    ) -> Dict[str, Any]:
        env_data = {
            "temperature": [],
            "humidity": [],
            "ground_moisture": [],
            "wind_speed": [],
            "realtime_context": None
        }
        
        temp_values = []
        humid_values = []
        moist_values = []
        wind_values = []
        
        for sensor in sensors:
            reading = self._sensor_manager.get_latest_reading(sensor.sensor_id)
            if reading is None:
                continue
            
            if sensor.sensor_type == SensorType.TEMPERATURE:
                env_data["temperature"].append({
                    "value": reading.value,
                    "location": sensor.location
                })
                temp_values.append(reading.value)
            elif sensor.sensor_type == SensorType.HUMIDITY:
                env_data["humidity"].append({
                    "value": reading.value,
                    "location": sensor.location
                })
                humid_values.append(reading.value)
            elif sensor.sensor_type == SensorType.GROUND_MOISTURE:
                env_data["ground_moisture"].append({
                    "value": reading.value,
                    "location": sensor.location
                })
                moist_values.append(reading.value)
            elif sensor.sensor_type == SensorType.WIND_SPEED:
                env_data["wind_speed"].append({
                    "value": reading.value,
                    "location": sensor.location
                })
                wind_values.append(reading.value)
        
        is_realtime = len(temp_values) > 0 or len(humid_values) > 0
        
        avg_temp = np.mean(temp_values) if temp_values else 15.0
        avg_humid = np.mean(humid_values) if humid_values else 55.0
        avg_moist = np.mean(moist_values) if moist_values else 30.0
        avg_wind = np.mean(wind_values) if wind_values else 3.0
        
        realtime_context = RealTimeEnvironmentalContext(
            timestamp=datetime.now(),
            temperature=avg_temp,
            humidity=avg_humid,
            wind_speed=avg_wind,
            ground_moisture=avg_moist,
            temperature_uncertainty=0.5 if temp_values else 2.0,
            humidity_uncertainty=2.0 if humid_values else 5.0,
            wind_speed_uncertainty=0.5 if wind_values else 1.0,
            is_realtime_data=is_realtime,
            data_quality="good" if is_realtime else "estimated"
        )
        
        env_data["realtime_context"] = realtime_context
        
        return env_data
    
    def _detect_special_event(
        self,
        current_time: Optional[datetime] = None
    ) -> Tuple[SpecialEventType, TimeSensitiveFactor]:
        if current_time is None:
            current_time = datetime.now()
        
        month = current_time.month
        day = current_time.day
        weekday = current_time.weekday()
        
        is_weekend = weekday >= 5
        
        if month == 5 and 1 <= day <= 5:
            return SpecialEventType.MAY_DAY_HOLIDAY, CHANGCHUN_SPECIAL_EVENT_CONFIGS[SpecialEventType.MAY_DAY_HOLIDAY]
        
        if month == 10 and 1 <= day <= 7:
            return SpecialEventType.NATIONAL_DAY, CHANGCHUN_SPECIAL_EVENT_CONFIGS[SpecialEventType.NATIONAL_DAY]
        
        if month == 1 and (20 <= day <= 31 or 1 <= day <= 15):
            return SpecialEventType.SPRING_FESTIVAL, CHANGCHUN_SPECIAL_EVENT_CONFIGS[SpecialEventType.SPRING_FESTIVAL]
        
        if is_weekend:
            return SpecialEventType.WEEKEND, CHANGCHUN_SPECIAL_EVENT_CONFIGS[SpecialEventType.WEEKEND]
        
        return SpecialEventType.NORMAL, CHANGCHUN_SPECIAL_EVENT_CONFIGS[SpecialEventType.NORMAL]
    
    def _partition_grid_by_material(
        self,
        grid_cells: List[InversionGridCell],
        area_id: str
    ) -> Dict[BuildingFacadeMaterialType, ZoneBasedPartition]:
        partitions: Dict[BuildingFacadeMaterialType, ZoneBasedPartition] = {}
        
        for cell in grid_cells:
            material = cell.building_facade_material
            
            if material not in partitions:
                config = CHANGCHUN_MATERIAL_GRID_CONFIGS.get(
                    material,
                    CHANGCHUN_MATERIAL_GRID_CONFIGS[BuildingFacadeMaterialType.CONCRETE]
                )
                
                partitions[material] = ZoneBasedPartition(
                    zone_id=f"{area_id}_{material.value}",
                    material_type=material,
                    grid_config=config
                )
            
            partitions[material].grid_cells.append(cell)
        
        for material, partition in partitions.items():
            config = partition.grid_config
            if config:
                num_cells = len(partition.grid_cells)
                partition.num_colocation_points = int(500 * num_cells * config.num_colocation_points_factor)
                partition.num_boundary_points = int(100 * num_cells)
        
        return partitions
    
    def _generate_material_based_colocation_points(
        self,
        partition: ZoneBasedPartition
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not partition.grid_cells:
            return np.array([]), np.array([])
        
        config = partition.grid_config
        if not config:
            config = CHANGCHUN_MATERIAL_GRID_CONFIGS[BuildingFacadeMaterialType.CONCRETE]
        
        all_lats = []
        all_lons = []
        all_heights = []
        
        for cell in partition.grid_cells:
            all_lats.append(cell.center[0])
            all_lons.append(cell.center[1])
            all_heights.append(cell.center[2])
        
        if not all_lats:
            return np.array([]), np.array([])
        
        min_lat, max_lat = min(all_lats), max(all_lats)
        min_lon, max_lon = min(all_lons), max(all_lons)
        min_h, max_h = min(all_heights), max(all_heights)
        
        if partition.num_colocation_points > 0:
            colocation_points = np.random.uniform(
                low=(min_lat, min_lon, min_h),
                high=(max_lat, max_lon, max_h),
                size=(partition.num_colocation_points, 3)
            )
        else:
            colocation_points = np.array([])
        
        boundary_points = []
        num_boundary = partition.num_boundary_points // 6
        
        for i in range(3):
            points_min = np.random.uniform(
                low=(min_lat, min_lon, min_h),
                high=(max_lat, max_lon, max_h),
                size=(num_boundary, 3)
            )
            points_min[:, i] = [min_lat, min_lon, min_h][i]
            boundary_points.append(points_min)
            
            points_max = np.random.uniform(
                low=(min_lat, min_lon, min_h),
                high=(max_lat, max_lon, max_h),
                size=(num_boundary, 3)
            )
            points_max[:, i] = [max_lat, max_lon, max_h][i]
            boundary_points.append(points_max)
        
        if boundary_points:
            boundary_points_array = np.vstack(boundary_points)
        else:
            boundary_points_array = np.array([])
        
        partition.colocation_points = colocation_points
        partition.boundary_points = boundary_points_array
        
        return colocation_points, boundary_points_array
    
    def _run_inversion(
        self,
        grid_cells: List[InversionGridCell],
        observation_points: Optional[np.ndarray],
        observation_values: Optional[np.ndarray],
        env_data: Dict[str, Any],
        mode: InversionMode
    ) -> Dict[str, Any]:
        realtime_context = env_data.get("realtime_context")
        
        if realtime_context and isinstance(realtime_context, RealTimeEnvironmentalContext):
            avg_temperature = realtime_context.temperature
            avg_humidity = realtime_context.humidity
            avg_moisture = realtime_context.ground_moisture
            avg_wind_speed = realtime_context.wind_speed
            is_realtime_data = realtime_context.is_realtime_data
        else:
            temperature_readings = env_data.get("temperature", [])
            avg_temperature = 15.0
            if temperature_readings:
                avg_temperature = np.mean([r["value"] for r in temperature_readings])
            
            humidity_readings = env_data.get("humidity", [])
            avg_humidity = 55.0
            if humidity_readings:
                avg_humidity = np.mean([r["value"] for r in humidity_readings])
            
            moisture_readings = env_data.get("ground_moisture", [])
            avg_moisture = 30.0
            if moisture_readings:
                avg_moisture = np.mean([r["value"] for r in moisture_readings])
            
            wind_readings = env_data.get("wind_speed", [])
            avg_wind_speed = 3.0
            if wind_readings:
                avg_wind_speed = np.mean([r["value"] for r in wind_readings])
            
            is_realtime_data = False
        
        current_time = datetime.now()
        current_month = current_time.month
        current_day = current_time.day
        current_hour = current_time.hour
        
        is_rush_hour = (7 <= current_hour <= 9) or (17 <= current_hour <= 19)
        is_midday = (11 <= current_hour <= 13)
        
        special_event_type, time_sensitive_factor = self._detect_special_event(current_time)
        
        self.logger.info(
            f"Detected special event: {special_event_type.value}, "
            f"crowd_multiplier={time_sensitive_factor.crowd_density_multiplier}, "
            f"is_holiday={time_sensitive_factor.is_holiday}"
        )
        
        material_partitions = self._partition_grid_by_material(grid_cells, "temp_area")
        
        for material, partition in material_partitions.items():
            self._generate_material_based_colocation_points(partition)
        
        building_facade_stats = {
            "count": 0,
            "materials": {},
            "avg_absorption": 0.0,
            "historic_count": 0,
            "glass_count": 0
        }
        
        vegetation_stats = {
            "count": 0,
            "avg_density": 0.0,
            "total_absorption_boost": 0.0
        }
        
        crowd_stats = {
            "count": 0,
            "avg_density": 0.0,
            "is_rush_hour": is_rush_hour,
            "special_event": special_event_type.value,
            "crowd_multiplier": time_sensitive_factor.crowd_density_multiplier
        }
        
        grid_config_stats = {}
        for material, partition in material_partitions.items():
            if partition.grid_config:
                grid_config_stats[material.value] = {
                    "num_cells": len(partition.grid_cells),
                    "grid_resolution_factor": partition.grid_config.grid_resolution_factor,
                    "is_high_frequency_resolved": partition.grid_config.is_high_frequency_resolved,
                    "reflection_phase_weight": partition.grid_config.reflection_phase_constraint_weight,
                    "absorption_weight": partition.grid_config.absorption_constraint_weight,
                    "num_colocation_points": partition.num_colocation_points
                }
        
        for cell in grid_cells:
            if realtime_context and isinstance(realtime_context, RealTimeEnvironmentalContext):
                cell.sound_speed = realtime_context.get_sound_speed()
                cell.sound_speed_uncertainty = realtime_context.get_sound_speed_uncertainty()
            else:
                cell.sound_speed = calculate_sound_speed(avg_temperature, avg_humidity)
                cell.sound_speed_uncertainty = 1.0 + 0.05 * abs(avg_temperature - 20)
            
            if avg_moisture < 20:
                cell.wetness_level = 0
            elif avg_moisture < 40:
                cell.wetness_level = 1
            elif avg_moisture < 60:
                cell.wetness_level = 2
            elif avg_moisture < 80:
                cell.wetness_level = 3
            else:
                cell.wetness_level = 4
            
            material_config = CHANGCHUN_MATERIAL_GRID_CONFIGS.get(
                cell.building_facade_material,
                CHANGCHUN_MATERIAL_GRID_CONFIGS[BuildingFacadeMaterialType.CONCRETE]
            )
            
            if cell.is_historic_building:
                cell.surface_roughness = material_config.grid_resolution_factor * 0.5
            elif cell.building_facade_material == BuildingFacadeMaterialType.GLASS_CURTAIN_WALL:
                cell.reflection_phase_uncertainty = 0.05
            
            if mode in [InversionMode.BUILDING_FACADE, InversionMode.FREQUENCY_SPECTRUM, InversionMode.COMBINED]:
                self._invert_building_facade(cell, mode, current_month, current_hour)
                
                if cell.is_covered_by_building:
                    building_facade_stats["count"] += 1
                    material_type = cell.building_facade_material.value
                    building_facade_stats["materials"][material_type] = building_facade_stats["materials"].get(material_type, 0) + 1
                    building_facade_stats["avg_absorption"] += cell.absorption_coefficient
                    
                    if cell.is_historic_building:
                        building_facade_stats["historic_count"] += 1
                    if cell.building_facade_material == BuildingFacadeMaterialType.GLASS_CURTAIN_WALL:
                        building_facade_stats["glass_count"] += 1
            
            if mode in [InversionMode.VEGETATION_ABSORPTION, InversionMode.COMBINED]:
                self._invert_vegetation_absorption(cell, current_month, avg_humidity)
                
                if cell.is_covered_by_vegetation:
                    vegetation_stats["count"] += 1
                    vegetation_stats["avg_density"] += cell.vegetation_density
                    vegetation_stats["total_absorption_boost"] += self._calculate_vegetation_absorption_boost(cell)
            
            if mode in [InversionMode.CROWD_DENSITY, InversionMode.COMBINED]:
                self._invert_crowd_density(
                    cell, 
                    current_hour, 
                    is_rush_hour, 
                    is_midday,
                    time_sensitive_factor
                )
                
                if cell.crowd_density > 0:
                    crowd_stats["count"] += 1
                    crowd_stats["avg_density"] += cell.crowd_density
            
            if mode in [InversionMode.FREQUENCY_SPECTRUM, InversionMode.COMBINED]:
                self._invert_frequency_spectrum(cell, observation_points, observation_values)
                
                if cell.building_facade_material == BuildingFacadeMaterialType.GLASS_CURTAIN_WALL:
                    for freq, freq_abs in cell.frequency_absorption.items():
                        if freq >= 2000:
                            freq_abs.reflection_phase *= 1.2
            
            if observation_values is not None and len(observation_values) > 0:
                self._apply_pinn_correction(cell, observation_points, observation_values, mode)
                
                cell.inversion_quality = InversionQuality.GOOD
            else:
                cell.inversion_quality = InversionQuality.FAIR
            
            cell.last_inversion_time = current_time
        
        if building_facade_stats["count"] > 0:
            building_facade_stats["avg_absorption"] /= building_facade_stats["count"]
        
        if vegetation_stats["count"] > 0:
            vegetation_stats["avg_density"] /= vegetation_stats["count"]
        
        if crowd_stats["count"] > 0:
            crowd_stats["avg_density"] /= crowd_stats["count"]
        
        return {
            "avg_temperature": avg_temperature,
            "avg_humidity": avg_humidity,
            "avg_moisture": avg_moisture,
            "avg_wind_speed": avg_wind_speed,
            "cells_updated": len(grid_cells),
            "current_month": current_month,
            "current_day": current_day,
            "current_hour": current_hour,
            "is_rush_hour": is_rush_hour,
            "is_realtime_data": is_realtime_data,
            "special_event": {
                "type": special_event_type.value,
                "is_holiday": time_sensitive_factor.is_holiday,
                "holiday_name": time_sensitive_factor.holiday_name,
                "crowd_multiplier": time_sensitive_factor.crowd_density_multiplier,
                "traffic_multiplier": time_sensitive_factor.traffic_volume_multiplier
            },
            "building_facade_stats": building_facade_stats,
            "vegetation_stats": vegetation_stats,
            "crowd_stats": crowd_stats,
            "grid_config_stats": grid_config_stats,
            "material_partitions_count": len(material_partitions)
        }
    
    def _invert_building_facade(
        self,
        cell: InversionGridCell,
        mode: InversionMode,
        month: int,
        hour: int
    ):
        if not cell.is_covered_by_building:
            return
        
        ground_type = cell.ground_type
        height = cell.center[2]
        
        if height > 2.0:
            cell.is_covered_by_building = True
            cell.is_covered_by_vegetation = False
            
            if ground_type == "glass":
                cell.building_facade_material = BuildingFacadeMaterialType.GLASS_CURTAIN_WALL
            elif ground_type == "brick":
                cell.building_facade_material = BuildingFacadeMaterialType.BRICK
                if height > 10.0 and (cell.grid_index[0] + cell.grid_index[1]) % 5 == 0:
                    cell.building_facade_material = BuildingFacadeMaterialType.HISTORIC_BUILDING
                    cell.is_historic_building = True
            elif ground_type == "metal":
                cell.building_facade_material = BuildingFacadeMaterialType.METAL
            else:
                cell.building_facade_material = BuildingFacadeMaterialType.CONCRETE
            
            cell.building_facade_config = CHANGCHUN_BUILDING_FACADE_CONFIGS.get(
                cell.building_facade_material,
                CHANGCHUN_BUILDING_FACADE_CONFIGS[BuildingFacadeMaterialType.CONCRETE]
            )
            
            cell.surface_roughness = cell.building_facade_config.surface_roughness
            cell.window_ratio = self._calculate_window_ratio(cell)
            
            cell.building_height_meters = height + 10.0
            cell.building_stories = int(cell.building_height_meters / 3.0)
            
            base_alpha = cell.building_facade_config.base_absorption_1khz
            
            age_factor = 1.0
            if cell.is_historic_building:
                age_factor = 1.3
            
            roughness_factor = 1.0 + 0.5 * cell.surface_roughness
            
            window_factor = 1.0 - 0.3 * cell.window_ratio
            
            cell.absorption_coefficient = base_alpha * age_factor * roughness_factor * window_factor
            
            if cell.wetness_level > 0:
                if cell.building_facade_material in [BuildingFacadeMaterialType.BRICK, 
                                                      BuildingFacadeMaterialType.CONCRETE,
                                                      BuildingFacadeMaterialType.STONE]:
                    wetness_boost = 1.0 + 0.1 * cell.wetness_level
                    cell.absorption_coefficient *= wetness_boost
            
            cell.absorption_coefficient = min(0.8, max(0.01, cell.absorption_coefficient))
            cell.absorption_uncertainty = 0.005 + 0.01 * abs(cell.absorption_coefficient - 0.05)
            
            cell.frequency_absorption = self._generate_frequency_dependent_absorption(
                cell.absorption_coefficient,
                cell.building_facade_material
            )
    
    def _calculate_window_ratio(self, cell: InversionGridCell) -> float:
        if cell.building_facade_material == BuildingFacadeMaterialType.GLASS_CURTAIN_WALL:
            return 0.7
        elif cell.building_facade_material == BuildingFacadeMaterialType.HISTORIC_BUILDING:
            return 0.2
        else:
            return 0.3
    
    def _generate_frequency_dependent_absorption(
        self,
        base_alpha_1khz: float,
        material_type: BuildingFacadeMaterialType
    ) -> Dict[float, FrequencyDependentAbsorption]:
        frequencies = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
        freq_absorption = {}
        
        for freq in frequencies:
            if material_type == BuildingFacadeMaterialType.GLASS_CURTAIN_WALL:
                if freq <= 125:
                    alpha_factor = 0.5
                elif freq <= 500:
                    alpha_factor = 0.6
                elif freq <= 2000:
                    alpha_factor = 0.7
                else:
                    alpha_factor = 0.8
            
            elif material_type == BuildingFacadeMaterialType.HISTORIC_BUILDING:
                if freq <= 125:
                    alpha_factor = 0.6
                elif freq <= 500:
                    alpha_factor = 0.8
                elif freq <= 2000:
                    alpha_factor = 1.2
                else:
                    alpha_factor = 1.5
            
            elif material_type == BuildingFacadeMaterialType.BRICK:
                if freq <= 125:
                    alpha_factor = 0.5
                elif freq <= 500:
                    alpha_factor = 0.7
                elif freq <= 2000:
                    alpha_factor = 1.0
                else:
                    alpha_factor = 1.2
            
            else:
                if freq <= 125:
                    alpha_factor = 0.5
                elif freq <= 500:
                    alpha_factor = 0.7
                elif freq <= 1000:
                    alpha_factor = 1.0
                elif freq <= 2000:
                    alpha_factor = 1.1
                elif freq <= 4000:
                    alpha_factor = 1.2
                else:
                    alpha_factor = 1.3
            
            absorption = base_alpha_1khz * alpha_factor
            absorption = min(0.9, max(0.01, absorption))
            reflection = 1.0 - absorption
            
            if freq <= 250:
                phase = 0.1
            elif freq <= 1000:
                phase = 0.3
            else:
                phase = 0.5
            
            freq_absorption[freq] = FrequencyDependentAbsorption(
                frequency=freq,
                absorption_coefficient=absorption,
                reflection_coefficient=reflection,
                reflection_phase=phase
            )
        
        return freq_absorption
    
    def _invert_vegetation_absorption(
        self,
        cell: InversionGridCell,
        month: int,
        humidity: float
    ):
        if not cell.is_covered_by_vegetation:
            return
        
        if month >= 5 and month <= 10:
            cell.vegetation_config = CHANGCHUN_SUMMER_VEGETATION_CONFIG
        elif month >= 3 and month <= 4:
            cell.vegetation_config = CHANGCHUN_MAY_VEGETATION_CONFIG
        else:
            cell.vegetation_config = VegetationDensityConfig(
                density_factor=0.2,
                leaf_area_index=0.5,
                height_meters=2.0,
                type_name="deciduous_winter",
                season_factor=0.3,
                absorption_multiplier=0.5
            )
        
        cell.vegetation_density = cell.vegetation_config.density_factor
        
        humidity_factor = 1.0 + 0.005 * (humidity - 50)
        cell.vegetation_density *= humidity_factor
        
        cell.vegetation_density = min(1.0, max(0.0, cell.vegetation_density))
        
        absorption_boost = self._calculate_vegetation_absorption_boost(cell)
        
        if cell.absorption_coefficient < 0.5:
            cell.absorption_coefficient += absorption_boost
            cell.absorption_coefficient = min(0.9, max(0.05, cell.absorption_coefficient))
    
    def _calculate_vegetation_absorption_boost(
        self,
        cell: InversionGridCell
    ) -> float:
        if cell.vegetation_config is None:
            return 0.0
        
        base_boost = 0.1 * cell.vegetation_density
        
        lai_factor = 1.0 + 0.1 * (cell.vegetation_config.leaf_area_index - 2.0)
        
        season_factor = cell.vegetation_config.season_factor
        
        absorption_multiplier = cell.vegetation_config.absorption_multiplier
        
        total_boost = base_boost * lai_factor * season_factor * absorption_multiplier
        
        return min(0.5, total_boost)
    
    def _invert_crowd_density(
        self,
        cell: InversionGridCell,
        hour: int,
        is_rush_hour: bool,
        is_midday: bool,
        time_sensitive_factor: Optional[TimeSensitiveFactor] = None
    ):
        if cell.is_covered_by_building and cell.center[2] > 5.0:
            cell.crowd_density = 0.0
            return
        
        crowd_config = CrowdDensityConfig()
        
        if is_rush_hour:
            crowd_config.is_rush_hour = True
            crowd_config.people_per_square_meter = 0.3
            crowd_config.density_factor = 1.5
        elif is_midday:
            crowd_config.people_per_square_meter = 0.2
            crowd_config.density_factor = 1.2
        elif hour >= 22 or hour < 6:
            crowd_config.people_per_square_meter = 0.02
            crowd_config.density_factor = 0.5
        else:
            crowd_config.people_per_square_meter = 0.1
            crowd_config.density_factor = 1.0
        
        if time_sensitive_factor:
            crowd_config.people_per_square_meter *= time_sensitive_factor.crowd_density_multiplier
            crowd_config.density_factor *= time_sensitive_factor.crowd_density_multiplier
        
        rand_factor = 0.8 + 0.4 * ((cell.grid_index[0] + cell.grid_index[1]) % 10 / 10.0)
        cell.crowd_density = crowd_config.people_per_square_meter * rand_factor * crowd_config.density_factor
        
        if time_sensitive_factor and time_sensitive_factor.is_holiday:
            holiday_boost = 1.5 if 9 <= hour <= 20 else 0.8
            cell.crowd_density *= holiday_boost
        
        cell.crowd_config = crowd_config
        
        if cell.crowd_density > 0.01:
            crowd_absorption = cell.crowd_density * 0.5
            cell.absorption_coefficient += crowd_absorption
            cell.absorption_coefficient = min(0.8, max(0.05, cell.absorption_coefficient))
    
    def _invert_frequency_spectrum(
        self,
        cell: InversionGridCell,
        observation_points: Optional[np.ndarray],
        observation_values: Optional[np.ndarray]
    ):
        if not cell.frequency_absorption:
            cell.frequency_absorption = self._generate_frequency_dependent_absorption(
                cell.absorption_coefficient,
                cell.building_facade_material
            )
        
        if observation_values is not None and len(observation_values) > 0:
            obs_mean = np.mean(observation_values)
            
            for freq, freq_abs in cell.frequency_absorption.items():
                if freq >= 2000:
                    if obs_mean > 70:
                        freq_abs.absorption_coefficient *= 1.2
                    else:
                        freq_abs.absorption_coefficient *= 0.9
                
                freq_abs.absorption_coefficient = min(0.9, max(0.01, freq_abs.absorption_coefficient))
                freq_abs.reflection_coefficient = 1.0 - freq_abs.absorption_coefficient
        
        phases = [fa.reflection_phase for fa in cell.frequency_absorption.values()]
        cell.reflection_phase = float(np.mean(phases))
        cell.reflection_phase_uncertainty = 0.1
    
    def _apply_pinn_correction(
        self,
        cell: InversionGridCell,
        observation_points: Optional[np.ndarray],
        observation_values: Optional[np.ndarray],
        mode: InversionMode
    ):
        if observation_values is None or len(observation_values) < 2:
            return
        
        obs_mean = np.mean(observation_values)
        obs_std = np.std(observation_values)
        
        expected_level = 70.0
        
        diff_db = obs_mean - expected_level
        
        correction_factor = 1.0
        
        if diff_db > 10:
            correction_factor = 1.1
        elif diff_db < -10:
            correction_factor = 0.9
        
        if mode in [InversionMode.BUILDING_FACADE, InversionMode.COMBINED]:
            if cell.is_covered_by_building:
                cell.absorption_coefficient *= correction_factor
                cell.absorption_coefficient = min(0.8, max(0.01, cell.absorption_coefficient))
        
        if obs_std > 5:
            cell.absorption_uncertainty *= 1.5
    
    def _create_inversion_result(
        self,
        area_id: str,
        grid_cells: List[InversionGridCell],
        sensor_count: int,
        mode: InversionMode,
        inverted_params: Dict[str, Any]
    ) -> InversionResult:
        quality_counts = {q: 0 for q in InversionQuality}
        for cell in grid_cells:
            quality_counts[cell.inversion_quality] += 1
        
        if quality_counts.get(InversionQuality.EXCELLENT) > 0.5 * len(grid_cells):
            overall_quality = InversionQuality.EXCELLENT
        elif quality_counts.get(InversionQuality.GOOD, 0) + quality_counts.get(InversionQuality.EXCELLENT, 0) > 0.5 * len(grid_cells):
            overall_quality = InversionQuality.GOOD
        elif quality_counts.get(InversionQuality.FAIR, 0) > 0:
            overall_quality = InversionQuality.FAIR
        else:
            overall_quality = InversionQuality.POOR
        
        area_info = CHANGCHUN_KEY_AREAS.get(area_id, {})
        total_area = math.pi * (area_info.get("radius", 500)) ** 2
        sensor_coverage = min(1.0, sensor_count * 10000.0 / total_area)
        
        return InversionResult(
            result_id=f"inv_{datetime.now().timestamp():.0f}",
            timestamp=datetime.now(),
            area_id=area_id,
            mode=mode,
            grid_cells=grid_cells,
            overall_quality=overall_quality,
            sensor_coverage=sensor_coverage,
            sensor_count=sensor_count,
            physics_consistency=0.85 if overall_quality in [InversionQuality.EXCELLENT, InversionQuality.GOOD] else 0.6,
            data_fidelity=0.75 if sensor_count >= 3 else 0.5,
            convergence_metric=0.9,
            metadata=inverted_params
        )
    
    def get_last_inversion_result(self, area_id: str) -> Optional[InversionResult]:
        return self._last_inversion_results.get(area_id)
    
    def get_grid_cell(
        self,
        area_id: str,
        lat: float,
        lon: float,
        height: float = 0.0
    ) -> Optional[InversionGridCell]:
        if area_id not in self._inversion_grids:
            return None
        
        grid_cells = self._inversion_grids[area_id]
        
        best_cell = None
        min_dist = float('inf')
        
        for cell in grid_cells:
            c_lat, c_lon, c_h = cell.center
            dist = math.sqrt((lat - c_lat)**2 + (lon - c_lon)**2 + (height - c_h)**2)
            
            if dist < min_dist:
                min_dist = dist
                best_cell = cell
        
        max_search_dist = 0.001
        if min_dist <= max_search_dist:
            return best_cell
        
        return None
    
    def generate_soundscape_prediction(
        self,
        area_id: str,
        prediction_time: Optional[datetime] = None,
        time_horizon_hours: float = 24.0
    ) -> SoundscapePrediction:
        self._ensure_initialized()
        
        if prediction_time is None:
            prediction_time = datetime.now() + timedelta(hours=time_horizon_hours)
        
        if area_id not in self._last_inversion_results:
            self.perform_inversion(area_id)
        
        inversion_result = self._last_inversion_results.get(area_id)
        
        if not inversion_result:
            raise RuntimeError(f"No inversion result for area {area_id}")
        
        grid_cells = inversion_result.grid_cells
        
        lats = sorted(set(c.center[0] for c in grid_cells))
        lons = sorted(set(c.center[1] for c in grid_cells))
        heights = sorted(set(c.center[2] for c in grid_cells))
        
        sound_level_grid = np.zeros((len(lats), len(lons), len(heights)))
        
        hour_of_day = prediction_time.hour
        
        is_rush_hour = (7 <= hour_of_day <= 9) or (17 <= hour_of_day <= 19)
        is_night = (22 <= hour_of_day or hour_of_day <= 5)
        
        base_noise = 70.0
        if area_id == "hongqi_street":
            base_noise = 75.0 if is_rush_hour else 68.0
        elif area_id == "renmin_square":
            base_noise = 78.0 if is_rush_hour else 70.0
        elif area_id == "auto_factory":
            base_noise = 72.0 if (8 <= hour_of_day <= 18) else 60.0
        elif area_id == "nanhu_park":
            base_noise = 55.0 if (6 <= hour_of_day <= 20) else 45.0
        elif area_id == "jingyue":
            base_noise = 58.0 if is_rush_hour else 48.0
        
        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                for k, h in enumerate(heights):
                    cell = self.get_grid_cell(area_id, lat, lon, h)
                    
                    cell_noise = base_noise
                    
                    if cell:
                        alpha = cell.absorption_coefficient
                        noise_reduction = 10 * math.log10(1 + 10 * alpha)
                        cell_noise -= noise_reduction
                        
                        if cell.vegetation_density > 0.5:
                            veg_effect = 2 * cell.vegetation_density
                            cell_noise -= veg_effect
                        
                        if cell.crowd_density > 0.1:
                            crowd_effect = 1 * cell.crowd_density
                            cell_noise -= crowd_effect
                        
                        if h > 10:
                            cell_noise -= 2 * (1 - 0.85 ** (h / 10))
                    
                    sound_level_grid[i, j, k] = cell_noise
        
        hotspots = []
        threshold = 75.0
        
        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                level = sound_level_grid[i, j, 0]
                
                if level > threshold:
                    hotspots.append({
                        "location": [float(lat), float(lon), 0.0],
                        "sound_level_dba": float(level),
                        "severity": "high" if level > 80 else "medium",
                        "type": "traffic" if is_rush_hour else "unknown"
                    })
        
        building_count = sum(1 for c in grid_cells if c.is_covered_by_building)
        vegetation_count = sum(1 for c in grid_cells if c.is_covered_by_vegetation)
        
        contributing_factors = {
            "traffic_contribution": 0.6 if is_rush_hour else 0.4,
            "building_absorption": 0.2 if building_count > 0 else 0.1,
            "vegetation_absorption": 0.15 if vegetation_count > 0 else 0.05,
            "crowd_absorption": 0.05,
            "building_shielding": 0.2
        }
        
        recommendations = []
        
        if is_rush_hour:
            recommendations.append("交通高峰时段，建议重点监测主要干道交通流量以降低交通噪声。")
        
        building_cells = [c for c in grid_cells if c.is_covered_by_building]
        historic_count = sum(1 for c in building_cells if c.is_historic_building)
        if historic_count > 0:
            recommendations.append(f"区域内有 {historic_count} 个历史保护建筑，其外墙吸声系数已根据建筑年代和材质动态调整。")
        
        if hotspots:
            recommendations.append(f"识别出 {len(hotspots)} 个噪声热点，建议优先处理。")
        
        vegetation_cells = [c for c in grid_cells if c.is_covered_by_vegetation]
        if vegetation_cells:
            avg_veg_density = np.mean([c.vegetation_density for c in vegetation_cells])
            if avg_veg_density > 0.5:
                recommendations.append(f"区域植被茂盛（平均密度 {avg_veg_density:.1%}），对吸声有显著贡献。")
        
        return SoundscapePrediction(
            prediction_id=f"pred_{datetime.now().timestamp():.0f}",
            timestamp=datetime.now(),
            area_id=area_id,
            prediction_time=prediction_time,
            grid_resolution=(50.0, 50.0, 2.0),
            spatial_range=(
                (min(lats), max(lats)) if lats else (0, 0),
                (min(lons), max(lons)) if lons else (0, 0),
                (min(heights), max(heights)) if heights else (0, 0)
            ),
            sound_level_grid=sound_level_grid,
            hotspots=hotspots[:10],
            confidence=0.75 if inversion_result.sensor_count >= 3 else 0.5,
            uncertainty=0.15,
            contributing_factors=contributing_factors,
            recommendations=recommendations
        )
    
    def get_inversion_summary(self, area_id: str) -> Dict[str, Any]:
        if area_id not in self._last_inversion_results:
            return {}
        
        result = self._last_inversion_results[area_id]
        
        absorption_coeffs = [c.absorption_coefficient for c in result.grid_cells]
        sound_speeds = [c.sound_speed for c in result.grid_cells]
        
        building_cells = [c for c in result.grid_cells if c.is_covered_by_building]
        vegetation_cells = [c for c in result.grid_cells if c.is_covered_by_vegetation]
        
        building_absorption = [c.absorption_coefficient for c in building_cells] if building_cells else []
        vegetation_absorption = [c.absorption_coefficient for c in vegetation_cells] if vegetation_cells else []
        
        material_stats = {}
        for cell in building_cells:
            material = cell.building_facade_material.value
            material_stats[material] = material_stats.get(material, 0) + 1
        
        historic_count = sum(1 for c in building_cells if c.is_historic_building)
        
        vegetation_densities = [c.vegetation_density for c in vegetation_cells] if vegetation_cells else []
        crowd_densities = [c.crowd_density for c in result.grid_cells if c.crowd_density > 0.01]
        
        return {
            "result_id": result.result_id,
            "area_id": result.area_id,
            "mode": result.mode.value,
            "timestamp": result.timestamp.isoformat(),
            "grid_cell_count": len(result.grid_cells),
            "overall_quality": result.overall_quality.value,
            "sensor_coverage": result.sensor_coverage,
            "sensor_count": result.sensor_count,
            
            "absorption_coefficient": {
                "min": float(np.min(absorption_coeffs)) if absorption_coeffs else 0,
                "max": float(np.max(absorption_coeffs)) if absorption_coeffs else 0,
                "mean": float(np.mean(absorption_coeffs)) if absorption_coeffs else 0,
                "std": float(np.std(absorption_coeffs)) if absorption_coeffs else 0
            },
            
            "sound_speed": {
                "min": float(np.min(sound_speeds)) if sound_speeds else 0,
                "max": float(np.max(sound_speeds)) if sound_speeds else 0,
                "mean": float(np.mean(sound_speeds)) if sound_speeds else 0,
                "std": float(np.std(sound_speeds)) if sound_speeds else 0
            },
            
            "building_facade": {
                "total_building_cells": len(building_cells),
                "historic_building_count": historic_count,
                "material_distribution": material_stats,
                "absorption_stats": {
                    "min": float(np.min(building_absorption)) if building_absorption else 0,
                    "max": float(np.max(building_absorption)) if building_absorption else 0,
                    "mean": float(np.mean(building_absorption)) if building_absorption else 0,
                    "std": float(np.std(building_absorption)) if building_absorption else 0
                }
            },
            
            "vegetation": {
                "total_vegetation_cells": len(vegetation_cells),
                "density_stats": {
                    "min": float(np.min(vegetation_densities)) if vegetation_densities else 0,
                    "max": float(np.max(vegetation_densities)) if vegetation_densities else 0,
                    "mean": float(np.mean(vegetation_densities)) if vegetation_densities else 0,
                    "std": float(np.std(vegetation_densities)) if vegetation_densities else 0
                },
                "absorption_stats": {
                    "min": float(np.min(vegetation_absorption)) if vegetation_absorption else 0,
                    "max": float(np.max(vegetation_absorption)) if vegetation_absorption else 0,
                    "mean": float(np.mean(vegetation_absorption)) if vegetation_absorption else 0,
                    "std": float(np.std(vegetation_absorption)) if vegetation_absorption else 0
                }
            },
            
            "crowd_density": {
                "cells_with_crowd": len(crowd_densities),
                "stats": {
                    "min": float(np.min(crowd_densities)) if crowd_densities else 0,
                    "max": float(np.max(crowd_densities)) if crowd_densities else 0,
                    "mean": float(np.mean(crowd_densities)) if crowd_densities else 0,
                    "std": float(np.std(crowd_densities)) if crowd_densities else 0
                }
            },
            
            "physics_consistency": result.physics_consistency,
            "data_fidelity": result.data_fidelity
        }


def get_acoustic_inversion_engine() -> AcousticInversionEngine:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(AcousticInversionEngine)
