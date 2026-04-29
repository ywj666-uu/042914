"""
听觉指纹孪生系统
构建3D声景数字孪生，将频谱能量映射至城市模型
直观展示并模拟干预效果
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import json
import math
import warnings

from src.core.settings import get_settings
from src.core.errors import DataException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


class CityZoneType(Enum):
    RESIDENTIAL = "residential"
    COMMERCIAL = "commercial"
    INDUSTRIAL = "industrial"
    ROAD = "road"
    PARK = "park"
    SCHOOL = "school"
    HOSPITAL = "hospital"
    WATER = "water"


class SoundSourceType(Enum):
    TRAFFIC = "traffic"
    CONSTRUCTION = "construction"
    CROWD = "crowd"
    INDUSTRY = "industry"
    WIND = "wind"
    OTHER = "other"


class SimulationStatus(Enum):
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Point3D:
    x: float
    y: float
    z: float
    
    def to_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)
    
    def distance_to(self, other: "Point3D") -> float:
        return math.sqrt(
            (self.x - other.x) ** 2 +
            (self.y - other.y) ** 2 +
            (self.z - other.z) ** 2
        )


@dataclass
class Building:
    building_id: str
    name: str = ""
    position: Point3D = field(default_factory=lambda: Point3D(0, 0, 0))
    dimensions: Tuple[float, float, float] = (10.0, 10.0, 20.0)
    zone_type: str = CityZoneType.RESIDENTIAL.value
    acoustic_properties: Dict[str, float] = field(default_factory=lambda: {
        "sound_reflection": 0.7,
        "sound_absorption": 0.3,
        "sound_transmission": 0.01
    })
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "building_id": self.building_id,
            "name": self.name,
            "position": self.position.to_tuple(),
            "dimensions": self.dimensions,
            "zone_type": self.zone_type,
            "acoustic_properties": self.acoustic_properties
        }


@dataclass
class SoundSource:
    source_id: str
    source_type: str = SoundSourceType.TRAFFIC.value
    position: Point3D = field(default_factory=lambda: Point3D(0, 0, 0))
    
    db_level: float = 60.0
    frequency_spectrum: Dict[str, float] = field(default_factory=lambda: {
        "low": 0.6,
        "mid": 0.3,
        "high": 0.1
    })
    
    directivity_pattern: str = "omnidirectional"
    active: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_type": self.source_type,
            "position": self.position.to_tuple(),
            "db_level": self.db_level,
            "frequency_spectrum": self.frequency_spectrum,
            "directivity_pattern": self.directivity_pattern,
            "active": self.active
        }


@dataclass
class MicrophoneNode:
    node_id: str
    position: Point3D = field(default_factory=lambda: Point3D(0, 0, 0))
    
    sensitivity_db: float = -42.0
    sampling_rate: int = 22050
    
    measured_db: Optional[float] = None
    last_updated: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "position": self.position.to_tuple(),
            "sensitivity_db": self.sensitivity_db,
            "sampling_rate": self.sampling_rate,
            "measured_db": self.measured_db,
            "last_updated": self.last_updated.isoformat() if self.last_updated else None
        }


@dataclass
class SoundLevelGrid:
    grid_id: str
    bounds: Tuple[Point3D, Point3D] = field(default_factory=lambda: (
        Point3D(0, 0, 0), Point3D(1000, 1000, 50)
    ))
    resolution: float = 10.0
    
    data_2d: np.ndarray = field(default_factory=lambda: np.array([]))
    data_3d: Dict[int, np.ndarray] = field(default_factory=dict)
    
    timestamp: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "grid_id": self.grid_id,
            "bounds": (self.bounds[0].to_tuple(), self.bounds[1].to_tuple()),
            "resolution": self.resolution,
            "shape_2d": list(self.data_2d.shape) if self.data_2d.size > 0 else [],
            "z_levels": list(self.data_3d.keys()),
            "timestamp": self.timestamp.isoformat() if self.timestamp else None
        }


@dataclass
class InterventionSimulation:
    simulation_id: str
    name: str
    description: str = ""
    
    intervention_type: str = "green_wave"
    target_zone: Optional[str] = None
    
    parameters: Dict[str, Any] = field(default_factory=dict)
    
    baseline_noise: float = 0.0
    predicted_noise: float = 0.0
    
    estimated_db_reduction: float = 0.0
    affected_area_percent: float = 0.0
    
    status: str = SimulationStatus.IDLE.value
    results: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "simulation_id": self.simulation_id,
            "name": self.name,
            "description": self.description,
            "intervention_type": self.intervention_type,
            "target_zone": self.target_zone,
            "parameters": self.parameters,
            "baseline_noise": self.baseline_noise,
            "predicted_noise": self.predicted_noise,
            "estimated_db_reduction": self.estimated_db_reduction,
            "affected_area_percent": self.affected_area_percent,
            "status": self.status,
            "results": self.results
        }


@dataclass
class FrequencyEnergyMap:
    map_id: str
    
    low_band: Tuple[float, float] = (0.0, 250.0)
    mid_band: Tuple[float, float] = (250.0, 2000.0)
    high_band: Tuple[float, float] = (2000.0, 20000.0)
    
    low_energy_grid: np.ndarray = field(default_factory=lambda: np.array([]))
    mid_energy_grid: np.ndarray = field(default_factory=lambda: np.array([]))
    high_energy_grid: np.ndarray = field(default_factory=lambda: np.array([]))
    
    timestamp: datetime = field(default_factory=datetime.now)
    
    def get_total_energy(self) -> np.ndarray:
        if self.low_energy_grid.size == 0:
            return np.array([])
        
        return self.low_energy_grid + self.mid_energy_grid + self.high_energy_grid
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "map_id": self.map_id,
            "low_band": self.low_band,
            "mid_band": self.mid_band,
            "high_band": self.high_band,
            "grid_shape": list(self.low_energy_grid.shape) if self.low_energy_grid.size > 0 else [],
            "timestamp": self.timestamp.isoformat() if self.timestamp else None
        }


class ChangchunCityModel:
    def __init__(self):
        self.logger = get_logger("changchun_city_model")
        
        self._buildings: Dict[str, Building] = {}
        self._sound_sources: Dict[str, SoundSource] = {}
        self._microphone_nodes: Dict[str, MicrophoneNode] = {}
        self._zones: Dict[str, Dict[str, Any]] = {}
        
        self._initialize_changchun_model()
        
        self.logger.info("Changchun City Model initialized")
    
    def _initialize_changchun_model(self) -> None:
        center_lat = 43.88
        center_lon = 125.32
        
        buildings_config = [
            {
                "id": "building_renmin_plaza_1",
                "name": "人民广场一号",
                "position": (43.8700, 125.3300, 15.0),
                "dimensions": (50.0, 50.0, 80.0),
                "zone": CityZoneType.COMMERCIAL.value
            },
            {
                "id": "building_train_station",
                "name": "长春站",
                "position": (43.8800, 125.3100, 5.0),
                "dimensions": (150.0, 80.0, 25.0),
                "zone": CityZoneType.COMMERCIAL.value
            },
            {
                "id": "building_auto_factory",
                "name": "一汽厂房",
                "position": (43.8600, 125.3000, 8.0),
                "dimensions": (200.0, 150.0, 20.0),
                "zone": CityZoneType.INDUSTRIAL.value
            },
            {
                "id": "building_jingyue_campus",
                "name": "净月校区",
                "position": (43.9000, 125.3500, 10.0),
                "dimensions": (100.0, 80.0, 30.0),
                "zone": CityZoneType.SCHOOL.value
            },
            {
                "id": "building_nanhu_park",
                "name": "南湖公园",
                "position": (43.8550, 125.3200, 2.0),
                "dimensions": (500.0, 400.0, 5.0),
                "zone": CityZoneType.PARK.value
            },
            {
                "id": "building_hospital_1",
                "name": "吉大一院",
                "position": (43.8750, 125.3150, 8.0),
                "dimensions": (120.0, 100.0, 40.0),
                "zone": CityZoneType.HOSPITAL.value
            },
        ]
        
        for config in buildings_config:
            pos = config["position"]
            building = Building(
                building_id=config["id"],
                name=config["name"],
                position=Point3D(pos[0], pos[1], pos[2]),
                dimensions=config["dimensions"],
                zone_type=config["zone"]
            )
            self._buildings[building.building_id] = building
        
        sources_config = [
            {
                "id": "road_renmin_street",
                "type": SoundSourceType.TRAFFIC.value,
                "position": (43.8700, 125.3300, 0.5),
                "db": 75.0,
                "spectrum": {"low": 0.7, "mid": 0.25, "high": 0.05}
            },
            {
                "id": "road_anan_street",
                "type": SoundSourceType.TRAFFIC.value,
                "position": (43.8800, 125.3150, 0.5),
                "db": 80.0,
                "spectrum": {"low": 0.75, "mid": 0.2, "high": 0.05}
            },
            {
                "id": "industrial_auto",
                "type": SoundSourceType.INDUSTRY.value,
                "position": (43.8600, 125.3000, 5.0),
                "db": 70.0,
                "spectrum": {"low": 0.5, "mid": 0.35, "high": 0.15}
            },
        ]
        
        for config in sources_config:
            pos = config["position"]
            source = SoundSource(
                source_id=config["id"],
                source_type=config["type"],
                position=Point3D(pos[0], pos[1], pos[2]),
                db_level=config["db"],
                frequency_spectrum=config["spectrum"]
            )
            self._sound_sources[source.source_id] = source
        
        mics_config = [
            {"id": "mic_renmin_1", "position": (43.8705, 125.3305, 3.0)},
            {"id": "mic_train_1", "position": (43.8805, 125.3105, 3.0)},
            {"id": "mic_auto_1", "position": (43.8605, 125.3005, 3.0)},
            {"id": "mic_jingyue_1", "position": (43.9005, 125.3505, 3.0)},
            {"id": "mic_nanhu_1", "position": (43.8555, 125.3205, 3.0)},
        ]
        
        for config in mics_config:
            pos = config["position"]
            mic = MicrophoneNode(
                node_id=config["id"],
                position=Point3D(pos[0], pos[1], pos[2])
            )
            self._microphone_nodes[mic.node_id] = mic
        
        self.logger.info(
            f"Initialized Changchun model: "
            f"{len(self._buildings)} buildings, "
            f"{len(self._sound_sources)} sound sources, "
            f"{len(self._microphone_nodes)} microphones"
        )
    
    def get_building(self, building_id: str) -> Optional[Building]:
        return self._buildings.get(building_id)
    
    def get_all_buildings(self) -> List[Building]:
        return list(self._buildings.values())
    
    def get_sound_source(self, source_id: str) -> Optional[SoundSource]:
        return self._sound_sources.get(source_id)
    
    def get_all_sound_sources(self) -> List[SoundSource]:
        return list(self._sound_sources.values())
    
    def update_sound_source_level(self, source_id: str, new_db: float) -> bool:
        if source_id not in self._sound_sources:
            return False
        
        self._sound_sources[source_id].db_level = new_db
        return True
    
    def get_microphone(self, node_id: str) -> Optional[MicrophoneNode]:
        return self._microphone_nodes.get(node_id)
    
    def get_all_microphones(self) -> List[MicrophoneNode]:
        return list(self._microphone_nodes.values())
    
    def update_microphone_measurement(
        self,
        node_id: str,
        measured_db: float
    ) -> bool:
        if node_id not in self._microphone_nodes:
            return False
        
        mic = self._microphone_nodes[node_id]
        mic.measured_db = measured_db
        mic.last_updated = datetime.now()
        return True
    
    def get_buildings_in_bounds(
        self,
        min_point: Point3D,
        max_point: Point3D
    ) -> List[Building]:
        in_bounds = []
        
        for building in self._buildings.values():
            pos = building.position
            if (min_point.x <= pos.x <= max_point.x and
                min_point.y <= pos.y <= max_point.y):
                in_bounds.append(building)
        
        return in_bounds


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class AcousticDigitalTwin:
    def __init__(self):
        self.logger = get_logger("acoustic_digital_twin")
        
        self._city_model = ChangchunCityModel()
        
        self._sound_level_grids: Dict[str, SoundLevelGrid] = {}
        self._frequency_maps: Dict[str, FrequencyEnergyMap] = {}
        self._simulations: Dict[str, InterventionSimulation] = {}
        
        self._propagation_model = SoundPropagationModel()
        
        self.logger.info("AcousticDigitalTwin initialized with Changchun city model")
    
    def calculate_sound_level_at_point(
        self,
        receiver_position: Point3D,
        sources: Optional[List[SoundSource]] = None,
        buildings: Optional[List[Building]] = None
    ) -> Tuple[float, Dict[str, float]]:
        trace_key = performance_logger.start("calculate_sound_level")
        
        try:
            if sources is None:
                sources = self._city_model.get_all_sound_sources()
            
            if buildings is None:
                buildings = self._city_model.get_all_buildings()
            
            total_db = 0.0
            contributions: Dict[str, float] = {}
            band_contributions = {"low": 0.0, "mid": 0.0, "high": 0.0}
            
            for source in sources:
                if not source.active:
                    continue
                
                distance = source.position.distance_to(receiver_position)
                
                obstruction_loss = self._propagation_model.calculate_obstruction_loss(
                    source.position,
                    receiver_position,
                    buildings
                )
                
                distance_attenuation = self._propagation_model.calculate_distance_attenuation(
                    distance,
                    source.db_level
                )
                
                total_attenuation = distance_attenuation + obstruction_loss
                received_db = source.db_level - total_attenuation
                received_db = max(0.0, received_db)
                
                for band, ratio in source.frequency_spectrum.items():
                    band_db = received_db + 10 * math.log10(ratio + 1e-10)
                    band_linear = 10 ** (band_db / 10)
                    band_contributions[band] += band_linear
                
                linear_pressure = 10 ** (received_db / 10)
                total_db += linear_pressure
                
                contributions[source.source_id] = received_db
            
            if total_db > 0:
                total_db = 10 * math.log10(total_db)
            else:
                total_db = 0.0
            
            for band in band_contributions:
                if band_contributions[band] > 0:
                    band_contributions[band] = 10 * math.log10(band_contributions[band])
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "total_db": total_db,
                    "sources_count": len(sources)
                }
            )
            
            return total_db, band_contributions
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to calculate sound level: {str(e)}")
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Failed to calculate sound level: {str(e)}",
                cause=e
            )
    
    def generate_sound_level_grid(
        self,
        grid_id: str,
        min_point: Point3D,
        max_point: Point3D,
        resolution: float = 10.0,
        z_height: float = 1.5
    ) -> SoundLevelGrid:
        trace_key = performance_logger.start("generate_sound_grid")
        
        try:
            self.logger.info(
                f"Generating sound level grid: {grid_id}, "
                f"bounds: [{min_point.to_tuple()}, {max_point.to_tuple()}], "
                f"resolution: {resolution}m"
            )
            
            x_steps = int((max_point.x - min_point.x) / resolution) + 1
            y_steps = int((max_point.y - min_point.y) / resolution) + 1
            
            grid_data = np.zeros((y_steps, x_steps))
            frequency_maps = {
                "low": np.zeros((y_steps, x_steps)),
                "mid": np.zeros((y_steps, x_steps)),
                "high": np.zeros((y_steps, x_steps))
            }
            
            sources = self._city_model.get_all_sound_sources()
            buildings = self._city_model.get_all_buildings()
            
            for i in range(y_steps):
                for j in range(x_steps):
                    x = min_point.x + j * resolution
                    y = min_point.y + i * resolution
                    
                    receiver = Point3D(x, y, z_height)
                    db_level, band_contrib = self.calculate_sound_level_at_point(
                        receiver, sources, buildings
                    )
                    
                    grid_data[i, j] = db_level
                    
                    for band, value in band_contrib.items():
                        frequency_maps[band][i, j] = value
            
            grid = SoundLevelGrid(
                grid_id=grid_id,
                bounds=(min_point, max_point),
                resolution=resolution,
                data_2d=grid_data
            )
            
            self._sound_level_grids[grid_id] = grid
            
            freq_map = FrequencyEnergyMap(
                map_id=f"freq_{grid_id}",
                low_energy_grid=frequency_maps["low"],
                mid_energy_grid=frequency_maps["mid"],
                high_energy_grid=frequency_maps["high"]
            )
            self._frequency_maps[freq_map.map_id] = freq_map
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "grid_shape": list(grid_data.shape),
                    "avg_db": float(np.mean(grid_data))
                }
            )
            
            self.logger.info(
                f"Sound level grid generated: {grid_id}, "
                f"shape: {grid_data.shape}, "
                f"avg dB: {np.mean(grid_data):.1f}, "
                f"max dB: {np.max(grid_data):.1f}"
            )
            
            return grid
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to generate sound grid: {str(e)}")
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Failed to generate sound grid: {str(e)}",
                cause=e
            )
    
    def get_sound_level_grid(self, grid_id: str) -> Optional[SoundLevelGrid]:
        return self._sound_level_grids.get(grid_id)
    
    def get_frequency_energy_map(self, map_id: str) -> Optional[FrequencyEnergyMap]:
        return self._frequency_maps.get(map_id)
    
    def simulate_intervention(
        self,
        simulation: InterventionSimulation
    ) -> InterventionSimulation:
        trace_key = performance_logger.start("simulate_intervention")
        
        try:
            simulation.status = SimulationStatus.RUNNING.value
            
            self.logger.info(
                f"Starting intervention simulation: {simulation.name} "
                f"(type: {simulation.intervention_type})"
            )
            
            min_point = Point3D(43.85, 125.29, 0)
            max_point = Point3D(43.91, 125.36, 50)
            
            baseline_grid = self.generate_sound_level_grid(
                f"baseline_{simulation.simulation_id}",
                min_point, max_point
            )
            
            baseline_noise = float(np.mean(baseline_grid.data_2d))
            simulation.baseline_noise = baseline_noise
            
            if simulation.intervention_type == "green_wave":
                db_reduction = self._simulate_green_wave(simulation)
            elif simulation.intervention_type == "sound_barrier":
                db_reduction = self._simulate_sound_barrier(simulation)
            elif simulation.intervention_type == "traffic_diversion":
                db_reduction = self._simulate_traffic_diversion(simulation)
            elif simulation.intervention_type == "vegetation":
                db_reduction = self._simulate_vegetation(simulation)
            else:
                db_reduction = self._simulate_generic(simulation)
            
            simulation.estimated_db_reduction = db_reduction
            simulation.predicted_noise = baseline_noise - db_reduction
            
            noisy_area = np.sum(baseline_grid.data_2d > 65)
            total_area = baseline_grid.data_2d.size
            simulation.affected_area_percent = float(noisy_area / total_area * 100)
            
            simulation.results = {
                "baseline_mean_db": baseline_noise,
                "predicted_mean_db": simulation.predicted_noise,
                "reduction_percent": (db_reduction / (baseline_noise + 1e-10)) * 100,
                "hotspot_reduction": self._calculate_hotspot_reduction(
                    baseline_grid, db_reduction
                )
            }
            
            simulation.status = SimulationStatus.COMPLETED.value
            self._simulations[simulation.simulation_id] = simulation
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "intervention_type": simulation.intervention_type,
                    "db_reduction": db_reduction
                }
            )
            
            self.logger.info(
                f"Intervention simulation completed: {simulation.name}. "
                f"Estimated reduction: {db_reduction:.1f} dB "
                f"({simulation.estimated_db_reduction / (baseline_noise + 1e-10) * 100:.1f}%)"
            )
            
            return simulation
            
        except Exception as e:
            simulation.status = SimulationStatus.FAILED.value
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Intervention simulation failed: {str(e)}")
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Intervention simulation failed: {str(e)}",
                cause=e
            )
    
    def _simulate_green_wave(self, simulation: InterventionSimulation) -> float:
        params = simulation.parameters
        
        cycle_reduction = params.get("cycle_reduction", 5.0)
        queue_reduction = params.get("queue_reduction", 15.0)
        
        db_reduction = min(6.0, cycle_reduction * 0.3 + queue_reduction * 0.15)
        
        peak_hour_factor = 1.5 if params.get("is_peak_hour", False) else 1.0
        db_reduction *= peak_hour_factor
        
        return min(8.0, db_reduction)
    
    def _simulate_sound_barrier(self, simulation: InterventionSimulation) -> float:
        params = simulation.parameters
        
        barrier_height = params.get("height", 3.0)
        barrier_length = params.get("length", 100.0)
        barrier_material = params.get("material", "concrete")
        
        absorption_coeff = {
            "concrete": 0.05,
            "wood": 0.3,
            "vegetation": 0.6,
            "metal": 0.1
        }.get(barrier_material, 0.1)
        
        db_reduction = min(15.0, barrier_height * 3.0 + absorption_coeff * 10.0)
        
        return db_reduction
    
    def _simulate_traffic_diversion(self, simulation: InterventionSimulation) -> float:
        params = simulation.parameters
        
        diversion_percent = params.get("diversion_percent", 30.0)
        
        db_reduction = min(8.0, diversion_percent * 0.15)
        
        return db_reduction
    
    def _simulate_vegetation(self, simulation: InterventionSimulation) -> float:
        params = simulation.parameters
        
        vegetation_width = params.get("width", 5.0)
        vegetation_type = params.get("type", "trees")
        
        attenuation_per_meter = {
            "trees": 0.5,
            "bushes": 0.3,
            "mixed": 0.4,
            "hedge": 0.6
        }.get(vegetation_type, 0.4)
        
        db_reduction = min(10.0, vegetation_width * attenuation_per_meter)
        
        return db_reduction
    
    def _simulate_generic(self, simulation: InterventionSimulation) -> float:
        return simulation.parameters.get("estimated_reduction", 3.0)
    
    def _calculate_hotspot_reduction(
        self,
        grid: SoundLevelGrid,
        db_reduction: float
    ) -> Dict[str, Any]:
        data = grid.data_2d
        
        hotspots_65 = np.sum(data > 65)
        hotspots_70 = np.sum(data > 70)
        hotspots_75 = np.sum(data > 75)
        
        reduced_data = data - db_reduction
        
        reduced_hotspots_65 = np.sum(reduced_data > 65)
        reduced_hotspots_70 = np.sum(reduced_data > 70)
        reduced_hotspots_75 = np.sum(reduced_data > 75)
        
        total_cells = data.size
        
        return {
            "baseline": {
                "above_65db": int(hotspots_65),
                "above_65db_percent": float(hotspots_65 / total_cells * 100),
                "above_70db": int(hotspots_70),
                "above_70db_percent": float(hotspots_70 / total_cells * 100),
                "above_75db": int(hotspots_75),
                "above_75db_percent": float(hotspots_75 / total_cells * 100)
            },
            "predicted": {
                "above_65db": int(reduced_hotspots_65),
                "above_65db_percent": float(reduced_hotspots_65 / total_cells * 100),
                "above_70db": int(reduced_hotspots_70),
                "above_70db_percent": float(reduced_hotspots_70 / total_cells * 100),
                "above_75db": int(reduced_hotspots_75),
                "above_75db_percent": float(reduced_hotspots_75 / total_cells * 100)
            },
            "reduction": {
                "above_65db": int(hotspots_65 - reduced_hotspots_65),
                "above_70db": int(hotspots_70 - reduced_hotspots_70),
                "above_75db": int(hotspots_75 - reduced_hotspots_75)
            }
        }
    
    def get_simulation(self, simulation_id: str) -> Optional[InterventionSimulation]:
        return self._simulations.get(simulation_id)
    
    def get_all_simulations(self) -> List[InterventionSimulation]:
        return list(self._simulations.values())
    
    def get_city_model(self) -> ChangchunCityModel:
        return self._city_model
    
    def get_visualization_data(
        self,
        grid_id: str,
        include_frequency: bool = False
    ) -> Dict[str, Any]:
        grid = self._sound_level_grids.get(grid_id)
        if grid is None:
            return {"error": "Grid not found"}
        
        data = grid.data_2d
        
        if data.size == 0:
            return {"error": "Grid has no data"}
        
        viz_data = {
            "grid_id": grid_id,
            "bounds": (
                [grid.bounds[0].x, grid.bounds[0].y, grid.bounds[0].z],
                [grid.bounds[1].x, grid.bounds[1].y, grid.bounds[1].z]
            ),
            "resolution": grid.resolution,
            "shape": list(data.shape),
            "statistics": {
                "min": float(np.min(data)),
                "max": float(np.max(data)),
                "mean": float(np.mean(data)),
                "median": float(np.median(data)),
                "std": float(np.std(data))
            },
            "hotspots": {
                "above_65db": int(np.sum(data > 65)),
                "above_70db": int(np.sum(data > 70)),
                "above_75db": int(np.sum(data > 75)),
                "above_80db": int(np.sum(data > 80))
            },
            "grid_data": data.tolist()
        }
        
        if include_frequency:
            freq_map_id = f"freq_{grid_id}"
            freq_map = self._frequency_maps.get(freq_map_id)
            
            if freq_map and freq_map.low_energy_grid.size > 0:
                viz_data["frequency_bands"] = {
                    "low": {
                        "band": list(freq_map.low_band),
                        "min": float(np.min(freq_map.low_energy_grid)),
                        "max": float(np.max(freq_map.low_energy_grid)),
                        "mean": float(np.mean(freq_map.low_energy_grid))
                    },
                    "mid": {
                        "band": list(freq_map.mid_band),
                        "min": float(np.min(freq_map.mid_energy_grid)),
                        "max": float(np.max(freq_map.mid_energy_grid)),
                        "mean": float(np.mean(freq_map.mid_energy_grid))
                    },
                    "high": {
                        "band": list(freq_map.high_band),
                        "min": float(np.min(freq_map.high_energy_grid)),
                        "max": float(np.max(freq_map.high_energy_grid)),
                        "mean": float(np.mean(freq_map.high_energy_grid))
                    }
                }
        
        return viz_data
    
    def update_city_from_sensors(
        self,
        sensor_measurements: Dict[str, float]
    ) -> Dict[str, Any]:
        updates = []
        
        for node_id, db_level in sensor_measurements.items():
            if self._city_model.update_microphone_measurement(node_id, db_level):
                updates.append({
                    "node_id": node_id,
                    "db_level": db_level
                })
        
        self.logger.info(f"Updated {len(updates)} microphone measurements from sensors")
        
        return {
            "updated_count": len(updates),
            "updates": updates
        }


class SoundPropagationModel:
    def __init__(self):
        self.logger = get_logger("sound_propagation")
        
        self._air_absorption_coeff = {
            "low": 0.001,
            "mid": 0.005,
            "high": 0.02
        }
        
        self._ground_effect_factor = 0.9
    
    def calculate_distance_attenuation(
        self,
        distance: float,
        source_db: float = 0.0
    ) -> float:
        if distance < 0.1:
            return 0.0
        
        spherical_attenuation = 20 * math.log10(distance / 1.0 + 1e-10)
        
        air_absorption = distance * self._air_absorption_coeff["mid"]
        
        total_attenuation = spherical_attenuation + air_absorption
        
        return total_attenuation
    
    def calculate_obstruction_loss(
        self,
        source_pos: Point3D,
        receiver_pos: Point3D,
        buildings: List[Building]
    ) -> float:
        total_loss = 0.0
        
        for building in buildings:
            if self._check_line_of_sight_obstruction(source_pos, receiver_pos, building):
                building_height = building.dimensions[2]
                obstruction_loss = min(10.0, building_height * 0.3 + 5.0)
                total_loss += obstruction_loss
        
        return total_loss
    
    def _check_line_of_sight_obstruction(
        self,
        source: Point3D,
        receiver: Point3D,
        building: Building
    ) -> bool:
        b_pos = building.position
        b_dims = building.dimensions
        
        b_min_x = b_pos.x - b_dims[0] / 2
        b_max_x = b_pos.x + b_dims[0] / 2
        b_min_y = b_pos.y - b_dims[1] / 2
        b_max_y = b_pos.y + b_dims[1] / 2
        
        steps = 10
        for i in range(1, steps):
            t = i / steps
            x = source.x + (receiver.x - source.x) * t
            y = source.y + (receiver.y - source.y) * t
            
            if (b_min_x <= x <= b_max_x and
                b_min_y <= y <= b_max_y):
                return True
        
        return False
    
    def calculate_ground_reflection(
        self,
        distance: float,
        source_height: float,
        receiver_height: float
    ) -> float:
        if source_height <= 0 or receiver_height <= 0:
            return 0.0
        
        direct_path = math.sqrt(distance ** 2 + (receiver_height - source_height) ** 2)
        reflected_path = math.sqrt(distance ** 2 + (receiver_height + source_height) ** 2)
        
        path_diff = reflected_path - direct_path
        
        if path_diff <= 0:
            return 0.0
        
        freq = 1000.0
        lambda_val = 343.0 / freq
        phase_diff = 2 * math.pi * path_diff / lambda_val
        
        reflection_coeff = -0.9
        
        direct_pressure = 1.0 / direct_path
        reflected_pressure = reflection_coeff / reflected_path * math.cos(phase_diff)
        
        total_pressure = abs(direct_pressure + reflected_pressure)
        reference_pressure = direct_pressure
        
        if reference_pressure <= 0:
            return 0.0
        
        interference_db = 10 * math.log10(total_pressure / reference_pressure + 1e-10)
        
        return interference_db


def get_acoustic_digital_twin() -> AcousticDigitalTwin:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(AcousticDigitalTwin)
