"""
长春市CIM城市信息模型 - 网格化建筑表面材质吸声系数模型
支持红旗街商圈、南湖公园等复杂声场环境的精准模拟
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import math
import json

from src.core.settings import get_settings
from src.core.errors import DataException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


class SurfaceMaterial(Enum):
    CONCRETE = "concrete"
    GLASS = "glass"
    BRICK = "brick"
    METAL = "metal"
    WOOD = "wood"
    PLASTER = "plaster"
    ACOUSTIC_PANEL = "acoustic_panel"
    CURTAIN_WALL = "curtain_wall"
    TILE = "tile"
    GREEN_WALL = "green_wall"
    ROOFING = "roofing"
    WINDOW = "window"
    ASPHALT = "asphalt"
    GRASS = "grass"
    DIRT = "dirt"
    GRAVEL = "gravel"
    SNOW = "snow"
    ICE = "ice"


class BuildingType(Enum):
    COMMERCIAL = "commercial"
    RESIDENTIAL = "residential"
    INDUSTRIAL = "industrial"
    PUBLIC = "public"
    SHOPPING_MALL = "shopping_mall"
    OFFICE = "office"
    HOSPITAL = "hospital"
    SCHOOL = "school"
    PARK = "park"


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


@dataclass
class SurfaceGridCell:
    grid_id: str
    
    center_point: Tuple[float, float, float]
    normal_vector: Tuple[float, float, float]
    
    area: float
    
    material: SurfaceMaterial
    
    is_occluded: bool = False
    
    absorption_coefficients: Dict[float, float] = field(default_factory=dict)
    reflection_coefficients: Dict[float, float] = field(default_factory=dict)
    
    wetness_level: SurfaceWetnessLevel = SurfaceWetnessLevel.DRY
    wetness_factor: float = 0.0
    
    snow_cover_status: SnowCoverStatus = SnowCoverStatus.NONE
    snow_depth_cm: float = 0.0
    
    is_under_water: bool = False
    water_depth_mm: float = 0.0
    
    wetness_adjusted: Dict[float, WetnessAdjustedCoefficients] = field(default_factory=dict)
    
    effective_absorption_coefficients: Dict[float, float] = field(default_factory=dict)
    effective_reflection_coefficients: Dict[float, float] = field(default_factory=dict)
    
    is_spring_melting: bool = False
    melting_rate_cm_hour: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "grid_id": self.grid_id,
            "center_point": list(self.center_point),
            "normal_vector": list(self.normal_vector),
            "area": self.area,
            "material": self.material.value,
            "is_occluded": self.is_occluded,
            "absorption_coefficients": self.absorption_coefficients,
            "reflection_coefficients": self.reflection_coefficients,
            "wetness_level": self.wetness_level.value,
            "wetness_factor": self.wetness_factor,
            "snow_cover_status": self.snow_cover_status.value,
            "snow_depth_cm": self.snow_depth_cm,
            "is_under_water": self.is_under_water,
            "water_depth_mm": self.water_depth_mm,
            "effective_absorption_coefficients": self.effective_absorption_coefficients,
            "effective_reflection_coefficients": self.effective_reflection_coefficients,
            "is_spring_melting": self.is_spring_melting,
            "melting_rate_cm_hour": self.melting_rate_cm_hour
        }


@dataclass
class BuildingSurface:
    surface_id: str
    
    surface_type: str
    
    vertices: List[Tuple[float, float, float]] = field(default_factory=list)
    normal_vector: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    
    area: float = 0.0
    
    material: SurfaceMaterial = SurfaceMaterial.CONCRETE
    
    grid_cells: List[SurfaceGridCell] = field(default_factory=list)
    
    absorption_coefficients: Dict[float, float] = field(default_factory=dict)
    reflection_coefficients: Dict[float, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "surface_id": self.surface_id,
            "surface_type": self.surface_type,
            "vertices_count": len(self.vertices),
            "normal_vector": list(self.normal_vector),
            "area": self.area,
            "material": self.material.value,
            "grid_cells_count": len(self.grid_cells)
        }


@dataclass
class CIMBuilding:
    building_id: str
    name: str
    
    building_type: BuildingType
    
    base_point: Tuple[float, float, float]
    
    height: float = 0.0
    width: float = 0.0
    depth: float = 0.0
    
    vertices: List[Tuple[float, float, float]] = field(default_factory=list)
    
    surfaces: List[BuildingSurface] = field(default_factory=list)
    
    num_floors: int = 1
    
    address: str = ""
    
    grid_resolution: float = 1.0
    
    is_acoustically_active: bool = True
    
    sound_source_power: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "building_id": self.building_id,
            "name": self.name,
            "building_type": self.building_type.value,
            "base_point": list(self.base_point),
            "height": self.height,
            "width": self.width,
            "depth": self.depth,
            "vertices_count": len(self.vertices),
            "surfaces_count": len(self.surfaces),
            "num_floors": self.num_floors,
            "address": self.address,
            "grid_resolution": self.grid_resolution,
            "is_acoustically_active": self.is_acoustically_active,
            "sound_source_power": self.sound_source_power
        }


@dataclass
class AcousticInteractionResult:
    interaction_id: str
    
    building_id: str
    surface_id: str
    grid_cell_id: Optional[str] = None
    
    interaction_type: str
    
    incident_point: Tuple[float, float, float]
    incident_direction: Tuple[float, float, float]
    
    reflection_point: Optional[Tuple[float, float, float]] = None
    reflection_direction: Optional[Tuple[float, float, float]] = None
    
    transmission_loss: float = 0.0
    absorption_loss: float = 0.0
    total_loss: float = 0.0
    
    diffraction_angle: Optional[float] = None
    diffraction_loss: Optional[float] = None
    
    frequency_response: Dict[float, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "interaction_id": self.interaction_id,
            "building_id": self.building_id,
            "surface_id": self.surface_id,
            "grid_cell_id": self.grid_cell_id,
            "interaction_type": self.interaction_type,
            "incident_point": list(self.incident_point),
            "incident_direction": list(self.incident_direction),
            "reflection_point": list(self.reflection_point) if self.reflection_point else None,
            "reflection_direction": list(self.reflection_direction) if self.reflection_direction else None,
            "transmission_loss": self.transmission_loss,
            "absorption_loss": self.absorption_loss,
            "total_loss": self.total_loss,
            "diffraction_angle": self.diffraction_angle,
            "diffraction_loss": self.diffraction_loss
        }


MATERIAL_ABSORPTION_COEFFICIENTS: Dict[SurfaceMaterial, Dict[float, float]] = {
    SurfaceMaterial.CONCRETE: {
        63: 0.02,
        125: 0.03,
        250: 0.03,
        500: 0.05,
        1000: 0.05,
        2000: 0.05,
        4000: 0.07,
        8000: 0.08,
    },
    SurfaceMaterial.GLASS: {
        63: 0.08,
        125: 0.06,
        250: 0.04,
        500: 0.03,
        1000: 0.02,
        2000: 0.02,
        4000: 0.03,
        8000: 0.04,
    },
    SurfaceMaterial.BRICK: {
        63: 0.02,
        125: 0.02,
        250: 0.03,
        500: 0.04,
        1000: 0.05,
        2000: 0.05,
        4000: 0.05,
        8000: 0.06,
    },
    SurfaceMaterial.METAL: {
        63: 0.05,
        125: 0.04,
        250: 0.03,
        500: 0.03,
        1000: 0.02,
        2000: 0.02,
        4000: 0.03,
        8000: 0.04,
    },
    SurfaceMaterial.WOOD: {
        63: 0.15,
        125: 0.12,
        250: 0.10,
        500: 0.08,
        1000: 0.06,
        2000: 0.06,
        4000: 0.07,
        8000: 0.08,
    },
    SurfaceMaterial.PLASTER: {
        63: 0.05,
        125: 0.04,
        250: 0.03,
        500: 0.03,
        1000: 0.03,
        2000: 0.03,
        4000: 0.04,
        8000: 0.05,
    },
    SurfaceMaterial.ACOUSTIC_PANEL: {
        63: 0.20,
        125: 0.30,
        250: 0.50,
        500: 0.75,
        1000: 0.85,
        2000: 0.80,
        4000: 0.70,
        8000: 0.60,
    },
    SurfaceMaterial.CURTAIN_WALL: {
        63: 0.10,
        125: 0.08,
        250: 0.06,
        500: 0.05,
        1000: 0.04,
        2000: 0.04,
        4000: 0.05,
        8000: 0.06,
    },
    SurfaceMaterial.TILE: {
        63: 0.02,
        125: 0.02,
        250: 0.02,
        500: 0.03,
        1000: 0.03,
        2000: 0.04,
        4000: 0.04,
        8000: 0.05,
    },
    SurfaceMaterial.GREEN_WALL: {
        63: 0.10,
        125: 0.15,
        250: 0.25,
        500: 0.40,
        1000: 0.50,
        2000: 0.55,
        4000: 0.50,
        8000: 0.45,
    },
    SurfaceMaterial.ROOFING: {
        63: 0.05,
        125: 0.05,
        250: 0.06,
        500: 0.07,
        1000: 0.08,
        2000: 0.08,
        4000: 0.09,
        8000: 0.10,
    },
    SurfaceMaterial.WINDOW: {
        63: 0.10,
        125: 0.08,
        250: 0.06,
        500: 0.05,
        1000: 0.04,
        2000: 0.04,
        4000: 0.05,
        8000: 0.06,
    },
}


MATERIAL_REFLECTION_COEFFICIENTS: Dict[SurfaceMaterial, Dict[float, float]] = {}
for material, absorption in MATERIAL_ABSORPTION_COEFFICIENTS.items():
    MATERIAL_REFLECTION_COEFFICIENTS[material] = {
        freq: max(0.0, 1.0 - alpha)
        for freq, alpha in absorption.items()
    }


def get_absorption_coefficient(material: SurfaceMaterial, frequency: float) -> float:
    freq_table = MATERIAL_ABSORPTION_COEFFICIENTS.get(material, {})
    if not freq_table:
        return 0.05
    
    freqs = sorted(freq_table.keys())
    
    if frequency <= freqs[0]:
        return freq_table[freqs[0]]
    if frequency >= freqs[-1]:
        return freq_table[freqs[-1]]
    
    for i in range(len(freqs) - 1):
        if freqs[i] <= frequency <= freqs[i + 1]:
            t = (frequency - freqs[i]) / (freqs[i + 1] - freqs[i])
            return freq_table[freqs[i]] * (1 - t) + freq_table[freqs[i + 1]] * t
    
    return 0.05


def get_reflection_coefficient(material: SurfaceMaterial, frequency: float) -> float:
    alpha = get_absorption_coefficient(material, frequency)
    return max(0.0, 1.0 - alpha)


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class ChangchunCIMModel:
    def __init__(self):
        self.logger = get_logger("changchun_cim_model")
        
        self.settings = get_settings()
        
        self._buildings: Dict[str, CIMBuilding] = {}
        
        self._area_models: Dict[str, Dict[str, Any]] = {}
        
        self._initialize_changchun_areas()
        self._initialize_preset_buildings()
        
        self.logger.info("ChangchunCIMModel initialized")
    
    def _initialize_changchun_areas(self):
        self._area_models = {
            "hongqi_street": {
                "name": "红旗街商圈",
                "description": "长春市核心商业区域，大型商业综合体密集，人流车流交织，声场环境复杂",
                "center_point": (43.8550, 125.2800, 0.0),
                "radius": 500.0,
                "typical_building_types": [
                    BuildingType.SHOPPING_MALL,
                    BuildingType.OFFICE,
                    BuildingType.COMMERCIAL
                ],
                "acoustic_features": {
                    "reflection_dominant": True,
                    "multiple_reflections": True,
                    "typical_surfaces": [
                        SurfaceMaterial.GLASS,
                        SurfaceMaterial.CONCRETE,
                        SurfaceMaterial.METAL
                    ]
                },
                "noise_sources": {
                    "traffic": {"weight": 0.4, "typical_db": 78.0},
                    "commercial": {"weight": 0.3, "typical_db": 72.0},
                    "crowd": {"weight": 0.2, "typical_db": 68.0},
                    "mechanical": {"weight": 0.1, "typical_db": 65.0}
                }
            },
            "nanhu_park": {
                "name": "南湖公园周边",
                "description": "长春市大型城市公园，周边有居民区、医院、学校，既有自然声场又有城市噪音",
                "center_point": (43.8400, 125.3000, 0.0),
                "radius": 800.0,
                "typical_building_types": [
                    BuildingType.RESIDENTIAL,
                    BuildingType.HOSPITAL,
                    BuildingType.SCHOOL,
                    BuildingType.PARK
                ],
                "acoustic_features": {
                    "reflection_dominant": False,
                    "absorption_dominant": True,
                    "natural_soundscape": True,
                    "typical_surfaces": [
                        SurfaceMaterial.BRICK,
                        SurfaceMaterial.CONCRETE,
                        SurfaceMaterial.GREEN_WALL
                    ]
                },
                "noise_sources": {
                    "traffic": {"weight": 0.3, "typical_db": 70.0},
                    "nature": {"weight": 0.3, "typical_db": 50.0},
                    "residential": {"weight": 0.2, "typical_db": 55.0},
                    "recreation": {"weight": 0.2, "typical_db": 60.0}
                }
            },
            "renmin_square": {
                "name": "人民广场区域",
                "description": "长春市政治文化中心，交通枢纽，大型路口密集，交通噪音为主",
                "center_point": (43.8700, 125.3300, 0.0),
                "radius": 600.0,
                "typical_building_types": [
                    BuildingType.PUBLIC,
                    BuildingType.OFFICE,
                    BuildingType.COMMERCIAL
                ],
                "acoustic_features": {
                    "reflection_dominant": True,
                    "traffic_noise_dominant": True,
                    "typical_surfaces": [
                        SurfaceMaterial.CONCRETE,
                        SurfaceMaterial.GLASS,
                        SurfaceMaterial.STONE
                    ]
                },
                "noise_sources": {
                    "traffic": {"weight": 0.6, "typical_db": 82.0},
                    "bus": {"weight": 0.2, "typical_db": 78.0},
                    "commercial": {"weight": 0.15, "typical_db": 68.0},
                    "mechanical": {"weight": 0.05, "typical_db": 62.0}
                }
            },
            "jingyue": {
                "name": "净月开发区",
                "description": "长春市国家级开发区，教育科研、高档住宅、商业混合区域",
                "center_point": (43.8200, 125.4300, 0.0),
                "radius": 1000.0,
                "typical_building_types": [
                    BuildingType.SCHOOL,
                    BuildingType.RESIDENTIAL,
                    BuildingType.OFFICE
                ],
                "acoustic_features": {
                    "mixed_environment": True,
                    "lower_noise_level": True,
                    "typical_surfaces": [
                        SurfaceMaterial.CONCRETE,
                        SurfaceMaterial.BRICK,
                        SurfaceMaterial.GREEN_WALL
                    ]
                },
                "noise_sources": {
                    "traffic": {"weight": 0.35, "typical_db": 70.0},
                    "commercial": {"weight": 0.25, "typical_db": 65.0},
                    "education": {"weight": 0.2, "typical_db": 55.0},
                    "residential": {"weight": 0.2, "typical_db": 50.0}
                }
            },
            "auto_factory": {
                "name": "汽车厂区",
                "description": "中国第一汽车集团所在地，工业、交通、居住混合区域",
                "center_point": (43.8600, 125.2400, 0.0),
                "radius": 1200.0,
                "typical_building_types": [
                    BuildingType.INDUSTRIAL,
                    BuildingType.RESIDENTIAL,
                    BuildingType.COMMERCIAL
                ],
                "acoustic_features": {
                    "industrial_noise": True,
                    "heavy_traffic": True,
                    "typical_surfaces": [
                        SurfaceMaterial.METAL,
                        SurfaceMaterial.CONCRETE,
                        SurfaceMaterial.BRICK
                    ]
                },
                "noise_sources": {
                    "industrial": {"weight": 0.3, "typical_db": 75.0},
                    "heavy_traffic": {"weight": 0.35, "typical_db": 80.0},
                    "traffic": {"weight": 0.2, "typical_db": 72.0},
                    "residential": {"weight": 0.15, "typical_db": 58.0}
                }
            }
        }
    
    def _initialize_preset_buildings(self):
        self._buildings = {}
        
        building_specs = [
            {
                "building_id": "hq_this_that",
                "name": "这有山商业综合体",
                "building_type": BuildingType.SHOPPING_MALL,
                "base_point": (43.8550, 125.2800, 0.0),
                "height": 30.0,
                "width": 80.0,
                "depth": 60.0,
                "num_floors": 8,
                "address": "红旗街商圈",
                "area_model": "hongqi_street"
            },
            {
                "building_id": "hq_ouya_chaopai",
                "name": "欧亚潮派",
                "building_type": BuildingType.SHOPPING_MALL,
                "base_point": (43.8540, 125.2810, 0.0),
                "height": 25.0,
                "width": 60.0,
                "depth": 50.0,
                "num_floors": 7,
                "address": "红旗街商圈",
                "area_model": "hongqi_street"
            },
            {
                "building_id": "hq_wanda_plaza",
                "name": "万达广场（红旗街店）",
                "building_type": BuildingType.SHOPPING_MALL,
                "base_point": (43.8560, 125.2790, 0.0),
                "height": 45.0,
                "width": 100.0,
                "depth": 80.0,
                "num_floors": 12,
                "address": "红旗街商圈",
                "area_model": "hongqi_street"
            },
            {
                "building_id": "hq_hospital",
                "name": "吉大一院",
                "building_type": BuildingType.HOSPITAL,
                "base_point": (43.8570, 125.2820, 0.0),
                "height": 80.0,
                "width": 120.0,
                "depth": 100.0,
                "num_floors": 25,
                "address": "新民大街",
                "area_model": "nanhu_park"
            },
            {
                "building_id": "nanhu_hotel",
                "name": "南湖宾馆",
                "building_type": BuildingType.RESIDENTIAL,
                "base_point": (43.8380, 125.3020, 0.0),
                "height": 20.0,
                "width": 100.0,
                "depth": 80.0,
                "num_floors": 6,
                "address": "南湖大路",
                "area_model": "nanhu_park"
            },
            {
                "building_id": "renmin_building_1",
                "name": "人民广场一号",
                "building_type": BuildingType.OFFICE,
                "base_point": (43.8700, 125.3300, 0.0),
                "height": 50.0,
                "width": 80.0,
                "depth": 60.0,
                "num_floors": 15,
                "address": "人民广场",
                "area_model": "renmin_square"
            },
            {
                "building_id": "train_station",
                "name": "长春站",
                "building_type": BuildingType.PUBLIC,
                "base_point": (43.9050, 125.3150, 0.0),
                "height": 30.0,
                "width": 200.0,
                "depth": 100.0,
                "num_floors": 8,
                "address": "长白路",
                "area_model": "renmin_square"
            },
            {
                "building_id": "faw_factory",
                "name": "一汽厂房",
                "building_type": BuildingType.INDUSTRIAL,
                "base_point": (43.8600, 125.2400, 0.0),
                "height": 25.0,
                "width": 300.0,
                "depth": 200.0,
                "num_floors": 3,
                "address": "东风大街",
                "area_model": "auto_factory"
            },
            {
                "building_id": "jingyue_campus",
                "name": "净月校区",
                "building_type": BuildingType.SCHOOL,
                "base_point": (43.8200, 125.4300, 0.0),
                "height": 35.0,
                "width": 150.0,
                "depth": 100.0,
                "num_floors": 10,
                "address": "净月大街",
                "area_model": "jingyue"
            }
        ]
        
        for spec in building_specs:
            building = CIMBuilding(
                building_id=spec["building_id"],
                name=spec["name"],
                building_type=spec["building_type"],
                base_point=spec["base_point"],
                height=spec["height"],
                width=spec["width"],
                depth=spec["depth"],
                num_floors=spec["num_floors"],
                address=spec["address"]
            )
            
            self._generate_building_vertices(building)
            self._generate_building_surfaces(building, spec.get("area_model"))
            self._grid_surfaces(building, grid_resolution=2.0)
            
            self._buildings[building.building_id] = building
        
        self.logger.info(f"Initialized {len(self._buildings)} CIM buildings for Changchun")
    
    def _generate_building_vertices(self, building: CIMBuilding):
        x, y, z = building.base_point
        w = building.width
        d = building.depth
        h = building.height
        
        building.vertices = [
            (x, y, z),
            (x + w, y, z),
            (x + w, y + d, z),
            (x, y + d, z),
            (x, y, z + h),
            (x + w, y, z + h),
            (x + w, y + d, z + h),
            (x, y + d, z + h),
        ]
    
    def _generate_building_surfaces(self, building: CIMBuilding, area_model: Optional[str] = None):
        area_info = self._area_models.get(area_model, {}) if area_model else {}
        acoustic_features = area_info.get("acoustic_features", {})
        default_surfaces = acoustic_features.get("typical_surfaces", [SurfaceMaterial.CONCRETE])
        
        x, y, z = building.base_point
        w = building.width
        d = building.depth
        h = building.height
        
        building.surfaces = []
        
        surface_specs = [
            {
                "surface_id": f"{building.building_id}_north",
                "surface_type": "north_wall",
                "vertices": [(x, y, z), (x + w, y, z), (x + w, y, z + h), (x, y, z + h)],
                "normal": (0.0, -1.0, 0.0)
            },
            {
                "surface_id": f"{building.building_id}_south",
                "surface_type": "south_wall",
                "vertices": [(x, y + d, z), (x + w, y + d, z), (x + w, y + d, z + h), (x, y + d, z + h)],
                "normal": (0.0, 1.0, 0.0)
            },
            {
                "surface_id": f"{building.building_id}_east",
                "surface_type": "east_wall",
                "vertices": [(x + w, y, z), (x + w, y + d, z), (x + w, y + d, z + h), (x + w, y, z + h)],
                "normal": (1.0, 0.0, 0.0)
            },
            {
                "surface_id": f"{building.building_id}_west",
                "surface_type": "west_wall",
                "vertices": [(x, y, z), (x, y + d, z), (x, y + d, z + h), (x, y, z + h)],
                "normal": (-1.0, 0.0, 0.0)
            },
            {
                "surface_id": f"{building.building_id}_roof",
                "surface_type": "roof",
                "vertices": [(x, y, z + h), (x + w, y, z + h), (x + w, y + d, z + h), (x, y + d, z + h)],
                "normal": (0.0, 0.0, 1.0)
            },
            {
                "surface_id": f"{building.building_id}_ground",
                "surface_type": "ground",
                "vertices": [(x, y, z), (x + w, y, z), (x + w, y + d, z), (x, y + d, z)],
                "normal": (0.0, 0.0, -1.0)
            }
        ]
        
        for spec in surface_specs:
            surface = BuildingSurface(
                surface_id=spec["surface_id"],
                surface_type=spec["surface_type"],
                vertices=spec["vertices"],
                normal_vector=spec["normal"]
            )
            
            if len(spec["vertices"]) >= 3:
                p1 = spec["vertices"][0]
                p2 = spec["vertices"][1]
                p3 = spec["vertices"][2]
                
                v1 = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])
                v2 = (p3[0] - p1[0], p3[1] - p1[1], p3[2] - p1[2])
                
                area = 0.5 * math.sqrt(
                    (v1[1] * v2[2] - v1[2] * v2[1]) ** 2 +
                    (v1[2] * v2[0] - v1[0] * v2[2]) ** 2 +
                    (v1[0] * v2[1] - v1[1] * v2[0]) ** 2
                ) * 2
                
                surface.area = area
            
            if spec["surface_type"] == "roof":
                surface.material = SurfaceMaterial.ROOFING
            elif spec["surface_type"] == "ground":
                surface.material = SurfaceMaterial.CONCRETE
            else:
                if building.building_type in [BuildingType.SHOPPING_MALL, BuildingType.OFFICE]:
                    surface.material = SurfaceMaterial.GLASS if default_surfaces and SurfaceMaterial.GLASS in default_surfaces else SurfaceMaterial.CURTAIN_WALL
                elif building.building_type in [BuildingType.HOSPITAL, BuildingType.SCHOOL]:
                    surface.material = SurfaceMaterial.CONCRETE
                elif building.building_type == BuildingType.INDUSTRIAL:
                    surface.material = SurfaceMaterial.METAL
                elif building.building_type == BuildingType.RESIDENTIAL:
                    surface.material = SurfaceMaterial.BRICK
                else:
                    surface.material = default_surfaces[0] if default_surfaces else SurfaceMaterial.CONCRETE
            
            surface.absorption_coefficients = MATERIAL_ABSORPTION_COEFFICIENTS.get(
                surface.material, {}
            ).copy()
            surface.reflection_coefficients = MATERIAL_REFLECTION_COEFFICIENTS.get(
                surface.material, {}
            ).copy()
            
            building.surfaces.append(surface)
    
    def _grid_surfaces(self, building: CIMBuilding, grid_resolution: float = 2.0):
        building.grid_resolution = grid_resolution
        
        for surface in building.surfaces:
            if len(surface.vertices) < 3:
                continue
            
            surface.grid_cells = []
            
            min_x = min(v[0] for v in surface.vertices)
            max_x = max(v[0] for v in surface.vertices)
            min_y = min(v[1] for v in surface.vertices)
            max_y = max(v[1] for v in surface.vertices)
            min_z = min(v[2] for v in surface.vertices)
            max_z = max(v[2] for v in surface.vertices)
            
            if abs(surface.normal_vector[0]) > 0.5:
                fixed_coord = 0
                range1 = (min_y, max_y)
                range2 = (min_z, max_z)
            elif abs(surface.normal_vector[1]) > 0.5:
                fixed_coord = 1
                range1 = (min_x, max_x)
                range2 = (min_z, max_z)
            else:
                fixed_coord = 2
                range1 = (min_x, max_x)
                range2 = (min_y, max_z)
            
            fixed_value = surface.vertices[0][fixed_coord]
            
            steps1 = int(max(1, (range1[1] - range1[0]) / grid_resolution))
            steps2 = int(max(1, (range2[1] - range2[0]) / grid_resolution))
            
            cell_area = grid_resolution * grid_resolution
            
            cell_index = 0
            for i in range(steps1):
                for j in range(steps2):
                    center1 = range1[0] + (i + 0.5) * grid_resolution
                    center2 = range2[0] + (j + 0.5) * grid_resolution
                    
                    if fixed_coord == 0:
                        center = (fixed_value, center1, center2)
                    elif fixed_coord == 1:
                        center = (center1, fixed_value, center2)
                    else:
                        center = (center1, center2, fixed_value)
                    
                    grid_cell = SurfaceGridCell(
                        grid_id=f"{surface.surface_id}_{cell_index}",
                        center_point=center,
                        normal_vector=surface.normal_vector,
                        area=cell_area,
                        material=surface.material
                    )
                    
                    grid_cell.absorption_coefficients = surface.absorption_coefficients.copy()
                    grid_cell.reflection_coefficients = surface.reflection_coefficients.copy()
                    
                    surface.grid_cells.append(grid_cell)
                    cell_index += 1
            
            if surface.area > 0 and len(surface.grid_cells) > 0:
                grid_cell_area = surface.grid_cells[0].area
                actual_coverage = len(surface.grid_cells) * grid_cell_area
                coverage_ratio = actual_coverage / surface.area if surface.area > 0 else 1.0
                
                self.logger.debug(
                    f"Gridded surface {surface.surface_id}: "
                    f"{len(surface.grid_cells)} cells, "
                    f"coverage_ratio={coverage_ratio:.2f}"
                )
    
    def get_building(self, building_id: str) -> Optional[CIMBuilding]:
        return self._buildings.get(building_id)
    
    def get_all_buildings(self) -> List[CIMBuilding]:
        return list(self._buildings.values())
    
    def get_buildings_in_area(
        self,
        center: Tuple[float, float, float],
        radius: float
    ) -> List[CIMBuilding]:
        result = []
        
        for building in self._buildings.values():
            dx = building.base_point[0] - center[0]
            dy = building.base_point[1] - center[1]
            distance = math.sqrt(dx * dx + dy * dy)
            
            if distance <= radius + max(building.width, building.depth) / 2:
                result.append(building)
        
        return result
    
    def get_area_info(self, area_id: str) -> Optional[Dict[str, Any]]:
        return self._area_models.get(area_id)
    
    def get_all_areas(self) -> List[str]:
        return list(self._area_models.keys())
    
    def calculate_reflection(
        self,
        incident_direction: Tuple[float, float, float],
        surface_normal: Tuple[float, float, float]
    ) -> Tuple[float, float, float]:
        dot_product = (
            incident_direction[0] * surface_normal[0] +
            incident_direction[1] * surface_normal[1] +
            incident_direction[2] * surface_normal[2]
        )
        
        reflected_direction = (
            incident_direction[0] - 2 * dot_product * surface_normal[0],
            incident_direction[1] - 2 * dot_product * surface_normal[1],
            incident_direction[2] - 2 * dot_product * surface_normal[2]
        )
        
        mag = math.sqrt(sum(d ** 2 for d in reflected_direction))
        if mag > 0:
            reflected_direction = tuple(d / mag for d in reflected_direction)
        
        return reflected_direction
    
    def calculate_diffraction_loss(
        self,
        source_pos: Tuple[float, float, float],
        receiver_pos: Tuple[float, float, float],
        obstacle_height: float,
        edge_position: Tuple[float, float, float]
    ) -> float:
        dx1 = edge_position[0] - source_pos[0]
        dy1 = edge_position[1] - source_pos[1]
        dz1 = edge_position[2] - source_pos[2]
        distance1 = math.sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1)
        
        dx2 = receiver_pos[0] - edge_position[0]
        dy2 = receiver_pos[1] - edge_position[1]
        dz2 = receiver_pos[2] - edge_position[2]
        distance2 = math.sqrt(dx2 * dx2 + dy2 * dy2 + dz2 * dz2)
        
        dx_total = receiver_pos[0] - source_pos[0]
        dy_total = receiver_pos[1] - source_pos[1]
        dz_total = receiver_pos[2] - source_pos[2]
        distance_total = math.sqrt(dx_total * dx_total + dy_total * dy_total + dz_total * dz_total)
        
        if distance_total < 0.1:
            return 0.0
        
        path_diff = distance1 + distance2 - distance_total
        
        C = 343.0
        freq = 1000.0
        wavelength = C / freq
        
        v = math.sqrt(2 * path_diff / wavelength)
        
        if v <= -1.0:
            loss = 0.0
        elif v <= 0:
            loss = 6.0 + 9.0 * v + 1.3 * v * v
        elif v <= 1:
            loss = 6.0 + 8.0 * v
        elif v <= 2.4:
            loss = 10.0 + 5.5 * v - 1.1 * v * v
        else:
            loss = 13.0 + 3.0 * v
        
        return max(0.0, loss)
    
    def get_acoustic_interaction(
        self,
        building_id: str,
        incident_point: Tuple[float, float, float],
        incident_direction: Tuple[float, float, float],
        frequency: float = 1000.0
    ) -> Optional[AcousticInteractionResult]:
        building = self._buildings.get(building_id)
        if not building:
            return None
        
        best_surface: Optional[BuildingSurface] = None
        best_grid_cell: Optional[SurfaceGridCell] = None
        min_distance = float('inf')
        
        for surface in building.surfaces:
            if not surface.grid_cells:
                continue
            
            for grid_cell in surface.grid_cells:
                dx = grid_cell.center_point[0] - incident_point[0]
                dy = grid_cell.center_point[1] - incident_point[1]
                dz = grid_cell.center_point[2] - incident_point[2]
                distance = math.sqrt(dx * dx + dy * dy + dz * dz)
                
                if distance < min_distance:
                    min_distance = distance
                    best_surface = surface
                    best_grid_cell = grid_cell
        
        if not best_surface:
            return None
        
        reflection_direction = self.calculate_reflection(
            incident_direction,
            best_surface.normal_vector
        )
        
        material = best_grid_cell.material if best_grid_cell else best_surface.material
        
        absorption = get_absorption_coefficient(material, frequency)
        reflection = get_reflection_coefficient(material, frequency)
        
        absorption_loss = -10.0 * math.log10(reflection) if reflection > 0 else 100.0
        transmission_loss = 5.0
        
        total_loss = absorption_loss + transmission_loss
        
        freq_response = {}
        for freq in [63, 125, 250, 500, 1000, 2000, 4000, 8000]:
            freq_absorption = get_absorption_coefficient(material, freq)
            freq_reflection = 1.0 - freq_absorption
            freq_response[freq] = -10.0 * math.log10(freq_reflection) if freq_reflection > 0 else 50.0
        
        return AcousticInteractionResult(
            interaction_id=f"interaction_{datetime.now().timestamp()}",
            building_id=building_id,
            surface_id=best_surface.surface_id,
            grid_cell_id=best_grid_cell.grid_id if best_grid_cell else None,
            interaction_type="reflection",
            incident_point=incident_point,
            incident_direction=incident_direction,
            reflection_point=best_grid_cell.center_point if best_grid_cell else best_surface.vertices[0],
            reflection_direction=reflection_direction,
            transmission_loss=transmission_loss,
            absorption_loss=absorption_loss,
            total_loss=total_loss,
            frequency_response=freq_response
        )
    
    def get_area_acoustic_profile(
        self,
        area_id: str
    ) -> Dict[str, Any]:
        area_info = self._area_models.get(area_id)
        if not area_info:
            return {}
        
        noise_sources = area_info.get("noise_sources", {})
        acoustic_features = area_info.get("acoustic_features", {})
        
        total_weight = sum(ns.get("weight", 0) for ns in noise_sources.values())
        avg_db = 0.0
        if total_weight > 0:
            weighted_sum = sum(
                ns.get("weight", 0) * ns.get("typical_db", 60.0)
                for ns in noise_sources.values()
            )
            avg_db = weighted_sum / total_weight
        
        typical_surfaces = acoustic_features.get("typical_surfaces", [])
        avg_absorption = 0.0
        if typical_surfaces:
            absorption_values = []
            for surface in typical_surfaces:
                coeff = MATERIAL_ABSORPTION_COEFFICIENTS.get(surface, {})
                if 1000.0 in coeff:
                    absorption_values.append(coeff[1000.0])
                elif 1000 in coeff:
                    absorption_values.append(coeff[1000])
            
            if absorption_values:
                avg_absorption = sum(absorption_values) / len(absorption_values)
        
        return {
            "area_id": area_id,
            "name": area_info.get("name", ""),
            "description": area_info.get("description", ""),
            "center_point": area_info.get("center_point"),
            "radius": area_info.get("radius"),
            
            "typical_noise_level_db": avg_db,
            "noise_sources": noise_sources,
            
            "typical_surfaces": [s.value for s in typical_surfaces],
            "average_absorption_1khz": avg_absorption,
            
            "acoustic_features": acoustic_features,
            
            "buildings_in_area": [
                b.to_dict() for b in self.get_buildings_in_area(
                    area_info.get("center_point", (0, 0, 0)),
                    area_info.get("radius", 1000.0)
                )
            ]
        }
    
    def update_seasonal_environmental_factors(
        self,
        air_temperature: float,
        relative_humidity: float,
        air_pressure: float = 1013.25,
        snow_depth_cm: float = 0.0,
        surface_water_depth_mm: float = 0.0,
        hour_of_day: Optional[int] = None,
        month: Optional[int] = None
    ):
        trace_key = performance_logger.start("update_seasonal_factors")
        
        try:
            from src.core.seasonal_environment_coupling import (
                get_seasonal_environment_coupling,
                SeasonalEnvironmentalFactors
            )
            
            seasonal_coupling = get_seasonal_environment_coupling()
            
            factors = seasonal_coupling.calculate_environmental_factors(
                air_temperature=air_temperature,
                relative_humidity=relative_humidity,
                air_pressure=air_pressure,
                snow_depth_cm=snow_depth_cm,
                surface_water_depth_mm=surface_water_depth_mm,
                hour_of_day=hour_of_day,
                month=month
            )
            
            self._update_surface_grid_cells_with_environmental_factors(factors)
            
            performance_logger.end(trace_key, success=True)
            
            self.logger.info(
                f"Seasonal environmental factors updated: "
                f"T={air_temperature:.1f}°C, "
                f"H={relative_humidity:.1f}%, "
                f"wetness={factors.surface_wetness.value}, "
                f"melting={factors.melting_status}"
            )
            
            return factors
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to update seasonal environmental factors: {str(e)}")
            raise
    
    def _update_surface_grid_cells_with_environmental_factors(
        self,
        factors: "SeasonalEnvironmentalFactors"
    ):
        from src.core.seasonal_environment_coupling import (
            get_seasonal_environment_coupling,
            WetnessAdjustedCoefficients
        )
        
        seasonal_coupling = get_seasonal_environment_coupling()
        
        for building in self._buildings.values():
            for surface in building.surfaces:
                for grid_cell in surface.grid_cells:
                    grid_cell.wetness_level = factors.surface_wetness
                    grid_cell.wetness_factor = factors.wetness_factor
                    grid_cell.snow_cover_status = factors.snow_cover_status
                    grid_cell.snow_depth_cm = factors.snow_depth_cm
                    grid_cell.is_spring_melting = factors.melting_status
                    grid_cell.melting_rate_cm_hour = factors.melting_rate_cm_hour
                    grid_cell.water_depth_mm = factors.surface_water_depth_mm
                    
                    if factors.surface_water_depth_mm > 5.0:
                        grid_cell.is_under_water = True
                    
                    ground_type_str = grid_cell.material.value
                    
                    grid_cell.wetness_adjusted = {}
                    grid_cell.effective_absorption_coefficients = {}
                    grid_cell.effective_reflection_coefficients = {}
                    
                    for freq, base_alpha in grid_cell.absorption_coefficients.items():
                        adjusted = seasonal_coupling.adjust_absorption_coefficients(
                            base_absorption=base_alpha,
                            ground_type=ground_type_str,
                            frequency=freq,
                            environmental_factors=factors
                        )
                        
                        grid_cell.wetness_adjusted[freq] = adjusted
                        grid_cell.effective_absorption_coefficients[freq] = adjusted.effective_absorption
                        grid_cell.effective_reflection_coefficients[freq] = adjusted.effective_reflection
                    
                    if not grid_cell.effective_absorption_coefficients:
                        grid_cell.effective_absorption_coefficients = grid_cell.absorption_coefficients.copy()
                        grid_cell.effective_reflection_coefficients = grid_cell.reflection_coefficients.copy()
    
    def get_effective_absorption_coefficient(
        self,
        grid_cell: SurfaceGridCell,
        frequency: float
    ) -> float:
        if grid_cell.effective_absorption_coefficients:
            freqs = sorted(grid_cell.effective_absorption_coefficients.keys())
            
            if frequency <= freqs[0]:
                return grid_cell.effective_absorption_coefficients[freqs[0]]
            if frequency >= freqs[-1]:
                return grid_cell.effective_absorption_coefficients[freqs[-1]]
            
            for i in range(len(freqs) - 1):
                if freqs[i] <= frequency <= freqs[i + 1]:
                    t = (frequency - freqs[i]) / (freqs[i + 1] - freqs[i])
                    return (
                        grid_cell.effective_absorption_coefficients[freqs[i]] * (1 - t) +
                        grid_cell.effective_absorption_coefficients[freqs[i + 1]] * t
                    )
        
        return get_absorption_coefficient(grid_cell.material, frequency)
    
    def get_effective_reflection_coefficient(
        self,
        grid_cell: SurfaceGridCell,
        frequency: float
    ) -> float:
        alpha = self.get_effective_absorption_coefficient(grid_cell, frequency)
        return max(0.0, 1.0 - alpha)
    
    def get_seasonal_adjusted_acoustic_interaction(
        self,
        building_id: str,
        incident_point: Tuple[float, float, float],
        incident_direction: Tuple[float, float, float],
        frequency: float = 1000.0
    ) -> Optional[AcousticInteractionResult]:
        building = self._buildings.get(building_id)
        if not building:
            return None
        
        best_surface: Optional[BuildingSurface] = None
        best_grid_cell: Optional[SurfaceGridCell] = None
        min_distance = float('inf')
        
        for surface in building.surfaces:
            if not surface.grid_cells:
                continue
            
            for grid_cell in surface.grid_cells:
                dx = grid_cell.center_point[0] - incident_point[0]
                dy = grid_cell.center_point[1] - incident_point[1]
                dz = grid_cell.center_point[2] - incident_point[2]
                distance = math.sqrt(dx * dx + dy * dy + dz * dz)
                
                if distance < min_distance:
                    min_distance = distance
                    best_surface = surface
                    best_grid_cell = grid_cell
        
        if not best_surface:
            return None
        
        reflection_direction = self.calculate_reflection(
            incident_direction,
            best_surface.normal_vector
        )
        
        if best_grid_cell:
            absorption = self.get_effective_absorption_coefficient(best_grid_cell, frequency)
            reflection = self.get_effective_reflection_coefficient(best_grid_cell, frequency)
        else:
            absorption = get_absorption_coefficient(best_surface.material, frequency)
            reflection = get_reflection_coefficient(best_surface.material, frequency)
        
        absorption_loss = -10.0 * math.log10(reflection) if reflection > 0 else 100.0
        transmission_loss = 5.0
        
        total_loss = absorption_loss + transmission_loss
        
        freq_response = {}
        for freq in [63, 125, 250, 500, 1000, 2000, 4000, 8000]:
            if best_grid_cell:
                freq_absorption = self.get_effective_absorption_coefficient(best_grid_cell, freq)
            else:
                freq_absorption = get_absorption_coefficient(best_surface.material, freq)
            
            freq_reflection = 1.0 - freq_absorption
            freq_response[freq] = -10.0 * math.log10(freq_reflection) if freq_reflection > 0 else 50.0
        
        return AcousticInteractionResult(
            interaction_id=f"interaction_{datetime.now().timestamp()}",
            building_id=building_id,
            surface_id=best_surface.surface_id,
            grid_cell_id=best_grid_cell.grid_id if best_grid_cell else None,
            interaction_type="reflection",
            incident_point=incident_point,
            incident_direction=incident_direction,
            reflection_point=best_grid_cell.center_point if best_grid_cell else best_surface.vertices[0],
            reflection_direction=reflection_direction,
            transmission_loss=transmission_loss,
            absorption_loss=absorption_loss,
            total_loss=total_loss,
            frequency_response=freq_response
        )
    
    def get_changchun_april_environmental_report(
        self,
        hour_of_day: Optional[int] = None,
        snow_depth_cm: float = 5.0,
        air_temperature: Optional[float] = None
    ) -> Dict[str, Any]:
        try:
            from src.core.seasonal_environment_coupling import get_seasonal_environment_coupling
            
            seasonal_coupling = get_seasonal_environment_coupling()
            
            report = seasonal_coupling.get_changchun_april_report(
                hour_of_day=hour_of_day,
                snow_depth_cm=snow_depth_cm,
                air_temperature=air_temperature
            )
            
            factors = self.update_seasonal_environmental_factors(
                air_temperature=report["environmental_factors"]["air_temperature"],
                relative_humidity=report["environmental_factors"]["relative_humidity"],
                snow_depth_cm=snow_depth_cm,
                hour_of_day=hour_of_day,
                month=4
            )
            
            adjusted_cells_count = 0
            wet_cells_count = 0
            melting_cells_count = 0
            
            for building in self._buildings.values():
                for surface in building.surfaces:
                    for grid_cell in surface.grid_cells:
                        adjusted_cells_count += 1
                        if grid_cell.wetness_factor > 0.25:
                            wet_cells_count += 1
                        if grid_cell.is_spring_melting:
                            melting_cells_count += 1
            
            report["grid_cell_status"] = {
                "total_adjusted": adjusted_cells_count,
                "wet_cells": wet_cells_count,
                "melting_cells": melting_cells_count
            }
            
            report["frequency_response_comparison"] = self._generate_frequency_response_comparison()
            
            return report
            
        except Exception as e:
            self.logger.error(f"Failed to generate Changchun April environmental report: {str(e)}")
            return {"error": str(e)}
    
    def _generate_frequency_response_comparison(self) -> Dict[str, Any]:
        comparison = {
            "dry_conditions": {},
            "wet_conditions": {},
            "melting_conditions": {},
            "changes": {}
        }
        
        test_frequencies = [125, 250, 500, 1000, 2000, 4000, 8000]
        
        for freq in test_frequencies:
            dry_alpha_asphalt = get_absorption_coefficient(SurfaceMaterial.ASPHALT, freq)
            dry_alpha_grass = get_absorption_coefficient(SurfaceMaterial.GRASS, freq)
            dry_alpha_concrete = get_absorption_coefficient(SurfaceMaterial.CONCRETE, freq)
            
            comparison["dry_conditions"][freq] = {
                "asphalt_alpha": dry_alpha_asphalt,
                "grass_alpha": dry_alpha_grass,
                "concrete_alpha": dry_alpha_concrete,
                "asphalt_reflection": 1.0 - dry_alpha_asphalt,
                "grass_reflection": 1.0 - dry_alpha_grass,
                "concrete_reflection": 1.0 - dry_alpha_concrete
            }
            
            wet_gain_min = 1.1
            wet_gain_max = 1.5
            
            if freq <= 250:
                freq_factor = 0.8
            elif freq <= 1000:
                freq_factor = 1.0
            else:
                freq_factor = 1.2
            
            wet_gain = wet_gain_min * freq_factor
            
            wet_alpha_asphalt = min(0.95, dry_alpha_asphalt * wet_gain)
            wet_alpha_grass = min(0.95, dry_alpha_grass * wet_gain)
            wet_alpha_concrete = min(0.95, dry_alpha_concrete * wet_gain)
            
            comparison["wet_conditions"][freq] = {
                "asphalt_alpha": wet_alpha_asphalt,
                "grass_alpha": wet_alpha_grass,
                "concrete_alpha": wet_alpha_concrete,
                "asphalt_reflection": 1.0 - wet_alpha_asphalt,
                "grass_reflection": 1.0 - wet_alpha_grass,
                "concrete_reflection": 1.0 - wet_alpha_concrete,
                "wetness_gain_factor": wet_gain
            }
            
            melting_gain = 1.8 * freq_factor
            melting_alpha_asphalt = min(0.95, dry_alpha_asphalt * melting_gain)
            melting_alpha_grass = min(0.95, dry_alpha_grass * melting_gain)
            
            comparison["melting_conditions"][freq] = {
                "asphalt_alpha": melting_alpha_asphalt,
                "grass_alpha": melting_alpha_grass,
                "asphalt_reflection": 1.0 - melting_alpha_asphalt,
                "grass_reflection": 1.0 - melting_alpha_grass,
                "melting_gain_factor": melting_gain
            }
            
            comparison["changes"][freq] = {
                "low_freq_reflection_enhancement": 1.0 if freq <= 250 else 1.15 if freq <= 500 else 1.0,
                "high_freq_absorption_increase": 1.6 if freq >= 2000 else 1.0,
                "asphalt_alpha_change_pct": (wet_alpha_asphalt - dry_alpha_asphalt) / dry_alpha_asphalt * 100 if dry_alpha_asphalt > 0 else 0,
                "grass_alpha_change_pct": (wet_alpha_grass - dry_alpha_grass) / dry_alpha_grass * 100 if dry_alpha_grass > 0 else 0
            }
        
        return comparison
    
    def get_spring_melting_acoustic_characteristics(self) -> Dict[str, Any]:
        return {
            "description": "长春春季冰雪消融期城市声景的物理特性",
            
            "key_characteristics": [
                "低频反射增强 (+10-15%)：湿润地面接近水面特性，低频能量传播距离增加",
                "高频吸收增加 (+60-80%)：水膜对高频吸声效果显著，城市声景相对'柔和'",
                "动态变化：昼夜温差导致融雪-结冰循环，声学特性一日内多变",
                "干涉效应增强：地面反射系数变化，声波干涉图案复杂化"
            ],
            
            "frequency_response_summary": {
                "低频 (≤250Hz)": {
                    "reflection_change": "+10-15% (增强)",
                    "absorption_change": "轻微降低",
                    "effect": "交通轰鸣感增强，传播距离增加"
                },
                "中频 (500-1000Hz)": {
                    "reflection_change": "基本稳定",
                    "absorption_change": "轻微增加 (+20-30%)",
                    "effect": "语音清晰度略有下降"
                },
                "高频 (≥2000Hz)": {
                    "reflection_change": "-30-40% (减弱)",
                    "absorption_change": "+60-80% (显著增加)",
                    "effect": "城市声景相对'柔和'，尖锐噪音减少"
                }
            },
            
            "time_variation": {
                "清晨 (5-7时)": "融雪开始，地面从结冰状态转为湿润，声学特性快速变化",
                "正午 (11-14时)": "融雪高峰期，大量水膜形成，高频吸收达到峰值",
                "傍晚 (17-19时)": "温度下降，开始结冰，反射系数逐渐恢复",
                "夜间 (22-5时)": "完全结冰，声学特性接近干燥但略有不同"
            },
            
            "recommendations": [
                "增加监测频率：建议每小时更新一次地面声学参数",
                "重点关注低频：交通噪音的低频分量传播距离增加，影响范围扩大",
                "考虑动态干预：根据实时地面状态调整降噪措施",
                "避免固定假设：不能使用干燥或湿润的固定参数，必须动态计算"
            ]
        }


def get_changchun_cim_model() -> ChangchunCIMModel:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(ChangchunCIMModel)
