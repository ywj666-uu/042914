"""
声学绿波诱导系统
联动交通信号灯，根据实时噪音热点调整配时
通过疏导车流降低交通干道的怠速噪音
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import json
import math

from src.core.settings import get_settings
from src.core.errors import DataException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


class TrafficFlowStatus(Enum):
    SMOOTH = "smooth"
    MODERATE = "moderate"
    CONGESTED = "congested"
    HEAVY_CONGESTION = "heavy_congestion"
    GRIDLOCK = "gridlock"


class NoiseHotspotSeverity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SignalPhase(Enum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"
    ALL_RED = "all_red"


@dataclass
class Intersection:
    intersection_id: str
    name: str
    location: Tuple[float, float]
    connected_roads: List[str] = field(default_factory=list)
    sensors: List[str] = field(default_factory=list)
    
    green_duration_primary: float = 30.0
    green_duration_secondary: float = 20.0
    yellow_duration: float = 3.0
    all_red_duration: float = 2.0
    
    cycle_length: float = 60.0
    
    current_phase: SignalPhase = SignalPhase.RED
    remaining_time: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "intersection_id": self.intersection_id,
            "name": self.name,
            "location": list(self.location),
            "connected_roads": self.connected_roads,
            "green_duration_primary": self.green_duration_primary,
            "green_duration_secondary": self.green_duration_secondary,
            "cycle_length": self.cycle_length,
            "current_phase": self.current_phase.value,
            "remaining_time": self.remaining_time
        }


@dataclass
class TrafficFlowData:
    timestamp: datetime = field(default_factory=datetime.now)
    intersection_id: str = ""
    road_id: str = ""
    
    vehicle_count: int = 0
    queue_length: int = 0
    average_speed: float = 0.0
    occupancy_rate: float = 0.0
    flow_rate: float = 0.0
    
    flow_status: str = TrafficFlowStatus.SMOOTH.value
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "intersection_id": self.intersection_id,
            "road_id": self.road_id,
            "vehicle_count": self.vehicle_count,
            "queue_length": self.queue_length,
            "average_speed": self.average_speed,
            "occupancy_rate": self.occupancy_rate,
            "flow_rate": self.flow_rate,
            "flow_status": self.flow_status
        }


@dataclass
class NoiseHotspot:
    hotspot_id: str
    location: Tuple[float, float]
    timestamp: datetime = field(default_factory=datetime.now)
    
    db_level: float = 0.0
    predicted_db_level: float = 0.0
    
    severity: str = NoiseHotspotSeverity.LOW.value
    noise_type: str = "traffic"
    
    affected_intersections: List[str] = field(default_factory=list)
    affected_roads: List[str] = field(default_factory=list)
    
    idle_noise_contribution: float = 0.0
    moving_noise_contribution: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "hotspot_id": self.hotspot_id,
            "location": list(self.location),
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "db_level": self.db_level,
            "predicted_db_level": self.predicted_db_level,
            "severity": self.severity,
            "noise_type": self.noise_type,
            "affected_intersections": self.affected_intersections,
            "affected_roads": self.affected_roads,
            "idle_noise_contribution": self.idle_noise_contribution,
            "moving_noise_contribution": self.moving_noise_contribution
        }


@dataclass
class SignalTimingAdjustment:
    adjustment_id: str
    timestamp: datetime = field(default_factory=datetime.now)
    
    intersection_id: str
    triggered_by_hotspot: str
    
    original_green_primary: float
    adjusted_green_primary: float
    
    original_green_secondary: float
    adjusted_green_secondary: float
    
    original_cycle: float
    adjusted_cycle: float
    
    priority_direction: str
    
    estimated_idle_reduction: float
    estimated_db_reduction: float
    
    status: str = "pending"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "adjustment_id": self.adjustment_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "intersection_id": self.intersection_id,
            "triggered_by_hotspot": self.triggered_by_hotspot,
            "original_green_primary": self.original_green_primary,
            "adjusted_green_primary": self.adjusted_green_primary,
            "original_green_secondary": self.original_green_secondary,
            "adjusted_green_secondary": self.adjusted_green_secondary,
            "original_cycle": self.original_cycle,
            "adjusted_cycle": self.adjusted_cycle,
            "priority_direction": self.priority_direction,
            "estimated_idle_reduction": self.estimated_idle_reduction,
            "estimated_db_reduction": self.estimated_db_reduction,
            "status": self.status
        }


@dataclass
class GreenWaveCorridor:
    corridor_id: str
    name: str
    intersections: List[str] = field(default_factory=list)
    roads: List[str] = field(default_factory=list)
    
    target_speed: float = 50.0
    direction: str = "both"
    
    is_active: bool = False
    activated_by_hotspot: Optional[str] = None
    
    estimated_idle_reduction: float = 0.0
    estimated_db_reduction: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "corridor_id": self.corridor_id,
            "name": self.name,
            "intersections": self.intersections,
            "roads": self.roads,
            "target_speed": self.target_speed,
            "direction": self.direction,
            "is_active": self.is_active,
            "activated_by_hotspot": self.activated_by_hotspot,
            "estimated_idle_reduction": self.estimated_idle_reduction,
            "estimated_db_reduction": self.estimated_db_reduction
        }


class ChangchunTrafficModel:
    def __init__(self):
        self.logger = get_logger("changchun_traffic_model")
        
        self._peak_hours = {
            "morning": {"start": time(7, 0), "end": time(9, 0)},
            "evening": {"start": time(17, 0), "end": time(19, 0)}
        }
        
        self._typical_congestion_points = [
            {"location": (43.87, 125.33), "name": "人民广场", "factor": 1.8},
            {"location": (43.88, 125.31), "name": "火车站", "factor": 2.0},
            {"location": (43.86, 125.30), "name": "汽车厂", "factor": 1.6},
            {"location": (43.90, 125.35), "name": "净月开发区", "factor": 1.4},
        ]
        
        self.logger.info("Changchun Traffic Model initialized")
    
    def is_peak_hour(self, current_time: Optional[time] = None) -> Tuple[bool, str]:
        if current_time is None:
            current_time = datetime.now().time()
        
        for period_name, period in self._peak_hours.items():
            if period["start"] <= current_time <= period["end"]:
                return True, period_name
        
        return False, "normal"
    
    def get_congestion_factor(
        self,
        location: Tuple[float, float],
        time_of_day: Optional[time] = None
    ) -> float:
        if time_of_day is None:
            time_of_day = datetime.now().time()
        
        is_peak, peak_type = self.is_peak_hour(time_of_day)
        
        base_factor = 1.0
        if is_peak:
            base_factor = 1.5 if peak_type == "morning" else 1.6
        
        for point in self._typical_congestion_points:
            dist = self._calculate_distance(location, point["location"])
            if dist < 0.05:
                base_factor *= point["factor"]
            elif dist < 0.1:
                base_factor *= (1 + (point["factor"] - 1) * (1 - (dist - 0.05) / 0.05))
        
        return min(3.0, base_factor)
    
    def _calculate_distance(
        self,
        loc1: Tuple[float, float],
        loc2: Tuple[float, float]
    ) -> float:
        return math.sqrt((loc1[0] - loc2[0]) ** 2 + (loc1[1] - loc2[1]) ** 2)
    
    def estimate_idle_noise(
        self,
        queue_length: int,
        occupancy_rate: float,
        congestion_factor: float
    ) -> Tuple[float, float]:
        idle_noise_base = 62.0
        moving_noise_base = 68.0
        
        idle_contribution = idle_noise_base + 3.0 * min(5.0, queue_length / 5.0)
        idle_contribution *= congestion_factor
        
        moving_contribution = moving_noise_base + 2.0 * (1 - occupancy_rate / 100.0)
        
        return idle_contribution, moving_contribution
    
    def calculate_flow_status(
        self,
        average_speed: float,
        occupancy_rate: float,
        queue_length: int
    ) -> TrafficFlowStatus:
        if average_speed < 5.0 or queue_length > 30:
            return TrafficFlowStatus.GRIDLOCK
        elif average_speed < 10.0 or queue_length > 20:
            return TrafficFlowStatus.HEAVY_CONGESTION
        elif average_speed < 20.0 or queue_length > 10:
            return TrafficFlowStatus.CONGESTED
        elif average_speed < 35.0 or occupancy_rate > 40:
            return TrafficFlowStatus.MODERATE
        else:
            return TrafficFlowStatus.SMOOTH


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class AcousticGreenWaveController:
    def __init__(self):
        self.logger = get_logger("acoustic_green_wave")
        self._traffic_model = ChangchunTrafficModel()
        
        self._intersections: Dict[str, Intersection] = {}
        self._green_wave_corridors: Dict[str, GreenWaveCorridor] = {}
        self._traffic_data_cache: Dict[str, List[TrafficFlowData]] = {}
        self._adjustment_history: List[SignalTimingAdjustment] = []
        self._hotspot_history: List[NoiseHotspot] = []
        
        self._initialize_changchun_intersections()
        self._initialize_green_wave_corridors()
        
        self.logger.info(
            "AcousticGreenWaveController initialized. "
            f"Loaded {len(self._intersections)} intersections, "
            f"{len(self._green_wave_corridors)} green wave corridors."
        )
    
    def _initialize_changchun_intersections(self) -> None:
        intersections_config = [
            {
                "id": "int_renmin_square",
                "name": "人民广场",
                "location": (43.8700, 125.3300),
                "roads": ["人民大街", "西安大路", "长春大街", "民康路"],
                "green_primary": 45.0,
                "green_secondary": 30.0,
                "cycle": 90.0
            },
            {
                "id": "int_train_station",
                "name": "长春站",
                "location": (43.8800, 125.3100),
                "roads": ["辽宁路", "长白路", "汉口大街"],
                "green_primary": 50.0,
                "green_secondary": 25.0,
                "cycle": 100.0
            },
            {
                "id": "int_auto_factory",
                "name": "汽车厂",
                "location": (43.8600, 125.3000),
                "roads": ["东风大街", "越野路", "创业大街"],
                "green_primary": 40.0,
                "green_secondary": 35.0,
                "cycle": 90.0
            },
            {
                "id": "int_jingyue",
                "name": "净月开发区",
                "location": (43.9000, 125.3500),
                "roads": ["净月大街", "博硕路", "新城大街"],
                "green_primary": 35.0,
                "green_secondary": 25.0,
                "cycle": 75.0
            },
            {
                "id": "int_nanhu",
                "name": "南湖广场",
                "location": (43.8550, 125.3200),
                "roads": ["工农大路", "延安大街", "南湖大路"],
                "green_primary": 40.0,
                "green_secondary": 30.0,
                "cycle": 85.0
            },
        ]
        
        for config in intersections_config:
            intersection = Intersection(
                intersection_id=config["id"],
                name=config["name"],
                location=config["location"],
                connected_roads=config["roads"],
                green_duration_primary=config["green_primary"],
                green_duration_secondary=config["green_secondary"],
                cycle_length=config["cycle"]
            )
            self._intersections[intersection.intersection_id] = intersection
        
        self.logger.info(f"Initialized {len(self._intersections)} Changchun intersections")
    
    def _initialize_green_wave_corridors(self) -> None:
        corridors = [
            {
                "id": "gw_renmin_street",
                "name": "人民大街绿波带",
                "intersections": ["int_renmin_square", "int_nanhu"],
                "roads": ["人民大街"],
                "target_speed": 45.0,
                "direction": "both"
            },
            {
                "id": "gw_dongfeng_street",
                "name": "东风大街绿波带",
                "intersections": ["int_auto_factory"],
                "roads": ["东风大街"],
                "target_speed": 50.0,
                "direction": "both"
            },
            {
                "id": "gw_jingyue_street",
                "name": "净月大街绿波带",
                "intersections": ["int_jingyue"],
                "roads": ["净月大街"],
                "target_speed": 55.0,
                "direction": "both"
            },
        ]
        
        for config in corridors:
            corridor = GreenWaveCorridor(
                corridor_id=config["id"],
                name=config["name"],
                intersections=config["intersections"],
                roads=config["roads"],
                target_speed=config["target_speed"],
                direction=config["direction"]
            )
            self._green_wave_corridors[corridor.corridor_id] = corridor
        
        self.logger.info(f"Initialized {len(self._green_wave_corridors)} green wave corridors")
    
    def update_traffic_data(
        self,
        traffic_data: TrafficFlowData
    ) -> None:
        trace_key = performance_logger.start("update_traffic_data")
        
        try:
            flow_status = self._traffic_model.calculate_flow_status(
                traffic_data.average_speed,
                traffic_data.occupancy_rate,
                traffic_data.queue_length
            )
            traffic_data.flow_status = flow_status.value
            
            key = f"{traffic_data.intersection_id}_{traffic_data.road_id}"
            if key not in self._traffic_data_cache:
                self._traffic_data_cache[key] = []
            
            self._traffic_data_cache[key].append(traffic_data)
            
            if len(self._traffic_data_cache[key]) > 100:
                self._traffic_data_cache[key] = self._traffic_data_cache[key][-50:]
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "intersection": traffic_data.intersection_id,
                    "status": flow_status.value
                }
            )
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to update traffic data: {str(e)}")
    
    def detect_noise_hotspot(
        self,
        location: Tuple[float, float],
        db_level: float,
        noise_type: str = "traffic",
        predicted_db: Optional[float] = None
    ) -> NoiseHotspot:
        trace_key = performance_logger.start("detect_noise_hotspot")
        
        try:
            if predicted_db is None:
                predicted_db = db_level
            
            delta = db_level - predicted_db
            
            if delta < 3:
                severity = NoiseHotspotSeverity.LOW
            elif delta < 6:
                severity = NoiseHotspotSeverity.MEDIUM
            elif delta < 10:
                severity = NoiseHotspotSeverity.HIGH
            else:
                severity = NoiseHotspotSeverity.CRITICAL
            
            affected_intersections = []
            affected_roads = []
            
            for int_id, intersection in self._intersections.items():
                dist = self._calculate_distance(location, intersection.location)
                if dist < 0.08:
                    affected_intersections.append(int_id)
                    affected_roads.extend(intersection.connected_roads)
            
            affected_roads = list(set(affected_roads))
            
            congestion_factor = self._traffic_model.get_congestion_factor(location)
            
            avg_queue = 5
            avg_occupancy = 30
            
            for int_id in affected_intersections:
                for key, cache in self._traffic_data_cache.items():
                    if key.startswith(int_id) and cache:
                        latest = cache[-1]
                        avg_queue = latest.queue_length
                        avg_occupancy = latest.occupancy_rate
                        break
            
            idle_noise, moving_noise = self._traffic_model.estimate_idle_noise(
                avg_queue,
                avg_occupancy,
                congestion_factor
            )
            
            hotspot = NoiseHotspot(
                hotspot_id=f"hotspot_{datetime.now().strftime('%Y%m%d%H%M%S')}_{hash(location)}",
                location=location,
                db_level=db_level,
                predicted_db_level=predicted_db,
                severity=severity.value,
                noise_type=noise_type,
                affected_intersections=affected_intersections,
                affected_roads=affected_roads,
                idle_noise_contribution=idle_noise,
                moving_noise_contribution=moving_noise
            )
            
            self._hotspot_history.append(hotspot)
            if len(self._hotspot_history) > 1000:
                self._hotspot_history = self._hotspot_history[-500:]
            
            if severity in [NoiseHotspotSeverity.HIGH, NoiseHotspotSeverity.CRITICAL]:
                self._trigger_hotspot_response(hotspot)
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "severity": severity.value,
                    "db_level": db_level,
                    "affected_intersections": len(affected_intersections)
                }
            )
            
            self.logger.info(
                f"Detected noise hotspot: {severity.value} at {location}, "
                f"{db_level:.1f} dB, affecting {len(affected_intersections)} intersections"
            )
            
            return hotspot
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to detect noise hotspot: {str(e)}")
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Failed to detect noise hotspot: {str(e)}",
                cause=e
            )
    
    def _trigger_hotspot_response(self, hotspot: NoiseHotspot) -> None:
        self.logger.warning(
            f"Critical noise hotspot detected. Triggering adaptive response. "
            f"Severity: {hotspot.severity}, DB: {hotspot.db_level}"
        )
        
        if hotspot.idle_noise_contribution > hotspot.moving_noise_contribution:
            self.logger.info(
                "Idle noise is dominant. Applying signal timing adjustment to reduce stops."
            )
            self._optimize_for_idle_noise(hotspot)
        else:
            self.logger.info(
                "Moving noise is dominant. Considering green wave coordination."
            )
            self._activate_green_wave(hotspot)
    
    def _optimize_for_idle_noise(self, hotspot: NoiseHotspot) -> List[SignalTimingAdjustment]:
        adjustments = []
        
        for int_id in hotspot.affected_intersections:
            if int_id not in self._intersections:
                continue
            
            intersection = self._intersections[int_id]
            
            idle_ratio = hotspot.idle_noise_contribution / (
                hotspot.idle_noise_contribution + hotspot.moving_noise_contribution + 0.1
            )
            
            original_green_primary = intersection.green_duration_primary
            original_green_secondary = intersection.green_duration_secondary
            original_cycle = intersection.cycle_length
            
            green_increase = min(15.0, 8.0 + idle_ratio * 10.0)
            green_decrease = min(10.0, 5.0 + idle_ratio * 5.0)
            
            adjusted_green_primary = original_green_primary + green_increase
            adjusted_green_secondary = max(10.0, original_green_secondary - green_decrease)
            
            adjusted_cycle = max(60.0, original_cycle - 5.0)
            
            queue_factor = 1.0
            for key, cache in self._traffic_data_cache.items():
                if key.startswith(int_id) and cache:
                    latest = cache[-1]
                    if latest.queue_length > 15:
                        queue_factor = 1.5
                    elif latest.queue_length > 10:
                        queue_factor = 1.2
            
            estimated_idle_reduction = green_increase * 1.2 * queue_factor
            estimated_db_reduction = min(6.0, estimated_idle_reduction * 0.3)
            
            adjustment = SignalTimingAdjustment(
                adjustment_id=f"adj_{datetime.now().strftime('%Y%m%d%H%M%S')}_{int_id}",
                intersection_id=int_id,
                triggered_by_hotspot=hotspot.hotspot_id,
                original_green_primary=original_green_primary,
                adjusted_green_primary=adjusted_green_primary,
                original_green_secondary=original_green_secondary,
                adjusted_green_secondary=adjusted_green_secondary,
                original_cycle=original_cycle,
                adjusted_cycle=adjusted_cycle,
                priority_direction="primary",
                estimated_idle_reduction=estimated_idle_reduction,
                estimated_db_reduction=estimated_db_reduction,
                status="recommended"
            )
            
            adjustments.append(adjustment)
            self._adjustment_history.append(adjustment)
        
        if adjustments:
            self.logger.info(
                f"Generated {len(adjustments)} signal timing adjustments "
                f"for hotspot {hotspot.hotspot_id}. "
                f"Estimated reduction: up to {max(a.estimated_db_reduction for a in adjustments):.1f} dB"
            )
        
        return adjustments
    
    def _activate_green_wave(self, hotspot: NoiseHotspot) -> List[GreenWaveCorridor]:
        activated_corridors = []
        
        for corridor_id, corridor in self._green_wave_corridors.items():
            corridor_intersections = set(corridor.intersections)
            hotspot_intersections = set(hotspot.affected_intersections)
            
            if corridor_intersections & hotspot_intersections:
                if not corridor.is_active:
                    corridor.is_active = True
                    corridor.activated_by_hotspot = hotspot.hotspot_id
                    
                    corridor.estimated_idle_reduction = 20.0
                    corridor.estimated_db_reduction = 4.0
                    
                    activated_corridors.append(corridor)
                    
                    self.logger.info(
                        f"Activated green wave corridor: {corridor.name} "
                        f"in response to hotspot {hotspot.hotspot_id}. "
                        f"Estimated reduction: {corridor.estimated_db_reduction:.1f} dB"
                    )
            else:
                for road in corridor.roads:
                    if road in hotspot.affected_roads:
                        if not corridor.is_active:
                            corridor.is_active = True
                            corridor.activated_by_hotspot = hotspot.hotspot_id
                            corridor.estimated_idle_reduction = 15.0
                            corridor.estimated_db_reduction = 3.0
                            activated_corridors.append(corridor)
                            
                            self.logger.info(
                                f"Activated green wave corridor by road: {corridor.name} "
                                f"for hotspot {hotspot.hotspot_id}"
                            )
                        break
        
        return activated_corridors
    
    def deactivate_green_wave(self, corridor_id: str) -> bool:
        if corridor_id not in self._green_wave_corridors:
            return False
        
        corridor = self._green_wave_corridors[corridor_id]
        corridor.is_active = False
        corridor.activated_by_hotspot = None
        
        self.logger.info(f"Deactivated green wave corridor: {corridor.name}")
        return True
    
    def get_intersection_status(self, intersection_id: str) -> Optional[Dict[str, Any]]:
        if intersection_id not in self._intersections:
            return None
        
        intersection = self._intersections[intersection_id]
        
        traffic_summary = self._get_traffic_summary(intersection_id)
        
        return {
            **intersection.to_dict(),
            "traffic_summary": traffic_summary,
            "adjustments": [
                a.to_dict() for a in self._adjustment_history
                if a.intersection_id == intersection_id
            ][-10:]
        }
    
    def _get_traffic_summary(self, intersection_id: str) -> Dict[str, Any]:
        summaries = []
        for key, cache in self._traffic_data_cache.items():
            if key.startswith(intersection_id) and cache:
                summaries.append(cache[-1])
        
        if not summaries:
            return {"status": "no_data"}
        
        avg_speed = np.mean([s.average_speed for s in summaries])
        avg_queue = np.mean([s.queue_length for s in summaries])
        
        worst_status = max(
            [TrafficFlowStatus(s.flow_status) for s in summaries],
            key=lambda x: [
                TrafficFlowStatus.SMOOTH,
                TrafficFlowStatus.MODERATE,
                TrafficFlowStatus.CONGESTED,
                TrafficFlowStatus.HEAVY_CONGESTION,
                TrafficFlowStatus.GRIDLOCK
            ].index(x)
        )
        
        return {
            "average_speed": float(avg_speed),
            "average_queue_length": float(avg_queue),
            "worst_flow_status": worst_status.value,
            "roads": [s.road_id for s in summaries]
        }
    
    def get_system_status(self) -> Dict[str, Any]:
        active_corridors = [
            c for c in self._green_wave_corridors.values()
            if c.is_active
        ]
        
        recent_hotspots = self._hotspot_history[-20:]
        
        critical_hotspots = [
            h for h in recent_hotspots
            if h.severity in [NoiseHotspotSeverity.HIGH.value, NoiseHotspotSeverity.CRITICAL.value]
        ]
        
        recent_adjustments = self._adjustment_history[-10:]
        
        return {
            "intersections": {
                "total": len(self._intersections),
                "with_traffic_data": len(self._traffic_data_cache)
            },
            "green_wave_corridors": {
                "total": len(self._green_wave_corridors),
                "active": len(active_corridors),
                "active_list": [c.to_dict() for c in active_corridors]
            },
            "hotspots": {
                "recent_count": len(recent_hotspots),
                "critical_count": len(critical_hotspots)
            },
            "adjustments": {
                "total_count": len(self._adjustment_history),
                "recent": [a.to_dict() for a in recent_adjustments]
            }
        }
    
    def _calculate_distance(
        self,
        loc1: Tuple[float, float],
        loc2: Tuple[float, float]
    ) -> float:
        return math.sqrt((loc1[0] - loc2[0]) ** 2 + (loc1[1] - loc2[1]) ** 2)
    
    def estimate_noise_reduction(
        self,
        adjustment: SignalTimingAdjustment
    ) -> Dict[str, float]:
        green_increase = adjustment.adjusted_green_primary - adjustment.original_green_primary
        cycle_reduction = adjustment.original_cycle - adjustment.adjusted_cycle
        
        idle_reduction = max(0, green_increase * 1.5 + cycle_reduction * 0.5)
        db_reduction = min(8.0, idle_reduction * 0.35)
        
        queue_factor = 1.0
        for key, cache in self._traffic_data_cache.items():
            if key.startswith(adjustment.intersection_id) and cache:
                latest = cache[-1]
                if latest.queue_length > 20:
                    queue_factor = 1.5
                elif latest.queue_length > 10:
                    queue_factor = 1.2
        
        return {
            "estimated_idle_reduction": idle_reduction * queue_factor,
            "estimated_db_reduction": db_reduction * queue_factor,
            "queue_factor": queue_factor
        }
    
    def get_changchun_specific_recommendations(
        self,
        current_time: Optional[datetime] = None
    ) -> Dict[str, Any]:
        if current_time is None:
            current_time = datetime.now()
        
        is_peak, peak_type = self._traffic_model.is_peak_hour(current_time.time())
        
        recommendations = []
        active_strategies = []
        
        if is_peak:
            peak_name = "早高峰" if peak_type == "morning" else "晚高峰"
            recommendations.append(f"{peak_name}时段：建议启用所有绿波带，减少怠速噪音")
            recommendations.append("高峰时段：信号配时优化优先级最高")
            
            for corridor_id, corridor in self._green_wave_corridors.items():
                if not corridor.is_active:
                    active_strategies.append({
                        "action": "activate_corridor",
                        "corridor_id": corridor_id,
                        "name": corridor.name,
                        "reason": f"{peak_name}怠速噪音预防"
                    })
        else:
            recommendations.append("平峰时段：监控噪音热点，按需激活绿波带")
        
        hour = current_time.hour
        if 6 <= hour < 8:
            recommendations.append("早高峰前：建议预启动人民大街绿波带")
        elif 16 <= hour < 17:
            recommendations.append("晚高峰前：建议预启动东风大街绿波带")
        
        if current_time.month in [11, 12, 1, 2]:
            recommendations.append("冬季：注意供暖设备噪音监测，可能影响交通噪音监测")
        elif current_time.month in [4, 5]:
            recommendations.append("春季：注意风力影响，建议启用气象耦合补偿")
        
        return {
            "current_time": current_time.isoformat(),
            "is_peak_hour": is_peak,
            "peak_type": peak_type,
            "recommendations": recommendations,
            "suggested_actions": active_strategies,
            "intersection_summary": {
                int_id: {
                    "name": int_info.name,
                    "green_primary": int_info.green_duration_primary,
                    "cycle": int_info.cycle_length
                }
                for int_id, int_info in self._intersections.items()
            }
        }


def get_acoustic_green_wave_controller() -> AcousticGreenWaveController:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(AcousticGreenWaveController)
