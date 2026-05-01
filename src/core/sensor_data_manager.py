"""
传感器数据接口模块
用于实时数据回传与处理
支持长春重点区域传感器网络
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import math
import json
from collections import deque
import threading

from src.core.settings import get_settings
from src.core.errors import DataException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


class SensorType(Enum):
    ACOUSTIC = "acoustic"
    TEMPERATURE = "temperature"
    HUMIDITY = "humidity"
    WIND_SPEED = "wind_speed"
    WIND_DIRECTION = "wind_direction"
    SNOW_DEPTH = "snow_depth"
    GROUND_MOISTURE = "ground_moisture"
    GPS = "gps"
    MULTI_PARAM = "multi_param"


class SensorStatus(Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    MAINTENANCE = "maintenance"
    OFFLINE = "offline"
    CALIBRATION = "calibration"


class DataQuality(Enum):
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    INVALID = "invalid"


@dataclass
class SensorReading:
    reading_id: str
    
    sensor_id: str
    sensor_type: SensorType
    
    timestamp: datetime
    
    value: float
    unit: str
    
    raw_value: Optional[float] = None
    
    data_quality: DataQuality = DataQuality.GOOD
    
    uncertainty: Optional[float] = None
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "reading_id": self.reading_id,
            "sensor_id": self.sensor_id,
            "sensor_type": self.sensor_type.value,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "value": self.value,
            "unit": self.unit,
            "raw_value": self.raw_value,
            "data_quality": self.data_quality.value,
            "uncertainty": self.uncertainty,
            "metadata": self.metadata
        }


@dataclass
class SensorNode:
    sensor_id: str
    
    location: Tuple[float, float, float]
    location_name: str = ""
    
    sensor_type: SensorType
    
    status: SensorStatus = SensorStatus.ACTIVE
    
    calibration_date: Optional[datetime] = None
    calibration_value: float = 1.0
    calibration_offset: float = 0.0
    
    sampling_rate: float = 1.0
    
    measurement_range: Tuple[float, float] = (-float('inf'), float('inf'))
    
    uncertainty_percentage: float = 2.0
    
    installation_date: Optional[datetime] = None
    
    last_reading_time: Optional[datetime] = None
    
    area_id: str = ""
    
    description: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "sensor_id": self.sensor_id,
            "location": list(self.location),
            "location_name": self.location_name,
            "sensor_type": self.sensor_type.value,
            "status": self.status.value,
            "calibration_date": self.calibration_date.isoformat() if self.calibration_date else None,
            "calibration_value": self.calibration_value,
            "calibration_offset": self.calibration_offset,
            "sampling_rate": self.sampling_rate,
            "measurement_range": list(self.measurement_range),
            "uncertainty_percentage": self.uncertainty_percentage,
            "installation_date": self.installation_date.isoformat() if self.installation_date else None,
            "last_reading_time": self.last_reading_time.isoformat() if self.last_reading_time else None,
            "area_id": self.area_id,
            "description": self.description
        }


@dataclass
class AcousticSensorReading(SensorReading):
    frequency_band: str = "1Hz-20kHz"
    
    frequency_spectrum: Optional[Dict[float, float]] = None
    
    db_weighting: str = "A"
    
    peak_level: Optional[float] = None
    average_level: Optional[float] = None
    
    duration_seconds: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base.update({
            "frequency_band": self.frequency_band,
            "db_weighting": self.db_weighting,
            "peak_level": self.peak_level,
            "average_level": self.average_level,
            "duration_seconds": self.duration_seconds
        })
        return base


@dataclass
class DataQualityReport:
    report_id: str
    timestamp: datetime
    
    total_readings: int
    valid_readings: int
    
    quality_distribution: Dict[DataQuality, int]
    
    sensor_status_counts: Dict[SensorStatus, int]
    
    data_completeness: float
    data_timeliness: float
    
    anomalies_detected: List[str]
    
    recommendations: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_id": self.report_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "total_readings": self.total_readings,
            "valid_readings": self.valid_readings,
            "quality_distribution": {k.value: v for k, v in self.quality_distribution.items()},
            "sensor_status_counts": {k.value: v for k, v in self.sensor_status_counts.items()},
            "data_completeness": self.data_completeness,
            "data_timeliness": self.data_timeliness,
            "anomalies_detected": self.anomalies_detected,
            "recommendations": self.recommendations
        }


CHANGCHUN_KEY_AREAS: Dict[str, Dict[str, Any]] = {
    "hongqi_street": {
        "name": "红旗街商圈",
        "center": (43.8550, 125.2800, 0.0),
        "radius": 500.0,
        "description": "长春市核心商业区域，交通繁忙"
    },
    "nanhu_park": {
        "name": "南湖公园周边",
        "center": (43.8400, 125.3000, 0.0),
        "radius": 800.0,
        "description": "大型城市公园，居民区密集"
    },
    "renmin_square": {
        "name": "人民广场区域",
        "center": (43.8700, 125.3300, 0.0),
        "radius": 600.0,
        "description": "长春市政治文化中心，交通枢纽"
    },
    "jingyue": {
        "name": "净月开发区",
        "center": (43.8200, 125.4300, 0.0),
        "radius": 1000.0,
        "description": "教育科研、高档住宅区域"
    },
    "auto_factory": {
        "name": "汽车厂区",
        "center": (43.8600, 125.2400, 0.0),
        "radius": 1200.0,
        "description": "中国第一汽车集团所在地"
    }
}


def _generate_changchun_sensor_configs() -> List[Dict[str, Any]]:
    sensor_configs = []
    
    for area_id, area_info in CHANGCHUN_KEY_AREAS.items():
        center = area_info["center"]
        radius = area_info["radius"]
        
        num_acoustic = 8
        for i in range(num_acoustic):
            angle = 2 * math.pi * i / num_acoustic
            dist = radius * 0.5
            
            sensor_configs.append({
                "sensor_id": f"acoustic_{area_id}_{i:02d}",
                "sensor_type": SensorType.ACOUSTIC,
                "location": (
                    center[0] + dist * math.cos(angle),
                    center[1] + dist * math.sin(angle),
                    1.5
                ),
                "location_name": f"{area_info['name']} - 声学传感器{i+1}",
                "area_id": area_id,
                "sampling_rate": 10.0,
                "measurement_range": (30.0, 120.0),
                "unit": "dB",
                "db_weighting": "A"
            })
        
        num_multi = 4
        for i in range(num_multi):
            angle = 2 * math.pi * i / num_multi + math.pi / 4
            dist = radius * 0.3
            
            sensor_configs.append({
                "sensor_id": f"multi_{area_id}_{i:02d}",
                "sensor_type": SensorType.MULTI_PARAM,
                "location": (
                    center[0] + dist * math.cos(angle),
                    center[1] + dist * math.sin(angle),
                    2.0
                ),
                "location_name": f"{area_info['name']} - 多参数传感器{i+1}",
                "area_id": area_id,
                "sampling_rate": 1.0,
                "measures": ["temperature", "humidity", "wind_speed", "snow_depth", "ground_moisture"]
            })
    
    return sensor_configs


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class SensorDataManager:
    """
    传感器数据管理器
    负责传感器注册、数据接收、预处理和质量控制
    """
    
    def __init__(self):
        self.logger = get_logger("sensor_data_manager")
        
        self.settings = get_settings()
        
        self._sensors: Dict[str, SensorNode] = {}
        
        self._sensor_readings: Dict[str, deque] = {}
        
        self._max_readings_per_sensor: int = 10000
        
        self._data_callbacks: Dict[str, List[Callable]] = {}
        
        self._mock_mode: bool = True
        
        self._last_update: Optional[datetime] = None
        
        self._update_thread: Optional[threading.Thread] = None
        self._running: bool = False
        
        self._initialize_changchun_sensors()
        
        self.logger.info("SensorDataManager initialized")
    
    def _initialize_changchun_sensors(self):
        sensor_configs = _generate_changchun_sensor_configs()
        
        for config in sensor_configs:
            sensor = SensorNode(
                sensor_id=config["sensor_id"],
                location=config["location"],
                location_name=config.get("location_name", ""),
                sensor_type=config["sensor_type"],
                sampling_rate=config.get("sampling_rate", 1.0),
                measurement_range=config.get("measurement_range", (-float('inf'), float('inf'))),
                area_id=config.get("area_id", ""),
                installation_date=datetime.now()
            )
            
            self._sensors[sensor.sensor_id] = sensor
            self._sensor_readings[sensor.sensor_id] = deque(maxlen=self._max_readings_per_sensor)
        
        self.logger.info(f"Initialized {len(self._sensors)} sensors for Changchun")
    
    def register_sensor(self, sensor: SensorNode) -> bool:
        if sensor.sensor_id in self._sensors:
            self.logger.warning(f"Sensor {sensor.sensor_id} already registered")
            return False
        
        self._sensors[sensor.sensor_id] = sensor
        self._sensor_readings[sensor.sensor_id] = deque(maxlen=self._max_readings_per_sensor)
        
        self.logger.info(f"Registered sensor {sensor.sensor_id}")
        return True
    
    def unregister_sensor(self, sensor_id: str) -> bool:
        if sensor_id not in self._sensors:
            self.logger.warning(f"Sensor {sensor_id} not found")
            return False
        
        del self._sensors[sensor_id]
        del self._sensor_readings[sensor_id]
        
        self.logger.info(f"Unregistered sensor {sensor_id}")
        return True
    
    def get_sensor(self, sensor_id: str) -> Optional[SensorNode]:
        return self._sensors.get(sensor_id)
    
    def get_all_sensors(self) -> List[SensorNode]:
        return list(self._sensors.values())
    
    def get_sensors_by_area(self, area_id: str) -> List[SensorNode]:
        return [s for s in self._sensors.values() if s.area_id == area_id]
    
    def get_sensors_by_type(self, sensor_type: SensorType) -> List[SensorNode]:
        return [s for s in self._sensors.values() if s.sensor_type == sensor_type]
    
    def add_reading(self, reading: SensorReading) -> bool:
        sensor_id = reading.sensor_id
        
        if sensor_id not in self._sensors:
            self.logger.warning(f"Unknown sensor {sensor_id}")
            return False
        
        sensor = self._sensors[sensor_id]
        
        if sensor.status in [SensorStatus.OFFLINE, SensorStatus.MAINTENANCE]:
            self.logger.debug(f"Sensor {sensor_id} is {sensor.status.value}, skipping reading")
            return False
        
        calibrated_value = reading.value * sensor.calibration_value + sensor.calibration_offset
        reading.value = calibrated_value
        
        if reading.value < sensor.measurement_range[0] or reading.value > sensor.measurement_range[1]:
            reading.data_quality = DataQuality.INVALID
        elif reading.uncertainty and reading.uncertainty > 2 * sensor.uncertainty_percentage:
            reading.data_quality = DataQuality.FAIR
        else:
            reading.data_quality = DataQuality.GOOD
        
        sensor.last_reading_time = reading.timestamp
        
        if sensor_id in self._sensor_readings:
            self._sensor_readings[sensor_id].append(reading)
        
        self._trigger_callbacks(sensor_id, reading)
        
        return True
    
    def add_readings_batch(self, readings: List[SensorReading]) -> int:
        success_count = 0
        
        for reading in readings:
            if self.add_reading(reading):
                success_count += 1
        
        return success_count
    
    def get_latest_reading(self, sensor_id: str) -> Optional[SensorReading]:
        if sensor_id not in self._sensor_readings:
            return None
        
        readings = self._sensor_readings[sensor_id]
        if not readings:
            return None
        
        return readings[-1]
    
    def get_readings(
        self,
        sensor_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        max_count: int = 1000
    ) -> List[SensorReading]:
        if sensor_id not in self._sensor_readings:
            return []
        
        readings = list(self._sensor_readings[sensor_id])
        
        if start_time:
            readings = [r for r in readings if r.timestamp >= start_time]
        
        if end_time:
            readings = [r for r in readings if r.timestamp <= end_time]
        
        return readings[-max_count:]
    
    def get_all_latest_readings(self) -> Dict[str, Optional[SensorReading]]:
        return {
            sensor_id: self.get_latest_reading(sensor_id)
            for sensor_id in self._sensors
        }
    
    def generate_synthetic_reading(
        self,
        sensor_id: str,
        timestamp: Optional[datetime] = None
    ) -> Optional[SensorReading]:
        if sensor_id not in self._sensors:
            return None
        
        sensor = self._sensors[sensor_id]
        
        if timestamp is None:
            timestamp = datetime.now()
        
        base_value = self._generate_synthetic_value(sensor)
        
        noise = np.random.normal(0, 0.02 * (sensor.measurement_range[1] - sensor.measurement_range[0]))
        value = np.clip(
            base_value + noise,
            sensor.measurement_range[0],
            sensor.measurement_range[1]
        )
        
        reading = SensorReading(
            reading_id=f"r_{sensor_id}_{timestamp.timestamp():.0f}",
            sensor_id=sensor_id,
            sensor_type=sensor.sensor_type,
            timestamp=timestamp,
            value=float(value),
            unit=sensor.measurement_range[2] if len(sensor.measurement_range) > 2 else "unit",
            uncertainty=sensor.uncertainty_percentage,
            data_quality=DataQuality.GOOD
        )
        
        return reading
    
    def _generate_synthetic_value(self, sensor: SensorNode) -> float:
        area_id = sensor.area_id
        area_info = CHANGCHUN_KEY_AREAS.get(area_id, {})
        
        hour = datetime.now().hour
        month = datetime.now().month
        
        if sensor.sensor_type == SensorType.ACOUSTIC:
            is_rush_hour = (7 <= hour <= 9) or (17 <= hour <= 19)
            is_peak = is_rush_hour
            
            if area_id == "hongqi_street":
                base_noise = 75.0 if is_peak else 68.0
            elif area_id == "renmin_square":
                base_noise = 78.0 if is_peak else 70.0
            elif area_id == "auto_factory":
                base_noise = 72.0 if is_peak else 65.0
            elif area_id == "nanhu_park":
                base_noise = 60.0 if is_peak else 50.0
            elif area_id == "jingyue":
                base_noise = 58.0 if is_peak else 48.0
            else:
                base_noise = 65.0
            
            return base_noise
        
        elif sensor.sensor_type == SensorType.TEMPERATURE:
            if month in [12, 1, 2]:
                base_temp = -10.0
            elif month in [3, 4, 5]:
                base_temp = 10.0
            elif month in [6, 7, 8]:
                base_temp = 25.0
            else:
                base_temp = 12.0
            
            hour_temp_offset = 3.0 * math.sin((hour - 6) * math.pi / 12)
            
            return base_temp + hour_temp_offset
        
        elif sensor.sensor_type == SensorType.HUMIDITY:
            if month in [6, 7, 8]:
                base_humidity = 75.0
            elif month in [12, 1, 2]:
                base_humidity = 30.0
            else:
                base_humidity = 50.0
            
            return base_humidity
        
        elif sensor.sensor_type == SensorType.WIND_SPEED:
            if month in [3, 4, 5]:
                base_wind = 6.0
            else:
                base_wind = 3.0
            
            return base_wind
        
        elif sensor.sensor_type == SensorType.SNOW_DEPTH:
            if month in [12, 1, 2]:
                base_snow = 10.0 + 5.0 * np.random.random()
            elif month in [3, 4]:
                base_snow = 5.0 * max(0, (1 - (datetime.now().day / 30.0)))
            else:
                base_snow = 0.0
            
            return base_snow
        
        elif sensor.sensor_type == SensorType.GROUND_MOISTURE:
            if month in [6, 7, 8]:
                base_moisture = 60.0
            elif month in [3, 4]:
                base_moisture = 45.0
            else:
                base_moisture = 30.0
            
            return base_moisture
        
        else:
            return 50.0
    
    def update_mock_readings(self) -> int:
        if not self._mock_mode:
            return 0
        
        update_count = 0
        timestamp = datetime.now()
        
        for sensor_id in self._sensors:
            reading = self.generate_synthetic_reading(sensor_id, timestamp)
            if reading and self.add_reading(reading):
                update_count += 1
        
        self._last_update = timestamp
        
        return update_count
    
    def subscribe_to_sensor(
        self,
        sensor_id: str,
        callback: Callable[[SensorReading], None]
    ):
        if sensor_id not in self._data_callbacks:
            self._data_callbacks[sensor_id] = []
        
        self._data_callbacks[sensor_id].append(callback)
        
        self.logger.info(f"Subscribed callback to sensor {sensor_id}")
    
    def unsubscribe_from_sensor(
        self,
        sensor_id: str,
        callback: Callable
    ):
        if sensor_id in self._data_callbacks:
            if callback in self._data_callbacks[sensor_id]:
                self._data_callbacks[sensor_id].remove(callback)
    
    def _trigger_callbacks(self, sensor_id: str, reading: SensorReading):
        if sensor_id in self._data_callbacks:
            for callback in self._data_callbacks[sensor_id]:
                try:
                    callback(reading)
                except Exception as e:
                    self.logger.error(f"Callback error for sensor {sensor_id}: {str(e)}")
    
    def start_mock_updates(self, interval_seconds: float = 1.0):
        if self._running:
            self.logger.warning("Mock updates already running")
            return
        
        self._running = True
        
        def update_loop():
            import time
            while self._running:
                try:
                    count = self.update_mock_readings()
                    if count > 0:
                        self.logger.debug(f"Updated {count} mock readings")
                except Exception as e:
                    self.logger.error(f"Mock update error: {str(e)}")
                
                time.sleep(interval_seconds)
        
        self._update_thread = threading.Thread(target=update_loop, daemon=True)
        self._update_thread.start()
        
        self.logger.info(f"Started mock updates with interval {interval_seconds}s")
    
    def stop_mock_updates(self):
        self._running = False
        
        if self._update_thread:
            self._update_thread.join(timeout=5.0)
        
        self.logger.info("Stopped mock updates")
    
    def generate_data_quality_report(
        self,
        time_window_hours: float = 24.0
    ) -> DataQualityReport:
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=time_window_hours)
        
        total_readings = 0
        valid_readings = 0
        quality_distribution = {dq: 0 for dq in DataQuality}
        status_counts = {s: 0 for s in SensorStatus}
        anomalies = []
        
        for sensor_id, sensor in self._sensors.items():
            status_counts[sensor.status] += 1
            
            readings = self.get_readings(sensor_id, start_time)
            total_readings += len(readings)
            
            for reading in readings:
                quality_distribution[reading.data_quality] += 1
                
                if reading.data_quality != DataQuality.INVALID:
                    valid_readings += 1
                
                if reading.value < sensor.measurement_range[0] or reading.value > sensor.measurement_range[1]:
                    anomalies.append(f"Sensor {sensor_id}: reading {reading.value} out of range")
        
        data_completeness = valid_readings / total_readings if total_readings > 0 else 0.0
        data_timeliness = 0.9
        
        recommendations = []
        if status_counts.get(SensorStatus.OFFLINE, 0) > 0:
            recommendations.append(f"需要检查 {status_counts[SensorStatus.OFFLINE]} 个离线传感器")
        
        if quality_distribution.get(DataQuality.POOR, 0) + quality_distribution.get(DataQuality.INVALID, 0) > 10:
            recommendations.append("存在大量低质量数据，建议检查传感器校准状态")
        
        report = DataQualityReport(
            report_id=f"dq_report_{datetime.now().timestamp():.0f}",
            timestamp=datetime.now(),
            total_readings=total_readings,
            valid_readings=valid_readings,
            quality_distribution=quality_distribution,
            sensor_status_counts=status_counts,
            data_completeness=data_completeness,
            data_timeliness=data_timeliness,
            anomalies_detected=anomalies[:20],
            recommendations=recommendations
        )
        
        return report


def get_sensor_data_manager() -> SensorDataManager:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(SensorDataManager)
