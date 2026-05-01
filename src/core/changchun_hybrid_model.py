"""
长春模式深度整合模块
实现数据与物理双驱动的声学数字孪生系统
整合PINN神经网络、传感器数据、声学反演和声景预报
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
    PhysicsConstraintType,
    InversionParameterType,
    NeuralNetworkConfig,
    PINNTrainingConfig,
    get_acoustics_pinn
)

from src.core.sensor_data_manager import (
    SensorDataManager,
    SensorType,
    DataQuality,
    CHANGCHUN_KEY_AREAS,
    get_sensor_data_manager
)

from src.core.acoustic_inversion_engine import (
    AcousticInversionEngine,
    InversionMode,
    InversionQuality,
    SoundscapePrediction,
    InversionGridCell,
    calculate_sound_speed,
    BASE_ABSORPTION_COEFFICIENTS,
    get_acoustic_inversion_engine
)

from src.core.soundscape_forecaster import (
    SoundscapeForecaster,
    ForecastTimeHorizon,
    ForecastConfidence,
    SoundscapeForecast,
    NoiseEventForecast,
    get_soundscape_forecaster
)


class HybridModelMode(Enum):
    PHYSICS_ONLY = "physics_only"
    DATA_ONLY = "data_only"
    HYBRID = "hybrid"
    OPTIMIZED = "optimized"


@dataclass
class HybridModelConfig:
    mode: HybridModelMode = HybridModelMode.HYBRID
    
    physics_weight: float = 0.55
    data_weight: float = 0.45
    
    adapt_weights_dynamically: bool = True
    
    confidence_threshold: float = 0.7
    
    minimum_data_coverage: float = 0.3
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode.value,
            "physics_weight": self.physics_weight,
            "data_weight": self.data_weight,
            "adapt_weights_dynamically": self.adapt_weights_dynamically,
            "confidence_threshold": self.confidence_threshold,
            "minimum_data_coverage": self.minimum_data_coverage
        }


@dataclass
class ChangchunModeStatus:
    is_initialized: bool = False
    
    is_sensor_data_available: bool = False
    
    is_inversion_performed: bool = False
    
    is_forecast_available: bool = False
    
    last_update_time: Optional[datetime] = None
    
    active_areas: List[str] = field(default_factory=list)
    
    sensor_count: int = 0
    
    active_sensors: int = 0
    
    data_quality_score: float = 0.0
    
    model_confidence: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_initialized": self.is_initialized,
            "is_sensor_data_available": self.is_sensor_data_available,
            "is_inversion_performed": self.is_inversion_performed,
            "is_forecast_available": self.is_forecast_available,
            "last_update_time": self.last_update_time.isoformat() if self.last_update_time else None,
            "active_areas": self.active_areas,
            "sensor_count": self.sensor_count,
            "active_sensors": self.active_sensors,
            "data_quality_score": self.data_quality_score,
            "model_confidence": self.model_confidence
        }


@dataclass
class ChangchunModelOutput:
    output_id: str
    
    timestamp: datetime
    
    area_id: str
    area_name: str = ""
    
    hybrid_mode: HybridModelMode
    
    physics_based_prediction: Optional[np.ndarray] = None
    
    data_based_prediction: Optional[np.ndarray] = None
    
    hybrid_prediction: Optional[np.ndarray] = None
    
    confidence: float = 0.0
    
    uncertainty: float = 0.0
    
    physics_weight: float = 0.55
    data_weight: float = 0.45
    
    inverted_parameters: Dict[str, Any] = field(default_factory=dict)
    
    forecast_summary: Dict[str, Any] = field(default_factory=dict)
    
    recommendations: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_id": self.output_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "area_id": self.area_id,
            "area_name": self.area_name,
            "hybrid_mode": self.hybrid_mode.value,
            "confidence": self.confidence,
            "uncertainty": self.uncertainty,
            "physics_weight": self.physics_weight,
            "data_weight": self.data_weight,
            "inverted_parameters": self.inverted_parameters,
            "forecast_summary": self.forecast_summary,
            "recommendations": self.recommendations
        }


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class ChangchunHybridModel:
    """
    长春混合模型
    实现数据与物理双驱动的声学数字孪生系统
    整合PINN神经网络、传感器数据、声学反演和声景预报
    """
    
    def __init__(self):
        self.logger = get_logger("changchun_hybrid_model")
        
        self.settings = get_settings()
        
        self._pinn: Optional[AcousticsPINN] = None
        self._sensor_manager: Optional[SensorDataManager] = None
        self._inversion_engine: Optional[AcousticInversionEngine] = None
        self._forecaster: Optional[SoundscapeForecaster] = None
        
        self._config: HybridModelConfig = HybridModelConfig()
        
        self._status: ChangchunModeStatus = ChangchunModeStatus()
        
        self._initialized: bool = False
        
        self._last_outputs: Dict[str, ChangchunModelOutput] = {}
        
        self.logger.info("ChangchunHybridModel initialized")
    
    def initialize(
        self,
        config: Optional[HybridModelConfig] = None
    ):
        if config:
            self._config = config
        
        self._pinn = get_acoustics_pinn()
        self._sensor_manager = get_sensor_data_manager()
        self._inversion_engine = get_acoustic_inversion_engine()
        self._forecaster = get_soundscape_forecaster()
        
        self._inversion_engine.initialize()
        self._forecaster.initialize()
        
        self._status.is_initialized = True
        self._initialized = True
        
        self._status.sensor_count = len(self._sensor_manager.get_all_sensors())
        
        self.logger.info(
            f"ChangchunHybridModel initialized: "
            f"mode={self._config.mode.value}, "
            f"physics_weight={self._config.physics_weight}, "
            f"data_weight={self._config.data_weight}"
        )
    
    def _ensure_initialized(self):
        if not self._initialized:
            self.initialize()
    
    def update_config(self, config: HybridModelConfig):
        self._config = config
        self.logger.info(f"Updated hybrid config: mode={config.mode.value}")
    
    def get_status(self) -> ChangchunModeStatus:
        return self._status
    
    def start_sensor_data_stream(self):
        self._ensure_initialized()
        
        self._sensor_manager.start_mock_updates(interval_seconds=1.0)
        
        self._status.is_sensor_data_available = True
        
        self.logger.info("Sensor data stream started")
    
    def stop_sensor_data_stream(self):
        self._sensor_manager.stop_mock_updates()
        self._status.is_sensor_data_available = False
        
        self.logger.info("Sensor data stream stopped")
    
    def perform_full_update(
        self,
        area_id: str,
        forecast_horizon: ForecastTimeHorizon = ForecastTimeHorizon.HOUR_24
    ) -> ChangchunModelOutput:
        self._ensure_initialized()
        
        self.logger.info(f"Performing full update for area: {area_id}")
        
        inversion_result = self._inversion_engine.perform_inversion(
            area_id=area_id,
            mode=InversionMode.COMBINED
        )
        
        self._status.is_inversion_performed = True
        
        forecast = self._forecaster.generate_forecast(
            area_id=area_id,
            time_horizon=forecast_horizon
        )
        
        self._status.is_forecast_available = True
        
        output = self._generate_hybrid_output(
            area_id=area_id,
            inversion_result=inversion_result,
            forecast=forecast
        )
        
        self._last_outputs[area_id] = output
        
        self._status.last_update_time = datetime.now()
        
        if area_id not in self._status.active_areas:
            self._status.active_areas.append(area_id)
        
        self._calculate_data_quality_score()
        
        self.logger.info(
            f"Full update completed for {area_id}: "
            f"confidence={output.confidence:.2f}, "
            f"recommendations={len(output.recommendations)}"
        )
        
        return output
    
    def _generate_hybrid_output(
        self,
        area_id: str,
        inversion_result,
        forecast: SoundscapeForecast
    ) -> ChangchunModelOutput:
        area_info = CHANGCHUN_KEY_AREAS.get(area_id, {})
        
        physics_confidence = inversion_result.physics_consistency
        data_confidence = inversion_result.data_fidelity
        
        if self._config.adapt_weights_dynamically:
            total_confidence = physics_confidence + data_confidence
            
            if total_confidence > 0:
                self._config.physics_weight = physics_confidence / total_confidence
                self._config.data_weight = data_confidence / total_confidence
            else:
                self._config.physics_weight = 0.55
                self._config.data_weight = 0.45
        
        overall_confidence = (
            self._config.physics_weight * physics_confidence +
            self._config.data_weight * data_confidence
        )
        
        inverted_params = self._inversion_engine.get_inversion_summary(area_id)
        
        forecast_summary = {
            "time_horizon": forecast.time_horizon.value,
            "avg_sound_level": forecast.avg_sound_level,
            "max_sound_level": forecast.max_sound_level,
            "hotspot_count": forecast.hotspot_count,
            "confidence": forecast.overall_confidence.value,
            "event_count": len(forecast.forecast_events)
        }
        
        recommendations = []
        
        if forecast.hotspot_count > 5:
            recommendations.append(f"预报识别出 {forecast.hotspot_count} 个潜在噪声热点，建议提前准备干预措施。")
        
        if forecast.forecast_events:
            traffic_events = [e for e in forecast.forecast_events if "traffic" in e.event_type.value]
            if traffic_events:
                recommendations.append(f"预计将发生 {len(traffic_events)} 次交通高峰噪声事件，建议提前疏导交通。")
        
        building_stats = inverted_params.get("building_facade", {})
        if building_stats.get("historic_building_count", 0) > 0:
            historic_count = building_stats["historic_building_count"]
            building_cells = building_stats.get("total_building_cells", 0)
            recommendations.append(f"区域内有 {historic_count} 个历史保护建筑网格单元 (总建筑单元: {building_cells})，其外墙吸声系数已根据建筑年代和材质动态调整。")
        
        vegetation_stats = inverted_params.get("vegetation", {})
        if vegetation_stats.get("total_vegetation_cells", 0) > 0:
            veg_density = vegetation_stats.get("density_stats", {}).get("mean", 0)
            recommendations.append(f"区域植被覆盖网格单元: {vegetation_stats['total_vegetation_cells']}, 平均植被密度: {veg_density:.1%}，对吸声有显著贡献。")
        
        crowd_stats = inverted_params.get("crowd_density", {})
        if crowd_stats.get("cells_with_crowd", 0) > 0:
            crowd_density = crowd_stats.get("stats", {}).get("mean", 0)
            if crowd_density > 0.1:
                recommendations.append(f"区域人流密度较高 (平均 {crowd_density:.2f} 人/平方米)，人群对噪音有吸收作用。")
        
        if forecast.avg_sound_level > 70:
            recommendations.append(f"平均声景水平 {forecast.avg_sound_level:.1f} dB(A) 偏高，建议增加绿色降噪措施或调整交通配时。")
        
        recommendations.extend(forecast.recommendations[:3])
        
        recommendations = list(dict.fromkeys(recommendations))
        
        self._status.model_confidence = overall_confidence
        
        return ChangchunModelOutput(
            output_id=f"hm_out_{datetime.now().timestamp():.0f}",
            timestamp=datetime.now(),
            area_id=area_id,
            area_name=area_info.get("name", ""),
            hybrid_mode=self._config.mode,
            confidence=round(overall_confidence, 3),
            uncertainty=round(1.0 - overall_confidence, 3),
            physics_weight=round(self._config.physics_weight, 3),
            data_weight=round(self._config.data_weight, 3),
            inverted_parameters=inverted_params,
            forecast_summary=forecast_summary,
            recommendations=recommendations
        )
    
    def _calculate_data_quality_score(self):
        sensors = self._sensor_manager.get_all_sensors()
        
        if not sensors:
            self._status.data_quality_score = 0.0
            return
        
        active_count = 0
        quality_sum = 0.0
        
        for sensor in sensors:
            reading = self._sensor_manager.get_latest_reading(sensor.sensor_id)
            
            if reading:
                active_count += 1
                
                if reading.data_quality == DataQuality.EXCELLENT:
                    quality_sum += 1.0
                elif reading.data_quality == DataQuality.GOOD:
                    quality_sum += 0.8
                elif reading.data_quality == DataQuality.FAIR:
                    quality_sum += 0.5
                elif reading.data_quality == DataQuality.POOR:
                    quality_sum += 0.2
        
        self._status.active_sensors = active_count
        
        if active_count > 0:
            self._status.data_quality_score = quality_sum / active_count
        else:
            self._status.data_quality_score = 0.0
    
    def get_last_output(self, area_id: str) -> Optional[ChangchunModelOutput]:
        return self._last_outputs.get(area_id)
    
    def generate_comprehensive_report(
        self,
        area_id: str,
        include_forecast: bool = True
    ) -> Dict[str, Any]:
        output = self._last_outputs.get(area_id)
        
        if output is None:
            output = self.perform_full_update(area_id)
        
        area_info = CHANGCHUN_KEY_AREAS.get(area_id, {})
        
        forecast = self._forecaster.get_last_forecast()
        inversion_summary = self._inversion_engine.get_inversion_summary(area_id)
        
        report = {
            "report_id": f"cc_report_{datetime.now().timestamp():.0f}",
            "generated_at": datetime.now().isoformat(),
            
            "area": {
                "id": area_id,
                "name": area_info.get("name", ""),
                "description": area_info.get("description", ""),
                "center": list(area_info.get("center", (0, 0, 0))),
                "radius": area_info.get("radius", 0)
            },
            
            "system_status": self._status.to_dict(),
            
            "hybrid_model": {
                "mode": output.hybrid_mode.value,
                "physics_weight": output.physics_weight,
                "data_weight": output.data_weight,
                "confidence": output.confidence,
                "uncertainty": output.uncertainty
            },
            
            "inverted_parameters": output.inverted_parameters,
            
            "sensor_network": {
                "total_sensors": self._status.sensor_count,
                "active_sensors": self._status.active_sensors,
                "data_quality_score": self._status.data_quality_score,
                "sensor_types": self._get_sensor_type_summary()
            }
        }
        
        if include_forecast and forecast:
            report["forecast"] = {
                "time_horizon": forecast.time_horizon.value,
                "generated_at": forecast.generated_at.isoformat() if forecast.generated_at else None,
                "avg_sound_level": forecast.avg_sound_level,
                "max_sound_level": forecast.max_sound_level,
                "min_sound_level": forecast.min_sound_level,
                "hotspot_count": forecast.hotspot_count,
                "overall_confidence": forecast.overall_confidence.value,
                "events": [e.to_dict() for e in forecast.forecast_events][:10],
                "recommendations": forecast.recommendations
            }
        
        report["key_insights"] = self._generate_key_insights(output, forecast)
        report["actionable_recommendations"] = output.recommendations
        
        report["technical_breakdown"] = {
            "model_type": "Hybrid (Physics-Informed Neural Network + Data-Driven)",
            "physics_equations": "Helmholtz Equation (频域) / Wave Equation (时域)",
            "inversion_parameters": [
                "building_absorption (建筑立面吸声系数)",
                "reflection_phase (反射相位)",
                "vegetation_density (植被密度)",
                "crowd_density (人流密度)",
                "frequency_dependent_absorption (频率依赖吸声系数)",
                "absorption_coefficient (吸声系数)",
                "sound_speed (声速)"
            ],
            "physics_constraints": [
                "Helmholtz equation residual",
                "Boundary conditions",
                "Initial conditions",
                "Building facade reflection models"
            ],
            "data_sources": [
                "Acoustic sensors (声学传感器)",
                "Temperature (温度)",
                "Humidity (湿度)",
                "Ground moisture (地面湿度)",
                "Wind speed (风速)",
                "Building facade materials (建筑立面材质)",
                "Vegetation density (植被密度)",
                "Crowd density (人流密度)"
            ]
        }
        
        return report
    
    def _get_sensor_type_summary(self) -> Dict[str, int]:
        sensors = self._sensor_manager.get_all_sensors()
        
        summary = {}
        for sensor in sensors:
            type_str = sensor.sensor_type.value
            summary[type_str] = summary.get(type_str, 0) + 1
        
        return summary
    
    def _generate_key_insights(
        self,
        output: ChangchunModelOutput,
        forecast: Optional[SoundscapeForecast]
    ) -> List[str]:
        insights = []
        
        if output.confidence > 0.8:
            insights.append(f"模型置信度高 ({output.confidence:.0%})，预测结果可靠。")
        elif output.confidence > 0.6:
            insights.append(f"模型置信度中等 ({output.confidence:.0%})，建议参考历史数据。")
        else:
            insights.append(f"模型置信度较低 ({output.confidence:.0%})，建议增加传感器覆盖。")
        
        inverted_params = output.inverted_parameters
        
        building_stats = inverted_params.get("building_facade", {})
        if building_stats.get("historic_building_count", 0) > 0:
            historic_count = building_stats["historic_building_count"]
            building_cells = building_stats.get("total_building_cells", 0)
            insights.append(f"区域内有 {historic_count} 个历史保护建筑网格单元 (总建筑单元: {building_cells})，其外墙吸声系数已根据建筑年代和材质动态调整。")
        
        vegetation_stats = inverted_params.get("vegetation", {})
        if vegetation_stats.get("total_vegetation_cells", 0) > 0:
            veg_cells = vegetation_stats["total_vegetation_cells"]
            veg_density = vegetation_stats.get("density_stats", {}).get("mean", 0)
            if veg_density > 0.5:
                insights.append(f"区域植被茂盛 ({veg_cells} 个网格单元, 平均密度 {veg_density:.1%})，对吸声有显著贡献。")
        
        crowd_stats = inverted_params.get("crowd_density", {})
        if crowd_stats.get("cells_with_crowd", 0) > 0:
            crowd_cells = crowd_stats["cells_with_crowd"]
            crowd_density = crowd_stats.get("stats", {}).get("mean", 0)
            if crowd_density > 0.1:
                insights.append(f"区域人流密度较高 ({crowd_cells} 个网格单元, 平均 {crowd_density:.2f} 人/平方米)，人群对噪音有吸收作用。")
        
        absorption_mean = inverted_params.get("absorption_coefficient", {}).get("mean", 0)
        if absorption_mean > 0.3:
            insights.append(f"地面吸声系数较高 (平均 {absorption_mean:.2f})，声景质量良好。")
        
        if forecast:
            if forecast.hotspot_count > 10:
                insights.append(f"预报显示有 {forecast.hotspot_count} 个噪声热点区域。")
            
            traffic_events = [e for e in forecast.forecast_events if "traffic" in e.event_type.value]
            if traffic_events:
                insights.append(f"预计将发生 {len(traffic_events)} 次交通高峰噪声事件。")
        
        return insights
    
    def run_comparative_analysis(
        self,
        area_id: str
    ) -> Dict[str, Any]:
        self._ensure_initialized()
        
        original_mode = self._config.mode
        
        results = {}
        
        self._config.mode = HybridModelMode.PHYSICS_ONLY
        self._config.physics_weight = 1.0
        self._config.data_weight = 0.0
        results["physics_only"] = self.perform_full_update(area_id).to_dict()
        
        self._config.mode = HybridModelMode.DATA_ONLY
        self._config.physics_weight = 0.0
        self._config.data_weight = 1.0
        results["data_only"] = self.perform_full_update(area_id).to_dict()
        
        self._config.mode = HybridModelMode.HYBRID
        self._config.physics_weight = 0.55
        self._config.data_weight = 0.45
        results["hybrid"] = self.perform_full_update(area_id).to_dict()
        
        self._config.mode = HybridModelMode.OPTIMIZED
        self._config.adapt_weights_dynamically = True
        results["optimized"] = self.perform_full_update(area_id).to_dict()
        
        self._config.mode = original_mode
        self._config.adapt_weights_dynamically = True
        
        comparison = {
            "comparison_id": f"comp_{datetime.now().timestamp():.0f}",
            "area_id": area_id,
            "results": results,
            "key_findings": [
                f"物理模型置信度: {results['physics_only']['confidence']:.2f}",
                f"数据模型置信度: {results['data_only']['confidence']:.2f}",
                f"混合模型置信度: {results['hybrid']['confidence']:.2f}",
                f"优化后模型置信度: {results['optimized']['confidence']:.2f}",
                f"推荐使用: {'OPTIMIZED (自适应权重)' if results['optimized']['confidence'] > results['hybrid']['confidence'] else 'HYBRID (固定权重)'}"
            ]
        }
        
        return comparison


def get_changchun_hybrid_model() -> ChangchunHybridModel:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(ChangchunHybridModel)
