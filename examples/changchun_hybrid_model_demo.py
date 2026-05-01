"""
长春模式深度优化 - 完整使用示例
基于物理信息神经网络（PINN）的声学反演算法
实现数据与物理双驱动的声景预报

核心功能：
1. PINN神经网络 - 物理约束 + 数据约束
2. 传感器数据接口 - 实时数据回传
3. 声学反演 - 积雪分布、吸声系数反演
4. 声景预报 - 像天气预报一样精准
5. 混合模型 - 数据与物理双驱动
"""

from datetime import datetime, timedelta
import numpy as np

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
    SensorStatus,
    DataQuality,
    CHANGCHUN_KEY_AREAS,
    get_sensor_data_manager
)

from src.core.acoustic_inversion_engine import (
    AcousticInversionEngine,
    InversionMode,
    InversionQuality,
    InversionGridCell,
    SoundscapePrediction,
    calculate_sound_speed,
    calculate_snow_reflection,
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

from src.core.changchun_hybrid_model import (
    ChangchunHybridModel,
    HybridModelMode,
    HybridModelConfig,
    ChangchunModelOutput,
    get_changchun_hybrid_model
)


def demo_pin_nn_architecture():
    """
    演示1: PINN神经网络架构
    展示物理信息神经网络的基础配置
    """
    
    print("\n" + "="*80)
    print("演示1: PINN神经网络架构")
    print("="*80)
    
    pinn = get_acoustics_pinn()
    
    network_config = NeuralNetworkConfig(
        input_dim=3,
        output_dim=1,
        hidden_layers=6,
        hidden_units=128,
        activation="tanh",
        use_skip_connection=True,
        use_batch_norm=False
    )
    
    training_config = PINNTrainingConfig(
        epochs=5000,
        learning_rate=1e-4,
        physics_weight=1.0,
        data_weight=1.0,
        regularization_weight=1e-5
    )
    
    pinn.initialize(network_config, training_config)
    
    domain_min = (43.80, 125.20, 0.0)
    domain_max = (43.90, 125.40, 50.0)
    
    pinn.set_domain(
        domain_min=domain_min,
        domain_max=domain_max,
        num_colocation_points=5000,
        num_boundary_points=1000
    )
    
    pinn.add_physics_constraint(
        constraint_type=PhysicsConstraintType.HELMHOLTZ,
        weight=1.0,
        frequency=1000.0,
        wave_speed=343.0
    )
    
    pinn.add_physics_constraint(
        constraint_type=PhysicsConstraintType.BOUNDARY_CONDITION,
        weight=0.5
    )
    
    pinn.add_inversion_parameter(
        param_type=InversionParameterType.SNOW_DISTRIBUTION,
        param_id="snow_depth",
        initial_value=5.0,
        min_value=0.0,
        max_value=30.0,
        is_space_varying=True
    )
    
    pinn.add_inversion_parameter(
        param_type=InversionParameterType.ABSORPTION_COEFFICIENT,
        param_id="ground_absorption",
        initial_value=0.1,
        min_value=0.01,
        max_value=0.95,
        is_space_varying=True
    )
    
    print(f"\n网络配置:")
    print(f"  输入维度: {network_config.input_dim}")
    print(f"  隐藏层数: {network_config.hidden_layers}")
    print(f"  每层层数: {network_config.hidden_units}")
    print(f"  激活函数: {network_config.activation}")
    print(f"  跳跃连接: {'是' if network_config.use_skip_connection else '否'}")
    
    print(f"\n训练配置:")
    print(f"  训练轮数: {training_config.epochs}")
    print(f"  学习率: {training_config.learning_rate}")
    print(f"  物理权重: {training_config.physics_weight}")
    print(f"  数据权重: {training_config.data_weight}")
    
    print(f"\n物理约束:")
    for constraint in pinn.physics_constraints:
        print(f"  - {constraint.constraint_type.value}: 权重={constraint.weight}")
    
    print(f"\n反演参数:")
    for param_id, param in pinn.inversion_parameters.items():
        print(f"  - {param_id}: 类型={param.param_type.value}, 初始值={param.initial_value}, 范围=[{param.min_value}, {param.max_value}]")


def demo_sensor_data_manager():
    """
    演示2: 传感器数据管理
    展示传感器网络配置、数据接收和质量控制
    """
    
    print("\n" + "="*80)
    print("演示2: 传感器数据管理")
    print("="*80)
    
    sensor_manager = get_sensor_data_manager()
    
    print(f"\n传感器网络概览:")
    print(f"  总传感器数: {len(sensor_manager.get_all_sensors())}")
    
    for area_id, area_info in CHANGCHUN_KEY_AREAS.items():
        area_sensors = sensor_manager.get_sensors_by_area(area_id)
        print(f"\n  {area_info['name']}: {len(area_sensors)} 个传感器")
        
        acoustic_sensors = [s for s in area_sensors if s.sensor_type == SensorType.ACOUSTIC]
        multi_sensors = [s for s in area_sensors if s.sensor_type == SensorType.MULTI_PARAM]
        
        print(f"    - 声学传感器: {len(acoustic_sensors)}")
        print(f"    - 多参数传感器: {len(multi_sensors)}")
    
    print(f"\n传感器类型分布:")
    for sensor_type in SensorType:
        sensors = sensor_manager.get_sensors_by_type(sensor_type)
        if sensors:
            print(f"  {sensor_type.value}: {len(sensors)}")
    
    print(f"\n启动模拟数据流...")
    sensor_manager.start_mock_updates(interval_seconds=0.1)
    
    import time
    time.sleep(0.5)
    
    print(f"\n最新读数示例:")
    latest_readings = sensor_manager.get_all_latest_readings()
    
    count = 0
    for sensor_id, reading in latest_readings.items():
        if reading and count < 5:
            sensor = sensor_manager.get_sensor(sensor_id)
            if sensor:
                print(f"\n  传感器 {sensor_id}:")
                print(f"    位置: {sensor.location}")
                print(f"    类型: {sensor.sensor_type.value}")
                print(f"    数值: {reading.value:.2f} {reading.unit}")
                print(f"    质量: {reading.data_quality.value}")
                print(f"    时间: {reading.timestamp}")
                count += 1
    
    print(f"\n生成数据质量报告...")
    dq_report = sensor_manager.generate_data_quality_report(time_window_hours=1.0)
    
    print(f"  总读数: {dq_report.total_readings}")
    print(f"  有效读数: {dq_report.valid_readings}")
    print(f"  数据完整度: {dq_report.data_completeness:.1%}")
    
    print(f"\n  质量分布:")
    for quality, count in dq_report.quality_distribution.items():
        if count > 0:
            print(f"    {quality.value}: {count}")
    
    if dq_report.recommendations:
        print(f"\n  建议:")
        for rec in dq_report.recommendations:
            print(f"    - {rec}")
    
    sensor_manager.stop_mock_updates()


def demo_acoustic_inversion():
    """
    演示3: 声学反演
    展示未知参数动态修正（积雪分布、吸声系数）
    """
    
    print("\n" + "="*80)
    print("演示3: 声学反演 - 未知参数动态修正")
    print("="*80)
    
    inversion_engine = get_acoustic_inversion_engine()
    sensor_manager = get_sensor_data_manager()
    
    inversion_engine.initialize()
    
    area_id = "hongqi_street"
    area_info = CHANGCHUN_KEY_AREAS[area_id]
    
    print(f"\n目标区域: {area_info['name']}")
    print(f"  中心坐标: {area_info['center']}")
    print(f"  覆盖半径: {area_info['radius']}m")
    print(f"  描述: {area_info['description']}")
    
    print(f"\n设置反演网格...")
    grid_cells = inversion_engine.setup_inversion_grid(
        area_id=area_id,
        grid_resolution=(50.0, 50.0, 2.0)
    )
    
    print(f"  网格单元数: {len(grid_cells)}")
    
    sample_cell = grid_cells[0] if grid_cells else None
    if sample_cell:
        print(f"\n示例网格单元:")
        print(f"  ID: {sample_cell.cell_id}")
        print(f"  中心坐标: {sample_cell.center}")
        print(f"  网格索引: {sample_cell.grid_index}")
        print(f"  地面类型: {sample_cell.ground_type}")
        print(f"  初始吸声系数: {sample_cell.absorption_coefficient}")
        print(f"  初始积雪深度: {sample_cell.snow_depth}cm")
        print(f"  初始声速: {sample_cell.sound_speed}m/s")
    
    print(f"\n启动传感器数据流...")
    sensor_manager.start_mock_updates(interval_seconds=0.1)
    import time
    time.sleep(0.5)
    
    print(f"\n执行声学反演...")
    print(f"  反演模式: 联合反演 (积雪分布 + 吸声系数 + 声速)")
    
    inversion_result = inversion_engine.perform_inversion(
        area_id=area_id,
        mode=InversionMode.COMBINED,
        time_window_hours=1.0
    )
    
    print(f"\n反演结果概览:")
    print(f"  结果ID: {inversion_result.result_id}")
    print(f"  区域: {inversion_result.area_id}")
    print(f"  模式: {inversion_result.mode.value}")
    print(f"  时间戳: {inversion_result.timestamp}")
    
    print(f"\n质量评估:")
    print(f"  整体质量: {inversion_result.overall_quality.value}")
    print(f"  传感器覆盖: {inversion_result.sensor_coverage:.1%}")
    print(f"  传感器数量: {inversion_result.sensor_count}")
    print(f"  物理一致性: {inversion_result.physics_consistency:.1%}")
    print(f"  数据保真度: {inversion_result.data_fidelity:.1%}")
    
    print(f"\n反演参数统计:")
    summary = inversion_engine.get_inversion_summary(area_id)
    
    if "snow_depth" in summary:
        snow_stats = summary["snow_depth"]
        print(f"\n  积雪深度 (cm):")
        print(f"    最小值: {snow_stats.get('min', 0):.2f}")
        print(f"    最大值: {snow_stats.get('max', 0):.2f}")
        print(f"    平均值: {snow_stats.get('mean', 0):.2f}")
        print(f"    标准差: {snow_stats.get('std', 0):.2f}")
    
    if "absorption_coefficient" in summary:
        abs_stats = summary["absorption_coefficient"]
        print(f"\n  吸声系数 (α):")
        print(f"    最小值: {abs_stats.get('min', 0):.4f}")
        print(f"    最大值: {abs_stats.get('max', 0):.4f}")
        print(f"    平均值: {abs_stats.get('mean', 0):.4f}")
        print(f"    标准差: {abs_stats.get('std', 0):.4f}")
    
    if "sound_speed" in summary:
        speed_stats = summary["sound_speed"]
        print(f"\n  声速 (m/s):")
        print(f"    最小值: {speed_stats.get('min', 0):.2f}")
        print(f"    最大值: {speed_stats.get('max', 0):.2f}")
        print(f"    平均值: {speed_stats.get('mean', 0):.2f}")
        print(f"    标准差: {speed_stats.get('std', 0):.2f}")
    
    print(f"\n网格单元质量分布:")
    quality_counts = {}
    for cell in inversion_result.grid_cells:
        quality = cell.inversion_quality.value
        quality_counts[quality] = quality_counts.get(quality, 0) + 1
    
    for quality, count in quality_counts.items():
        print(f"  {quality}: {count} 个单元")
    
    print(f"\n声学特性计算示例:")
    
    temp = 8.0
    humidity = 55.0
    
    sound_speed = calculate_sound_speed(temp, humidity)
    print(f"\n  温度={temp}°C, 湿度={humidity}%:")
    print(f"    计算声速: {sound_speed:.2f} m/s")
    
    snow_depth = 5.0
    frequency = 1000.0
    temp_snow = 0.0
    
    snow_reflection = calculate_snow_reflection(snow_depth, frequency, temp_snow)
    print(f"\n  积雪深度={snow_depth}cm, 频率={frequency}Hz, 温度={temp_snow}°C:")
    print(f"    反射系数: {snow_reflection:.4f}")
    print(f"    吸声系数: {1 - snow_reflection:.4f}")
    
    sensor_manager.stop_mock_updates()


def demo_soundscape_forecasting():
    """
    演示4: 声景预报
    展示像天气预报一样的精准声景预报
    """
    
    print("\n" + "="*80)
    print("演示4: 声景预报 - 数据与物理双驱动")
    print("="*80)
    
    forecaster = get_soundscape_forecaster()
    sensor_manager = get_sensor_data_manager()
    inversion_engine = get_acoustic_inversion_engine()
    
    forecaster.initialize()
    inversion_engine.initialize()
    
    area_id = "hongqi_street"
    area_info = CHANGCHUN_KEY_AREAS[area_id]
    
    print(f"\n预报区域: {area_info['name']}")
    
    print(f"\n启动传感器数据流...")
    sensor_manager.start_mock_updates(interval_seconds=0.1)
    import time
    time.sleep(0.5)
    
    print(f"\n执行声学反演 (为预报准备)...")
    inversion_engine.perform_inversion(area_id=area_id, mode=InversionMode.COMBINED)
    
    print(f"\n生成24小时声景预报...")
    forecast = forecaster.generate_forecast(
        area_id=area_id,
        time_horizon=ForecastTimeHorizon.HOUR_24
    )
    
    print(f"\n预报概览:")
    print(f"  预报ID: {forecast.forecast_id}")
    print(f"  生成时间: {forecast.generated_at}")
    print(f"  预报区域: {forecast.area_name} ({forecast.area_id})")
    print(f"  时间跨度: {forecast.time_horizon.value}")
    
    print(f"\n声景统计:")
    print(f"  平均声级: {forecast.avg_sound_level:.1f} dB(A)")
    print(f"  最大声级: {forecast.max_sound_level:.1f} dB(A)")
    print(f"  最小声级: {forecast.min_sound_level:.1f} dB(A)")
    print(f"  热点评数: {forecast.hotspot_count}")
    
    print(f"\n模型置信度: {forecast.overall_confidence.value}")
    print(f"\n双驱动贡献:")
    print(f"  物理模型贡献: {forecast.model_driven_contribution:.1%}")
    print(f"  数据模型贡献: {forecast.data_driven_contribution:.1%}")
    print(f"  物理一致性分数: {forecast.physics_consistency_score:.1%}")
    print(f"  数据保真度分数: {forecast.data_fidelity_score:.1%}")
    
    print(f"\n预报噪声事件:")
    for event in forecast.forecast_events:
        print(f"\n  事件ID: {event.event_id}")
        print(f"    类型: {event.event_type.value}")
        print(f"    开始时间: {event.start_time}")
        print(f"    结束时间: {event.end_time}")
        print(f"    预计声级: {event.expected_level_dba:.1f} dB(A)")
        print(f"    置信度: {event.confidence.value}")
        
        if event.mitigating_actions:
            print(f"\n    缓解措施建议:")
            for action in event.mitigating_actions:
                print(f"      - {action}")
    
    print(f"\n预报示例点:")
    sample_points = forecast.forecast_points[:5]
    for point in sample_points:
        print(f"\n  位置: {point.location}")
        print(f"    时间: {point.time}")
        print(f"    预报声级: {point.sound_level_dba:.1f} dB(A)")
        print(f"    置信区间: [{point.lower_bound_dba:.1f}, {point.upper_bound_dba:.1f}] dB(A)")
        print(f"    置信度: {point.confidence.value}")
        
        if point.is_hotspot:
            print(f"    ⚠️ 热点区域! 严重程度: {point.hotspot_severity}")
        
        if point.contributing_factors:
            print(f"\n    贡献因素:")
            for factor, contribution in sorted(point.contributing_factors.items(), key=lambda x: -x[1])[:3]:
                print(f"      {factor}: {contribution:.1%}")
    
    print(f"\n生成完整预报报告...")
    report = forecaster.generate_forecast_report(
        area_id=area_id,
        time_horizon=ForecastTimeHorizon.HOUR_24
    )
    
    print(f"\n关键洞察:")
    for insight in report.get("key_insights", []):
        print(f"  - {insight}")
    
    print(f"\n建议措施:")
    for rec in report.get("recommendations", []):
        print(f"  - {rec}")
    
    sensor_manager.stop_mock_updates()


def demo_hybrid_model_integration():
    """
    演示5: 混合模型深度整合
    展示长春模式的完整工作流
    """
    
    print("\n" + "="*80)
    print("演示5: 混合模型深度整合 - 完整长春模式")
    print("="*80)
    
    hybrid_model = get_changchun_hybrid_model()
    sensor_manager = get_sensor_data_manager()
    
    config = HybridModelConfig(
        mode=HybridModelMode.OPTIMIZED,
        adapt_weights_dynamically=True,
        physics_weight=0.55,
        data_weight=0.45,
        confidence_threshold=0.7
    )
    
    hybrid_model.initialize(config)
    
    print(f"\n混合模型配置:")
    print(f"  模式: {config.mode.value}")
    print(f"  动态权重调整: {'是' if config.adapt_weights_dynamically else '否'}")
    print(f"  初始物理权重: {config.physics_weight}")
    print(f"  初始数据权重: {config.data_weight}")
    print(f"  置信度阈值: {config.confidence_threshold}")
    
    print(f"\n系统状态检查:")
    status = hybrid_model.get_status()
    print(f"  已初始化: {'是' if status.is_initialized else '否'}")
    print(f"  传感器数据可用: {'是' if status.is_sensor_data_available else '否'}")
    print(f"  已执行反演: {'是' if status.is_inversion_performed else '否'}")
    print(f"  预报可用: {'是' if status.is_forecast_available else '否'}")
    
    print(f"\n启动完整工作流...")
    
    print(f"\n步骤1: 启动传感器数据流")
    sensor_manager.start_mock_updates(interval_seconds=0.1)
    import time
    time.sleep(0.5)
    
    status = hybrid_model.get_status()
    print(f"  传感器总数: {status.sensor_count}")
    print(f"  活跃传感器: {status.active_sensors}")
    
    area_id = "hongqi_street"
    area_info = CHANGCHUN_KEY_AREAS[area_id]
    
    print(f"\n步骤2: 执行完整更新 (区域: {area_info['name']})")
    output = hybrid_model.perform_full_update(
        area_id=area_id,
        forecast_horizon=ForecastTimeHorizon.HOUR_24
    )
    
    print(f"\n更新结果:")
    print(f"  输出ID: {output.output_id}")
    print(f"  时间戳: {output.timestamp}")
    print(f"  混合模式: {output.hybrid_mode.value}")
    
    print(f"\n模型置信度:")
    print(f"  整体置信度: {output.confidence:.1%}")
    print(f"  不确定性: {output.uncertainty:.1%}")
    
    print(f"\n动态权重调整结果:")
    print(f"  物理权重: {output.physics_weight}")
    print(f"  数据权重: {output.data_weight}")
    
    print(f"\n反演参数摘要:")
    inverted_params = output.inverted_parameters
    
    if "snow_depth" in inverted_params:
        snow = inverted_params["snow_depth"]
        print(f"  积雪深度: 平均={snow.get('mean', 0):.2f}cm, 范围=[{snow.get('min', 0):.2f}, {snow.get('max', 0):.2f}]")
    
    if "absorption_coefficient" in inverted_params:
        abs_coeff = inverted_params["absorption_coefficient"]
        print(f"  吸声系数: 平均={abs_coeff.get('mean', 0):.4f}, 范围=[{abs_coeff.get('min', 0):.4f}, {abs_coeff.get('max', 0):.4f}]")
    
    if "sound_speed" in inverted_params:
        speed = inverted_params["sound_speed"]
        print(f"  声速: 平均={speed.get('mean', 0):.2f}m/s, 范围=[{speed.get('min', 0):.2f}, {speed.get('max', 0):.2f}]")
    
    print(f"\n预报摘要:")
    forecast_summary = output.forecast_summary
    if forecast_summary:
        print(f"  时间跨度: {forecast_summary.get('time_horizon', 'N/A')}")
        print(f"  平均声级: {forecast_summary.get('avg_sound_level', 0):.1f} dB(A)")
        print(f"  最大声级: {forecast_summary.get('max_sound_level', 0):.1f} dB(A)")
        print(f"  热点评数: {forecast_summary.get('hotspot_count', 0)}")
        print(f"  预报事件数: {forecast_summary.get('event_count', 0)}")
    
    print(f"\n建议措施:")
    for i, rec in enumerate(output.recommendations, 1):
        print(f"  {i}. {rec}")
    
    print(f"\n步骤3: 生成综合报告")
    report = hybrid_model.generate_comprehensive_report(
        area_id=area_id,
        include_forecast=True
    )
    
    print(f"\n报告摘要:")
    print(f"  报告ID: {report.get('report_id', 'N/A')}")
    print(f"  生成时间: {report.get('generated_at', 'N/A')}")
    
    print(f"\n系统状态:")
    system_status = report.get("system_status", {})
    print(f"  已初始化: {'是' if system_status.get('is_initialized') else '否'}")
    print(f"  传感器数据可用: {'是' if system_status.get('is_sensor_data_available') else '否'}")
    print(f"  已执行反演: {'是' if system_status.get('is_inversion_performed') else '否'}")
    print(f"  预报可用: {'是' if system_status.get('is_forecast_available') else '否'}")
    print(f"  数据质量分数: {system_status.get('data_quality_score', 0):.1%}")
    print(f"  模型置信度: {system_status.get('model_confidence', 0):.1%}")
    
    print(f"\n关键洞察:")
    for insight in report.get("key_insights", []):
        print(f"  - {insight}")
    
    print(f"\n步骤4: 对比分析 (不同模型模式)")
    comparison = hybrid_model.run_comparative_analysis(area_id=area_id)
    
    print(f"\n对比结果:")
    for finding in comparison.get("key_findings", []):
        print(f"  - {finding}")
    
    print(f"\n最终系统状态:")
    final_status = hybrid_model.get_status()
    print(f"  活跃区域: {', '.join(final_status.active_areas) if final_status.active_areas else '无'}")
    print(f"  最后更新: {final_status.last_update_time}")
    print(f"  数据质量: {final_status.data_quality_score:.1%}")
    print(f"  模型置信度: {final_status.model_confidence:.1%}")
    
    sensor_manager.stop_mock_updates()


def run_all_demos():
    """
    运行所有演示
    """
    
    print("\n" + "#"*80)
    print("# 长春模式深度优化演示")
    print("# 基于物理信息神经网络（PINN）的声学反演系统")
    print("#"*80)
    print("")
    print("核心功能:")
    print("  1. PINN神经网络 - 物理信息神经网络架构")
    print("  2. 传感器数据接口 - 实时数据回传与处理")
    print("  3. 声学反演算法 - 未知参数动态修正")
    print("  4. 声景预报模块 - 数据与物理双驱动")
    print("  5. 混合模型整合 - 完整长春模式")
    print("")
    
    demo_pin_nn_architecture()
    demo_sensor_data_manager()
    demo_acoustic_inversion()
    demo_soundscape_forecasting()
    demo_hybrid_model_integration()
    
    print("\n" + "#"*80)
    print("# 所有演示完成")
    print("#"*80)
    
    print("\n" + "="*80)
    print("总结: 从'经验模型驱动'到'数据与物理双驱动'的跨越")
    print("="*80)
    
    print("""
    
技术架构:
┌─────────────────────────────────────────────────────────────────────────┐
│                     长春模式 - 数据与物理双驱动系统                        │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐           │
│  │  传感器网络   │    │    PINN      │    │   历史数据    │           │
│  │ (实时数据)   │    │ (物理约束)   │    │ (趋势分析)   │           │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘           │
│         │                     │                     │                    │
│         ▼                     ▼                     ▼                    │
│  ┌─────────────────────────────────────────────────────────┐           │
│  │              声学反演引擎 (Acoustic Inversion)            │           │
│  │  • 积雪分布反演 (Snow Distribution)                       │           │
│  │  • 吸声系数反演 (Absorption Coefficient)                 │           │
│  │  • 声速反演 (Sound Speed)                                 │           │
│  │  物理约束: Helmholtz方程, 边界条件                        │           │
│  │  数据约束: 传感器实时读数                                 │           │
│  └────────────────────┬────────────────────────────────────┘           │
│                       │                                                  │
│                       ▼                                                  │
│  ┌─────────────────────────────────────────────────────────┐           │
│  │              声景预报器 (Soundscape Forecasting)          │           │
│  │  • 时间跨度: 1h, 6h, 12h, 24h, 48h                     │           │
│  │  • 噪声事件预测: 交通高峰, 天气影响                       │           │
│  │  • 热点识别与预警                                        │           │
│  │  • 缓解措施建议                                          │           │
│  └────────────────────┬────────────────────────────────────┘           │
│                       │                                                  │
│                       ▼                                                  │
│  ┌─────────────────────────────────────────────────────────┐           │
│  │              混合模型 (Hybrid Model)                       │           │
│  │  • 模式: 物理_only, 数据_only, 混合, 自适应              │           │
│  │  • 动态权重调整: 根据数据质量自动优化                     │           │
│  │  • 双驱动贡献: 物理模型55%, 数据模型45% (可调整)         │           │
│  └─────────────────────────────────────────────────────────┘           │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘

核心特性:

1. 物理信息神经网络 (PINN)
   • 神经网络架构: 6层 × 128单元, Tanh激活, 跳跃连接
   • 物理约束: Helmholtz方程 (频域) / 波动方程 (时域)
   • 边界条件: Dirichlet / Neumann
   • 反演参数: 积雪分布、吸声系数、声速

2. 传感器网络
   • 长春5个重点区域: 红旗街、南湖、人民广场、净月、汽车厂
   • 传感器类型: 声学、温度、湿度、风速、积雪深度、地面湿度
   • 每个区域: 8个声学传感器 + 4个多参数传感器
   • 数据质量控制: EXCELLENT → GOOD → FAIR → POOR → INVALID

3. 声学反演
   • 反演模式: 单参数 / 联合反演
   • 网格分辨率: 50m × 50m × 2m
   • 质量评估: 物理一致性、数据保真度
   • 不确定性量化: 置信区间估计

4. 声景预报
   • 时间跨度: 1h ~ 48h
   • 置信度等级: VERY_HIGH → HIGH → MEDIUM → LOW → UNCERTAIN
   • 噪声事件: 交通高峰、天气影响、施工活动
   • 缓解措施: 基于预测的智能建议

5. 混合模型
   • 自适应权重: 根据数据质量动态调整物理/数据权重
   • 模式切换: 支持4种运行模式
   • 综合报告: 完整的分析和建议
   • 对比分析: 不同模式性能比较

技术突破:

✓ 从"经验模型驱动" → "数据与物理双驱动"
✓ 未知参数动态修正 (积雪分布、吸声系数)
✓ 像天气预报一样精准的"声景预报"
✓ 为城市噪音治理提供前瞻性科学依据

    """)


if __name__ == "__main__":
    run_all_demos()
