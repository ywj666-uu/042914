"""
长春模式深度优化 - 建筑立面吸声系数反演演示
针对5月及夏季气候，专注于：
1. 建筑立面材质反演（砖石、玻璃幕墙、历史保护建筑外墙）
2. 人流密度影响计算
3. 植被生长状态影响（5月南湖公园周边植被茂盛，吸声显著）
4. 建筑立面反射相位和吸声频谱的联合反演
"""

from datetime import datetime
import numpy as np

from src.core.acoustics_pinn import (
    AcousticsPINN,
    PhysicsConstraintType,
    InversionParameterType,
    BuildingFacadeMaterialType,
    BuildingFacadeConfig,
    FrequencyDependentAbsorption,
    CHANGCHUN_BUILDING_FACADE_CONFIGS,
    VegetationDensityConfig,
    CrowdDensityConfig,
    CHANGCHUN_MAY_VEGETATION_CONFIG,
    CHANGCHUN_SUMMER_VEGETATION_CONFIG,
    NeuralNetworkConfig,
    PINNTrainingConfig,
    get_acoustics_pinn
)

from src.core.sensor_data_manager import (
    SensorDataManager,
    SensorType,
    get_sensor_data_manager,
    CHANGCHUN_KEY_AREAS
)

from src.core.acoustic_inversion_engine import (
    AcousticInversionEngine,
    InversionMode,
    InversionQuality,
    InversionGridCell,
    get_acoustic_inversion_engine
)

from src.core.soundscape_forecaster import (
    SoundscapeForecaster,
    ForecastTimeHorizon,
    get_soundscape_forecaster
)

from src.core.changchun_hybrid_model import (
    ChangchunHybridModel,
    HybridModelMode,
    HybridModelConfig,
    get_changchun_hybrid_model
)


def demo_building_facade_configs():
    """
    演示1: 长春特有建筑立面材质配置
    """
    
    print("\n" + "="*80)
    print("演示1: 长春特有建筑立面材质配置")
    print("="*80)
    
    print("\n长春市建筑立面材质类型:")
    for material_type, config in CHANGCHUN_BUILDING_FACADE_CONFIGS.items():
        print(f"\n  {material_type.value} ({config.material_name}):")
        print(f"    基础吸声系数 (1kHz): {config.base_absorption_1khz}")
        print(f"    表面粗糙度: {config.surface_roughness}")
        print(f"    历史保护建筑: {'是' if config.is_historic_protected else '否'}")
        
        if config.frequency_absorption:
            print(f"    频率依赖吸声系数:")
            for freq, freq_abs in sorted(config.frequency_absorption.items()):
                print(f"      {freq:>6}Hz: α={freq_abs.absorption_coefficient:.3f}, "
                      f"R={freq_abs.reflection_coefficient:.3f}, "
                      f"相位={freq_abs.reflection_phase:.2f}")
    
    print("\n" + "-"*80)
    print("关键特性:")
    print("  - 玻璃幕墙: 低吸声系数 (α≈0.02), 高反射特性")
    print("  - 历史保护建筑: 红砖外墙，较高吸声 (α≈0.08)")
    print("  - 混凝土: 中等吸声 (α≈0.05)")
    print("  - 金属面板: 低吸声 (α≈0.02)")
    print("  - 石材: 较高吸声 (α≈0.06)")


def demo_vegetation_configs():
    """
    演示2: 植被生长状态配置（5月及夏季）
    """
    
    print("\n" + "="*80)
    print("演示2: 植被生长状态配置（5月及夏季）")
    print("="*80)
    
    print("\n长春5月植被配置 (阔叶树全叶期):")
    config_may = CHANGCHUN_MAY_VEGETATION_CONFIG
    print(f"  密度因子: {config_may.density_factor}")
    print(f"  叶面积指数 (LAI): {config_may.leaf_area_index}")
    print(f"  高度: {config_may.height_meters}m")
    print(f"  季节因子: {config_may.season_factor}")
    print(f"  吸声增益乘数: {config_may.absorption_multiplier}x")
    
    print("\n长春夏季植被配置 (阔叶树茂盛期):")
    config_summer = CHANGCHUN_SUMMER_VEGETATION_CONFIG
    print(f"  密度因子: {config_summer.density_factor}")
    print(f"  叶面积指数 (LAI): {config_summer.leaf_area_index}")
    print(f"  高度: {config_summer.height_meters}m")
    print(f"  季节因子: {config_summer.season_factor}")
    print(f"  吸声增益乘数: {config_summer.absorption_multiplier}x")
    
    print("\n" + "-"*80)
    print("南湖公园5月特性:")
    print("  - 植被茂盛，叶面积指数达到3.5")
    print("  - 吸声增益乘数: 1.8x")
    print("  - 对高频噪音有显著吸收效果")
    print("  - 相比冬季，吸声能力提高60-80%")


def demo_crowd_density_configs():
    """
    演示3: 人流密度配置
    """
    
    print("\n" + "="*80)
    print("演示3: 人流密度配置")
    print("="*80)
    
    print("\n人流密度场景:")
    
    rush_hour = CrowdDensityConfig(
        people_per_square_meter=0.3,
        is_rush_hour=True,
        density_factor=1.5
    )
    print(f"\n  交通高峰时段 (7-9时, 17-19时):")
    print(f"    人流量: {rush_hour.people_per_square_meter} 人/平方米")
    print(f"    密度因子: {rush_hour.density_factor}x")
    print(f"    吸声贡献: 人群对噪音有显著吸收")
    
    midday = CrowdDensityConfig(
        people_per_square_meter=0.2,
        is_rush_hour=False,
        density_factor=1.2
    )
    print(f"\n  午间时段 (11-13时):")
    print(f"    人流量: {midday.people_per_square_meter} 人/平方米")
    print(f"    密度因子: {midday.density_factor}x")
    
    night = CrowdDensityConfig(
        people_per_square_meter=0.02,
        is_rush_hour=False,
        density_factor=0.5
    )
    print(f"\n  夜间时段 (22-6时):")
    print(f"    人流量: {night.people_per_square_meter} 人/平方米")
    print(f"    密度因子: {night.density_factor}x")
    
    print("\n" + "-"*80)
    print("人群吸声特性:")
    print("  - 人体对中高频噪音有显著吸收")
    print("  - 交通高峰时段，人群密集区可降低噪音2-3dB")
    print("  - 红旗街商圈周末人流量大，吸声效果显著")


def demo_frequency_dependent_absorption():
    """
    演示4: 频率依赖吸声系数和反射相位
    """
    
    print("\n" + "="*80)
    print("演示4: 频率依赖吸声系数和反射相位（联合反演）")
    print("="*80)
    
    material_glass = CHANGCHUN_BUILDING_FACADE_CONFIGS[BuildingFacadeMaterialType.GLASS_CURTAIN_WALL]
    material_brick = CHANGCHUN_BUILDING_FACADE_CONFIGS[BuildingFacadeMaterialType.BRICK]
    material_historic = CHANGCHUN_BUILDING_FACADE_CONFIGS[BuildingFacadeMaterialType.HISTORIC_BUILDING]
    
    print("\n玻璃幕墙 vs 红砖 vs 历史保护建筑 频率响应对比:")
    print(f"\n{'频率':>8} {'玻璃幕墙-α':>12} {'红砖-α':>10} {'历史建筑-α':>12} {'玻璃-R':>8} {'红砖-R':>8} {'历史-R':>10}")
    print("-"*90)
    
    frequencies = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
    
    for freq in frequencies:
        glass = material_glass.frequency_absorption.get(freq)
        brick = material_brick.frequency_absorption.get(freq)
        historic = material_historic.frequency_absorption.get(freq)
        
        if glass and brick and historic:
            print(f"{freq:>8}Hz "
                  f"{glass.absorption_coefficient:>12.3f} "
                  f"{brick.absorption_coefficient:>10.3f} "
                  f"{historic.absorption_coefficient:>12.3f} "
                  f"{glass.reflection_coefficient:>8.3f} "
                  f"{brick.reflection_coefficient:>8.3f} "
                  f"{historic.reflection_coefficient:>10.3f}")
    
    print("\n" + "-"*80)
    print("频率依赖特性分析:")
    print("  1. 玻璃幕墙:")
    print("     - 全频段吸声系数都很低 (α≈0.02-0.03)")
    print("     - 反射系数很高 (R≈0.97)")
    print("     - 高频吸声略有增加")
    print("  2. 红砖:")
    print("     - 低频吸声较低 (α≈0.02-0.035)")
    print("     - 高频吸声较高 (α≈0.12-0.15)")
    print("     - 反射系数随频率下降")
    print("  3. 历史保护建筑:")
    print("     - 由于建筑年代和表面老化，吸声系数更高")
    print("     - 高频吸声可达到0.15-0.18")
    print("     - 相比红砖，高频吸声增加约20%")
    
    print("\n反射相位特性:")
    print("  - 低频 (≤250Hz): 相位≈0.1")
    print("  - 中频 (250-1000Hz): 相位≈0.3")
    print("  - 高频 (≥2000Hz): 相位≈0.5")
    print("  - 相位影响干涉效应，特别是在封闭空间和街道峡谷中")


def demo_pinn_inversion_for_building_facade():
    """
    演示5: PINN神经网络用于建筑立面吸声系数反演
    """
    
    print("\n" + "="*80)
    print("演示5: PINN神经网络用于建筑立面吸声系数反演")
    print("="*80)
    
    pinn = get_acoustics_pinn()
    
    network_config = NeuralNetworkConfig(
        input_dim=3,
        output_dim=1,
        hidden_layers=6,
        hidden_units=128,
        activation="tanh",
        use_skip_connection=True
    )
    
    training_config = PINNTrainingConfig(
        epochs=1000,
        learning_rate=1e-4,
        physics_weight=1.0,
        data_weight=1.5,
        regularization_weight=1e-5
    )
    
    pinn.initialize(network_config, training_config)
    
    domain_min = (43.85, 125.28, 0.0)
    domain_max = (43.87, 125.30, 50.0)
    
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
    
    print("\n注册反演参数 (建筑立面材质相关):")
    
    pinn.add_inversion_parameter(
        param_type=InversionParameterType.BUILDING_ABSORPTION,
        param_id="facade_absorption",
        initial_value=0.05,
        min_value=0.01,
        max_value=0.5,
        is_space_varying=True
    )
    print("  - 建筑立面吸声系数: 空间变化，范围 [0.01, 0.5]")
    
    pinn.add_inversion_parameter(
        param_type=InversionParameterType.REFLECTION_PHASE,
        param_id="reflection_phase",
        initial_value=0.3,
        min_value=0.0,
        max_value=1.0,
        is_space_varying=True
    )
    print("  - 反射相位: 空间变化，范围 [0.0, 1.0]")
    
    pinn.add_inversion_parameter(
        param_type=InversionParameterType.VEGETATION_DENSITY,
        param_id="vegetation_density",
        initial_value=0.5,
        min_value=0.0,
        max_value=1.0,
        is_space_varying=True
    )
    print("  - 植被密度: 空间变化，范围 [0.0, 1.0]")
    
    pinn.add_inversion_parameter(
        param_type=InversionParameterType.CROWD_DENSITY,
        param_id="crowd_density",
        initial_value=0.1,
        min_value=0.0,
        max_value=1.0,
        is_space_varying=True
    )
    print("  - 人流密度: 空间变化，范围 [0.0, 1.0]")
    
    pinn.add_inversion_parameter(
        param_type=InversionParameterType.FREQUENCY_DEPENDENT_ABSORPTION,
        param_id="freq_absorption_2khz",
        initial_value=0.08,
        min_value=0.01,
        max_value=0.9,
        is_space_varying=True
    )
    print("  - 频率依赖吸声系数 (2kHz): 空间变化")
    
    print("\n" + "-"*80)
    print("PINN网络配置:")
    print(f"  网络架构: {network_config.hidden_layers}层 × {network_config.hidden_units}单元")
    print(f"  激活函数: {network_config.activation}")
    print(f"  跳跃连接: {'是' if network_config.use_skip_connection else '否'}")
    print(f"  物理约束权重: {training_config.physics_weight}")
    print(f"  数据约束权重: {training_config.data_weight}")
    
    print("\n物理约束方程:")
    print("  Helmholtz方程: ∇²u + k²u = 0")
    print("    - u: 声压场")
    print("    - k = 2πf/c: 波数")
    print("    - f: 频率, c: 声速")
    print("")
    print("  反演目标:")
    print("    - 建筑立面吸声系数分布")
    print("    - 反射相位分布")
    print("    - 植被密度分布")
    print("    - 人流密度分布")
    print("    - 频率依赖吸声系数")


def demo_full_inversion_workflow():
    """
    演示6: 完整反演工作流（南湖公园5月场景）
    """
    
    print("\n" + "="*80)
    print("演示6: 完整反演工作流（南湖公园5月场景）")
    print("="*80)
    
    inversion_engine = get_acoustic_inversion_engine()
    sensor_manager = get_sensor_data_manager()
    
    inversion_engine.initialize()
    
    area_id = "nanhu_park"
    area_info = CHANGCHUN_KEY_AREAS[area_id]
    
    print(f"\n目标区域: {area_info['name']}")
    print(f"  描述: {area_info['description']}")
    print(f"  覆盖半径: {area_info['radius']}m")
    
    print("\n5月南湖公园特点:")
    print("  - 植被茂盛，叶面积指数高")
    print("  - 绿草如茵，吸声能力强")
    print("  - 相比冬季，吸声能力显著提高")
    print("  - 湖泊水面反射强")
    
    print("\n设置反演网格...")
    grid_cells = inversion_engine.setup_inversion_grid(
        area_id=area_id,
        grid_resolution=(50.0, 50.0, 2.0)
    )
    print(f"  网格单元数: {len(grid_cells)}")
    
    print("\n启动传感器数据流...")
    sensor_manager.start_mock_updates(interval_seconds=0.1)
    import time
    time.sleep(0.3)
    
    print("\n执行联合反演 (建筑立面 + 植被 + 人流 + 频谱)...")
    
    result = inversion_engine.perform_inversion(
        area_id=area_id,
        mode=InversionMode.COMBINED,
        time_window_hours=1.0
    )
    
    print(f"\n反演结果概览:")
    print(f"  结果ID: {result.result_id}")
    print(f"  时间戳: {result.timestamp}")
    print(f"  反演模式: {result.mode.value}")
    print(f"  整体质量: {result.overall_quality.value}")
    print(f"  传感器数量: {result.sensor_count}")
    print(f"  传感器覆盖: {result.sensor_coverage:.1%}")
    print(f"  物理一致性: {result.physics_consistency:.1%}")
    print(f"  数据保真度: {result.data_fidelity:.1%}")
    
    print("\n获取反演摘要...")
    summary = inversion_engine.get_inversion_summary(area_id)
    
    if "building_facade" in summary:
        bf = summary["building_facade"]
        print(f"\n建筑立面统计:")
        print(f"  建筑网格单元数: {bf['total_building_cells']}")
        print(f"  历史保护建筑数: {bf['historic_building_count']}")
        
        if bf["material_distribution"]:
            print(f"  材质分布:")
            for material, count in bf["material_distribution"].items():
                print(f"    {material}: {count} 个单元")
        
        if bf["absorption_stats"]["mean"] > 0:
            print(f"  平均吸声系数: {bf['absorption_stats']['mean']:.4f}")
    
    if "vegetation" in summary:
        veg = summary["vegetation"]
        print(f"\n植被统计:")
        print(f"  植被网格单元数: {veg['total_vegetation_cells']}")
        
        if veg["density_stats"]["mean"] > 0:
            print(f"  平均植被密度: {veg['density_stats']['mean']:.2f}")
            print(f"  吸声系数统计:")
            print(f"    平均值: {veg['absorption_stats']['mean']:.4f}")
            print(f"    最小值: {veg['absorption_stats']['min']:.4f}")
            print(f"    最大值: {veg['absorption_stats']['max']:.4f}")
    
    if "crowd_density" in summary:
        crowd = summary["crowd_density"]
        print(f"\n人流统计:")
        print(f"  有人流的网格单元数: {crowd['cells_with_crowd']}")
        
        if crowd["stats"]["mean"] > 0:
            print(f"  平均人流密度: {crowd['stats']['mean']:.4f} 人/平方米")
    
    print("\n" + "-"*80)
    print("南湖公园5月声学特性分析:")
    print("  1. 植被影响:")
    print("     - 高密度植被区域吸声系数显著增加")
    print("     - 相比冬季，吸声能力提高约50-80%")
    print("     - 高频噪音衰减显著")
    print("  2. 水面影响:")
    print("     - 南湖水面反射系数高")
    print("     - 可能导致水面周边噪音增强")
    print("  3. 建筑立面:")
    print("     - 周边建筑材质多样")
    print("     - 历史建筑吸声系数较高")
    print("  4. 人流影响:")
    print("     - 周末游客人流量大")
    print("     - 人群对噪音有吸收作用")
    
    sensor_manager.stop_mock_updates()


def demo_hybrid_model_integration():
    """
    演示7: 混合模型深度整合
    """
    
    print("\n" + "="*80)
    print("演示7: 混合模型深度整合（5月夏季模式）")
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
    
    print("\n混合模型配置:")
    print(f"  运行模式: {config.mode.value}")
    print(f"  动态权重调整: {'启用' if config.adapt_weights_dynamically else '禁用'}")
    print(f"  初始物理权重: {config.physics_weight}")
    print(f"  初始数据权重: {config.data_weight}")
    print(f"  置信度阈值: {config.confidence_threshold}")
    
    area_id = "hongqi_street"
    area_info = CHANGCHUN_KEY_AREAS[area_id]
    
    print(f"\n目标区域: {area_info['name']}")
    print(f"  描述: {area_info['description']}")
    
    print("\n红旗街商圈5月特点:")
    print("  - 商业繁华，建筑密集")
    print("  - 玻璃幕墙为主，反射强")
    print("  - 历史保护建筑点缀其间")
    print("  - 交通流量大，人流密集")
    print("  - 街道峡谷效应明显")
    
    print("\n启动完整工作流...")
    sensor_manager.start_mock_updates(interval_seconds=0.1)
    import time
    time.sleep(0.3)
    
    print("\n执行完整更新...")
    output = hybrid_model.perform_full_update(
        area_id=area_id,
        forecast_horizon=ForecastTimeHorizon.HOUR_24
    )
    
    print(f"\n更新结果:")
    print(f"  输出ID: {output.output_id}")
    print(f"  时间戳: {output.timestamp}")
    print(f"  混合模式: {output.hybrid_mode.value}")
    print(f"  置信度: {output.confidence:.1%}")
    print(f"  不确定性: {output.uncertainty:.1%}")
    print(f"  物理权重: {output.physics_weight}")
    print(f"  数据权重: {output.data_weight}")
    
    if output.inverted_parameters:
        print(f"\n反演参数:")
        for key, value in output.inverted_parameters.items():
            if isinstance(value, dict):
                print(f"  {key}:")
                for k, v in value.items():
                    print(f"    {k}: {v}")
            else:
                print(f"  {key}: {value}")
    
    if output.forecast_summary:
        print(f"\n预报摘要:")
        for key, value in output.forecast_summary.items():
            print(f"  {key}: {value}")
    
    if output.recommendations:
        print(f"\n建议措施:")
        for i, rec in enumerate(output.recommendations, 1):
            print(f"  {i}. {rec}")
    
    print("\n" + "-"*80)
    print("红旗街商圈声学特性分析 (5月):")
    print("  1. 建筑立面:")
    print("     - 玻璃幕墙为主，反射系数高")
    print("     - 街道峡谷效应可能导致噪音增强")
    print("     - 历史保护建筑吸声系数较高")
    print("  2. 人流影响:")
    print("     - 商业繁华区人流量大")
    print("     - 人群对中高频有吸收作用")
    print("     - 周末和节假日效果显著")
    print("  3. 交通影响:")
    print("     - 交通高峰时段噪音大")
    print("     - 需要重点监测主要干道")
    print("  4. 双驱动优势:")
    print("     - 物理模型保证建筑声学正确性")
    print("     - 数据模型适应实时人流变化")
    print("     - 自适应权重优化预测精度")
    
    sensor_manager.stop_mock_updates()


def run_all_demos():
    """
    运行所有演示
    """
    
    print("\n" + "#"*80)
    print("# 长春模式深度优化 - 5月夏季版演示")
    print("# 专注于: 建筑立面吸声系数反演")
    print("#"*80)
    print("")
    print("重构重点:")
    print("  1. 剥离5月已失效的积雪深度反演逻辑")
    print("  2. 建筑立面材质反演（砖石、玻璃幕墙、历史保护建筑外墙）")
    print("  3. 人流密度影响计算")
    print("  4. 植被生长状态影响（5月南湖公园周边植被茂盛）")
    print("  5. 建筑立面反射相位和吸声频谱的联合反演")
    print("")
    
    demo_building_facade_configs()
    demo_vegetation_configs()
    demo_crowd_density_configs()
    demo_frequency_dependent_absorption()
    demo_pinn_inversion_for_building_facade()
    demo_full_inversion_workflow()
    demo_hybrid_model_integration()
    
    print("\n" + "#"*80)
    print("# 所有演示完成")
    print("#"*80)
    
    print("""

核心改进总结:

1. 建筑立面材质反演:
   - 新增 BuildingFacadeMaterialType 枚举
   - 8种长春特有建筑材质配置
   - 玻璃幕墙、红砖、历史保护建筑、混凝土等
   - 频率依赖吸声系数和反射相位

2. 植被生长状态影响:
   - 5月植被配置: 密度因子0.8, LAI=3.5
   - 夏季植被配置: 密度因子0.9, LAI=4.0
   - 吸声增益乘数: 1.8-2.0x
   - 南湖公园5月吸声能力提高60-80%

3. 人流密度影响:
   - 交通高峰时段: 0.3人/平方米
   - 午间时段: 0.2人/平方米
   - 夜间时段: 0.02人/平方米
   - 人群对中高频噪音有显著吸收

4. 频率依赖吸声系数和反射相位:
   - 低频 (≤250Hz): α较低, 相位≈0.1
   - 中频 (250-1000Hz): α中等, 相位≈0.3
   - 高频 (≥2000Hz): α较高, 相位≈0.5
   - 联合反演反射相位，考虑干涉效应

5. PINN神经网络改进:
   - 新增反演参数类型:
     * BUILDING_ABSORPTION
     * REFLECTION_PHASE
     * VEGETATION_DENSITY
     * CROWD_DENSITY
     * FREQUENCY_DEPENDENT_ABSORPTION
   - 物理约束: Helmholtz方程 + 边界条件
   - 数据约束: 传感器实时读数
   - 自适应权重优化

6. 反演引擎重构:
   - 剥离积雪相关逻辑
   - _invert_building_facade() 新方法
   - _invert_vegetation_absorption() 新方法
   - _invert_crowd_density() 新方法
   - _invert_frequency_spectrum() 新方法
   - _apply_pinn_correction() PINN修正方法

7. 混合模型整合:
   - 自动适应夏季模式
   - 建筑立面、植被、人流联合反演
   - 物理与数据双驱动
   - 动态权重调整

技术价值:
- 从"经验模型驱动" → "数据与物理双驱动"
- 精准捕捉长春夏季城市声学指纹
- 为城市噪音治理提供前瞻性科学依据
- 支持像天气预报一样的"声景预报"

    """)


if __name__ == "__main__":
    run_all_demos()
