"""
长春市特化声学数字孪生系统 - 使用示例
展示如何整合气象耦合物理模型、CIM城市信息模型、地面效应修正算法
"""

import math
from datetime import datetime

from src.core.changchun_weather_api import (
    ChangchunWeatherAPI,
    RealTimeWeatherData,
    get_changchun_weather_api
)

from src.core.meteorological_coupling import (
    MeteorologicalCouplingModel,
    get_meteorological_coupling_model
)

from src.core.changchun_cim_model import (
    ChangchunCIMModel,
    BuildingType,
    SurfaceMaterial,
    get_changchun_cim_model
)

from src.core.ground_effect_model import (
    GroundEffectModel,
    GroundType,
    GroundCondition,
    get_ground_effect_model
)

from src.core.enhanced_acoustic_twin import (
    EnhancedChangchunAcousticTwin,
    EnhancedSoundLevelGrid,
    EnhancedInterventionSimulation,
    get_enhanced_changchun_acoustic_twin
)


def demonstrate_weather_api():
    print("=" * 60)
    print("1. 长春市气象局API接入示例")
    print("=" * 60)
    
    weather_api = get_changchun_weather_api()
    
    current_weather = weather_api.get_current_weather()
    
    print(f"\n当前天气数据:")
    print(f"  时间: {current_weather.timestamp}")
    print(f"  温度: {current_weather.temperature:.1f}°C")
    print(f"  温度梯度: {current_weather.temperature_gradient:.4f} °C/m")
    print(f"  湿度: {current_weather.humidity:.1f}%")
    print(f"  风速: {current_weather.wind_speed:.1f} m/s")
    print(f"  风向: {current_weather.wind_direction:.1f}°")
    print(f"  气压: {current_weather.pressure:.1f} hPa")
    print(f"  降水: {current_weather.precipitation:.1f} mm")
    print(f"  数据来源: {current_weather.source}")
    
    season_info = weather_api.get_changchun_season_info()
    print(f"\n当前季节信息:")
    print(f"  季节: {season_info['season']}")
    print(f"  描述: {season_info['conditions'].get('description', '未知')}")
    
    wind_at_50m, dir_at_50m = weather_api.get_wind_gradient_at_height(
        50.0,
        current_weather.wind_speed,
        current_weather.wind_direction
    )
    print(f"\n风廓线:")
    print(f"  地面风速: {current_weather.wind_speed:.1f} m/s")
    print(f"  50米高度风速: {wind_at_50m:.1f} m/s")
    print(f"  50米高度风向: {dir_at_50m:.1f}°")
    
    return current_weather


def demonstrate_meteorological_coupling(weather_data: RealTimeWeatherData):
    print("\n" + "=" * 60)
    print("2. 气象耦合物理模型示例")
    print("=" * 60)
    
    meteo_model = get_meteorological_coupling_model()
    
    print(f"\n声速计算:")
    c0 = meteo_model.calculate_sound_speed(20.0)
    c_current = meteo_model.calculate_sound_speed(
        weather_data.temperature,
        weather_data.humidity
    )
    print(f"  标准状况 (20°C, 50%RH): {c0:.2f} m/s")
    print(f"  当前状况 ({weather_data.temperature:.1f}°C, {weather_data.humidity:.1f}%RH): {c_current:.2f} m/s")
    print(f"  差异: {c_current - c0:+.2f} m/s ({(c_current - c0) / c0 * 100:+.1f}%)")
    
    print(f"\n声速剖面 (0-500米):")
    speed_profile = meteo_model.calculate_sound_speed_profile(weather_data, max_height=500.0, step=50.0)
    print(f"  基准声速: {speed_profile.base_speed:.2f} m/s")
    print(f"  声速梯度: {speed_profile.speed_gradient:.6f} s^-1")
    print(f"  声导管效应: {'是' if speed_profile.is_duct else '否'}")
    print(f"  声波捕获: {'是' if speed_profile.is_trapped else '否'}")
    
    if speed_profile.profile:
        print(f"  剖面样本:")
        for h, c in speed_profile.profile[:5]:
            print(f"    高度 {h:.0f}m: {c:.2f} m/s")
    
    print(f"\n空气吸收系数:")
    absorption = meteo_model.calculate_air_absorption_coefficients(weather_data)
    print(f"  低频 (63-250Hz): {absorption.low_freq:.6f} dB/m")
    print(f"  中频 (500-1000Hz): {absorption.mid_freq:.6f} dB/m")
    print(f"  高频 (2000-8000Hz): {absorption.high_freq:.6f} dB/m")
    print(f"  温度影响系数: {absorption.temperature_effect:+.2%}")
    print(f"  湿度影响系数: {absorption.humidity_effect:+.2%}")
    
    print(f"\n各频率空气吸收系数:")
    for freq, coeff in absorption.frequency_coefficients.items():
        loss_100m = coeff * 0.1 * 100
        print(f"  {freq:5}Hz: {coeff:.6f} m^-1  (100m衰减: {loss_100m:.2f} dB)")
    
    print(f"\n传输损耗计算 (1000Hz, 距离=100m):")
    loss = meteo_model.calculate_transmission_loss(
        distance=100.0,
        source_height=1.5,
        receiver_height=1.5,
        weather_data=weather_data,
        frequency=1000.0,
        terrain_type="urban"
    )
    print(f"  总传输损耗: {loss:.2f} dB")
    
    meteo_adjustment = meteo_model.get_changchun_weather_adjustment()
    print(f"\n长春市气象声学调整:")
    print(f"  季节: {meteo_adjustment['season']}")
    print(f"  描述: {meteo_adjustment['description']}")
    print(f"  平均声速: {meteo_adjustment['sound_speed']:.2f} m/s")
    print(f"  声速梯度: {meteo_adjustment['sound_speed_gradient']:.6f} s^-1")
    print(f"  折射类型: {meteo_adjustment['refraction_type']}")
    print(f"  折射描述: {meteo_adjustment['refraction_description']}")
    print(f"  高频衰减相对变化: {meteo_adjustment['high_freq_attenuation_ratio']*100:+.1f}%")


def demonstrate_cim_model():
    print("\n" + "=" * 60)
    print("3. CIM城市信息模型示例")
    print("=" * 60)
    
    cim_model = get_changchun_cim_model()
    
    print(f"\n长春市预设区域:")
    areas = cim_model.get_all_areas()
    for area_id in areas:
        info = cim_model.get_area_info(area_id)
        if info:
            print(f"\n  {area_id}:")
            print(f"    名称: {info.get('name', '未知')}")
            print(f"    中心坐标: {info.get('center_point')}")
            print(f"    半径: {info.get('radius')} m")
    
    print(f"\n红旗街商圈声学剖面:")
    hongqi_profile = cim_model.get_area_acoustic_profile("hongqi_street")
    print(f"  名称: {hongqi_profile['name']}")
    print(f"  描述: {hongqi_profile['description']}")
    print(f"  典型噪音级: {hongqi_profile['typical_noise_level_db']:.1f} dB")
    print(f"  典型表面材质: {hongqi_profile['typical_surfaces']}")
    print(f"  平均吸声系数 (1kHz): {hongqi_profile['average_absorption_1khz']:.3f}")
    
    print(f"\n噪音源分布:")
    for source_type, data in hongqi_profile['noise_sources'].items():
        print(f"  {source_type}: 权重={data.get('weight', 0)*100:.0f}%, 典型级={data.get('typical_db', 0)} dB")
    
    buildings = cim_model.get_all_buildings()
    print(f"\n预设建筑 ({len(buildings)} 个):")
    for building in buildings[:5]:
        print(f"\n  {building.building_id}:")
        print(f"    名称: {building.name}")
        print(f"    类型: {building.building_type.value}")
        print(f"    尺寸: {building.width}m × {building.depth}m × {building.height}m")
        print(f"    层数: {building.num_floors}")
        print(f"    表面数: {len(building.surfaces)}")
        
        if building.surfaces:
            total_cells = sum(len(s.grid_cells) for s in building.surfaces)
            print(f"    网格化单元格数: {total_cells}")
    
    print(f"\n表面材质吸声系数 (1kHz):")
    materials = [
        SurfaceMaterial.GLASS,
        SurfaceMaterial.CONCRETE,
        SurfaceMaterial.BRICK,
        SurfaceMaterial.ACOUSTIC_PANEL,
        SurfaceMaterial.GREEN_WALL
    ]
    for material in materials:
        from src.core.changchun_cim_model import get_absorption_coefficient
        alpha = get_absorption_coefficient(material, 1000.0)
        reflection = get_absorption_coefficient(material, 1000.0)
        print(f"  {material.value:15s}: 吸声={alpha:.3f}, 反射={1-alpha:.3f}")


def demonstrate_ground_effect_model():
    print("\n" + "=" * 60)
    print("4. 地面效应修正算法示例")
    print("=" * 60)
    
    ground_model = get_ground_effect_model()
    
    print(f"\n地面类型声学属性 (干燥条件):")
    ground_types = [
        GroundType.ASPHALT,
        GroundType.CONCRETE,
        GroundType.GRASS,
        GroundType.SNOW,
        GroundType.WATER
    ]
    for gt in ground_types:
        props = ground_model.get_ground_properties(gt, GroundCondition.DRY)
        print(f"\n  {gt.value}:")
        print(f"    反射系数: {props.reflection_coefficient:.3f}")
        print(f"    吸声系数: {props.absorption_coefficient:.3f}")
        print(f"    孔隙率: {props.porosity:.2f}")
        print(f"    流阻: {props.flow_resistivity:.0e} Pa·s/m²")
        print(f"    粗糙度: {props.roughness:.3f} m")
    
    print(f"\n地面效应对声传播的影响:")
    print("  声源高度=1.5m, 接收者高度=1.5m, 距离=100m, 频率=1000Hz")
    
    test_cases = [
        (GroundType.ASPHALT, GroundCondition.DRY, "干燥沥青路面"),
        (GroundType.ASPHALT, GroundCondition.WET, "湿润沥青路面"),
        (GroundType.GRASS, GroundCondition.DRY, "干燥草地"),
        (GroundType.GRASS, GroundCondition.WET, "湿润草地"),
        (GroundType.SNOW, GroundCondition.SNOW_COVERED, "积雪覆盖"),
        (GroundType.SNOW, GroundCondition.SNOW_MELTING, "融雪状态"),
    ]
    
    for ground_type, condition, description in test_cases:
        effect = ground_model.calculate_ground_effect(
            source_height=1.5,
            receiver_height=1.5,
            distance=100.0,
            ground_type=ground_type,
            ground_condition=condition,
            frequency=1000.0
        )
        
        print(f"\n  {description}:")
        print(f"    直接路径衰减: {effect.direct_path_loss:.2f} dB")
        print(f"    地面反射损失: {effect.ground_reflection_loss:.2f} dB")
        print(f"    总地面效应损失: {effect.total_ground_effect_loss:.2f} dB")
        print(f"    干涉类型: {effect.interference_pattern}")
        print(f"    干涉增益: {effect.interference_gain_db:+.2f} dB")
        print(f"    有效地面因子: {effect.effective_ground_factor:.3f}")
    
    print(f"\n长春市春季融雪模式 (24小时):")
    print("-" * 40)
    print(f"{'小时':<6}{'地面状态':<16}{'融化速率':<10}{'湿度因子':<10}")
    print("-" * 40)
    
    for hour in [5, 7, 9, 11, 13, 15, 17, 19, 21, 23]:
        condition, melting_rate, moisture = ground_model.get_changchun_spring_melting_condition(hour)
        print(f"{hour:6d}{condition.value:<16}{melting_rate:<10.2f}{moisture:<10.2f}")
    
    print(f"\n长春市地面剖面示例:")
    
    profiles = [
        ("道路", "spring", 10),
        ("草地", "spring", 10),
        ("道路", "spring", 14),
        ("道路", "summer", 12),
    ]
    
    for location_type, season, hour in profiles:
        profile = ground_model.get_changchun_ground_profile(
            location_type=location_type,
            season=season,
            hour=hour
        )
        
        print(f"\n  {location_type} ({season}, {hour}时):")
        print(f"    地面类型: {profile['ground_type']}")
        print(f"    地面状态: {profile['ground_condition']}")
        print(f"    融雪季节: {'是' if profile['is_melting_season'] else '否'}")
        print(f"    融化速率: {profile['melting_rate']:.2f}")
        print(f"    湿度因子: {profile['moisture_factor']:.2f}")
        print(f"    反射系数: {profile['properties']['reflection_coefficient']:.3f}")
        print(f"    吸声系数: {profile['properties']['absorption_coefficient']:.3f}")
        
        sample = profile['sample_effect_100m']
        print(f"    100m处地面效应损失: {sample['total_loss_db']:.2f} dB")
        print(f"    干涉模式: {sample['interference']}")
        print(f"    干涉增益: {sample['gain_db']:+.2f} dB")
    
    print(f"\n融雪影响评估示例:")
    
    snow_cases = [
        (0.05, 2.0, "薄雪, 温度略高于0°C"),
        (0.15, 5.0, "中雪, 温度较高"),
        (0.30, -2.0, "厚雪, 温度低于0°C"),
    ]
    
    for snow_depth, temp, description in snow_cases:
        impact = ground_model.estimate_snow_melting_impact(
            snow_depth=snow_depth,
            ambient_temp=temp,
            hour=12
        )
        
        print(f"\n  {description}:")
        print(f"    雪深: {impact['snow_depth_cm']:.1f} cm")
        print(f"    环境温度: {impact['ambient_temperature']:.1f}°C")
        print(f"    融化速率: {impact['melting_rate_cm_hour']:.2f} cm/h")
        print(f"    表面水层: {impact['surface_water_depth_mm']:.2f} mm")
        print(f"    有效地面类型: {impact['effective_ground_type']}")
        print(f"    有效状态: {impact['effective_condition']}")
        print(f"    反射系数: {impact['reflection_coefficient']:.3f}")
        print(f"    吸声系数: {impact['absorption_coefficient']:.3f}")
        
        acoustic = impact['acoustic_impact']
        change = acoustic['change_from_dry_asphalt']
        print(f"    与干燥沥青相比:")
        print(f"      反射变化: {change['reflection_change_pct']:+.1f}%")
        print(f"      吸声变化: {change['absorption_change_pct']:+.1f}%")


def demonstrate_enhanced_acoustic_twin():
    print("\n" + "=" * 60)
    print("5. 增强版声学数字孪生系统示例")
    print("=" * 60)
    
    twin = get_enhanced_changchun_acoustic_twin()
    
    print(f"\n更新天气数据...")
    weather_data = twin.update_weather_data()
    
    print(f"\n当前系统状态:")
    status = twin.get_current_status()
    print(f"  温度: {status['weather_data']['temperature']:.1f}°C")
    print(f"  湿度: {status['weather_data']['humidity']:.1f}%")
    print(f"  风速: {status['weather_data']['wind_speed']:.1f} m/s")
    print(f"  温度梯度: {status['weather_data']['temperature_gradient']:.4f} °C/m")
    print(f"  声导管状态: {status['acoustic_ducting']['status']}")
    print(f"  声导管描述: {status['acoustic_ducting']['description']}")
    print(f"  地面类型: {status['ground_status']['type']}")
    print(f"  地面状态: {status['ground_status']['condition']}")
    
    print(f"\n添加声源...")
    
    twin.add_sound_source(
        source_id="traffic_renmin_street",
        position=(43.8700, 125.3300, 0.5),
        sound_power=85.0,
        source_type="traffic"
    )
    
    twin.add_sound_source(
        source_id="commercial_hongqi",
        position=(43.8550, 125.2800, 2.0),
        sound_power=82.0,
        source_type="commercial"
    )
    
    twin.add_sound_source(
        source_id="industrial_auto",
        position=(43.8600, 125.2400, 5.0),
        sound_power=88.0,
        source_type="industrial"
    )
    
    print(f"\n计算单点声级 (人民广场区域):")
    point = twin.calculate_sound_level_at_point(
        receiver_position=(43.8700, 125.3300, 1.5),
        frequency=1000.0
    )
    
    print(f"  总声级: {point.total_sound_level:.1f} dB")
    print(f"  直达分量: {point.direct_component:.1f} dB")
    print(f"  地面反射分量: {point.ground_reflected_component:.1f} dB")
    print(f"  气象衰减: {point.meteorological_attenuation:.1f} dB")
    print(f"  空气吸收损失: {point.air_absorption_loss:.1f} dB")
    print(f"  地面效应损失: {point.ground_effect_loss:.1f} dB")
    print(f"  屏障衰减: {point.barrier_attenuation:.1f} dB")
    print(f"  声学阴影区: {'是' if point.is_in_acoustic_shadow else '否'}")
    print(f"  声导管增强: {'是' if point.is_duct_enhanced else '否'}")
    print(f"  声导管类型: {point.ducting_type.value}")
    
    print(f"\n声源贡献:")
    for source_id, level in point.source_contributions.items():
        print(f"  {source_id}: {level:.1f} dB")
    
    print(f"\n生成声级网格 (人民广场区域)...")
    
    grid = twin.generate_sound_level_grid(
        grid_id="renmin_square_test",
        min_point=(43.8600, 125.3200, 1.5),
        max_point=(43.8800, 125.3400, 1.5),
        resolution=50.0,
        z_height=1.5,
        name="人民广场区域声级测试",
        frequency=1000.0
    )
    
    print(f"\n网格信息:")
    print(f"  网格ID: {grid.grid_id}")
    print(f"  名称: {grid.name}")
    print(f"  网格形状: {grid.data_2d.shape}")
    print(f"  分辨率: {grid.resolution} m")
    print(f"  最小声级: {grid.min_level:.1f} dB")
    print(f"  最大声级: {grid.max_level:.1f} dB")
    print(f"  平均声级: {grid.avg_level:.1f} dB")
    print(f"  热点数量 (>75dB): {len(grid.hotspots)}")
    print(f"  声学阴影区数量: {len(grid.acoustic_shadows)}")
    print(f"  声导管增强区域: {len(grid.duct_enhanced_areas)}")
    
    print(f"\n干预措施模拟:")
    
    simulations = [
        EnhancedInterventionSimulation(
            simulation_id="sim_green_wave",
            name="人民广场绿波带",
            description="通过调整交通信号灯配时降低怠速噪音",
            intervention_type="green_wave",
            parameters={
                "cycle_reduction": 8.0,
                "queue_reduction": 20.0,
                "is_peak_hour": True
            },
            baseline_noise=78.0
        ),
        EnhancedInterventionSimulation(
            simulation_id="sim_barrier",
            name="红旗街隔音屏障",
            description="在红旗街商圈设置隔音屏障",
            intervention_type="sound_barrier",
            parameters={
                "barrier_height": 4.0,
                "barrier_length": 150.0,
                "barrier_material": "acoustic"
            },
            baseline_noise=76.0
        ),
        EnhancedInterventionSimulation(
            simulation_id="sim_vegetation",
            name="南湖公园植被降噪",
            description="在南湖周边增加植被缓冲带",
            intervention_type="vegetation",
            parameters={
                "vegetation_width": 15.0,
                "vegetation_density": "high"
            },
            baseline_noise=72.0
        )
    ]
    
    for sim in simulations:
        result = twin.simulate_intervention(sim)
        
        print(f"\n  {result.name}:")
        print(f"    描述: {result.description}")
        print(f"    类型: {result.intervention_type}")
        print(f"    基线噪音: {result.baseline_noise:.1f} dB")
        print(f"    预测噪音: {result.predicted_noise:.1f} dB")
        print(f"    预估降低: {result.estimated_db_reduction:.1f} dB")
        print(f"    影响区域: {result.affected_area_percent:.0f}%")
        print(f"    气象调整: {result.meteorological_adjustment:+.1f} dB")
        print(f"    地面调整: {result.ground_adjustment:+.1f} dB")
        print(f"    置信度: {result.confidence:.0%}")
        
        print(f"    各频率影响:")
        for freq, impact in result.frequency_impact.items():
            print(f"      {freq:5}Hz: -{impact:.2f} dB")
    
    print(f"\n长春市特定报告:")
    report = twin.get_changchun_specific_report()
    
    print(f"  报告时间: {report['report_time']}")
    print(f"  季节: {report['season']}")
    print(f"  声导管状态: {report['acoustic_ducting']['status']}")
    print(f"  声导管描述: {report['acoustic_ducting']['description']}")
    print(f"  地面类型: {report['ground_condition']['type']}")
    print(f"  地面状态: {report['ground_condition']['condition']}")
    
    print(f"\n  气象声学调整:")
    ma = report['meteorological_adjustment']
    print(f"    平均声速: {ma['sound_speed']:.2f} m/s")
    print(f"    声速梯度: {ma['sound_speed_gradient']:.6f} s^-1")
    print(f"    折射类型: {ma['refraction_type']}")
    print(f"    折射描述: {ma['refraction_description']}")
    
    print(f"\n  关键区域:")
    for area in report['key_areas']:
        print(f"    {area['area_id']}:")
        print(f"      名称: {area['name']}")
        print(f"      典型噪音级: {area['typical_noise_level']:.1f} dB")
    
    print(f"\n  建议:")
    for i, rec in enumerate(report['recommendations'], 1):
        print(f"    {i}. {rec}")


def main():
    print("=" * 60)
    print("长春市特化声学数字孪生系统")
    print("=" * 60)
    print(f"执行时间: {datetime.now()}")
    
    print("\n" + "=" * 60)
    print("系统概述")
    print("=" * 60)
    print("""
本系统整合了以下模块，实现对长春市声学环境的高保真模拟：

1. 长春市气象局API接入
   - 实时温度、湿度、风速风向数据
   - 温度梯度、风廓线数据
   - 长春市四季典型模式

2. 气象耦合物理模型
   - 温度影响声速计算
   - 风速风向影响声波折射
   - 相对湿度影响高频衰减
   - 声线追踪算法
   - 波前畸变模拟

3. CIM城市信息模型
   - 网格化建筑表面
   - 表面材质吸声系数
   - 红旗街商圈、南湖公园等区域预设
   - 声学交互计算（反射、衍射）

4. 地面效应修正算法
   - 多种地面类型（沥青、草地、积雪等）
   - 地面状态（干燥、湿润、融雪、积雪）
   - 长春市春季融雪模式
   - 干涉效应计算

5. 增强版声学数字孪生系统
   - 整合所有模块
   - 声级网格生成
   - 干预措施模拟
   - 长春市特定报告
""")
    
    weather_data = demonstrate_weather_api()
    
    demonstrate_meteorological_coupling(weather_data)
    
    demonstrate_cim_model()
    
    demonstrate_ground_effect_model()
    
    demonstrate_enhanced_acoustic_twin()
    
    print("\n" + "=" * 60)
    print("示例完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
