"""
季节性环境耦合计算模块使用示例
针对长春4月气候特征的动态修正
"""

from datetime import datetime
from typing import Dict, Any

from src.core.seasonal_environment_coupling import (
    SeasonalEnvironmentCoupling,
    SeasonalEnvironmentalFactors,
    WetnessAdjustedCoefficients,
    SurfaceWetnessLevel,
    SnowCoverStatus,
    get_seasonal_environment_coupling
)

from src.core.changchun_cim_model import (
    ChangchunCIMModel,
    SurfaceGridCell,
    SurfaceMaterial,
    get_changchun_cim_model
)


def demonstrate_seasonal_environment_coupling():
    print("=" * 60)
    print("季节性环境耦合计算模块 - 长春4月气候特征示例")
    print("=" * 60)
    print(f"当前时间: {datetime.now()}")
    
    print("\n" + "-" * 60)
    print("1. 基础环境因素计算")
    print("-" * 60)
    
    seasonal_coupling = get_seasonal_environment_coupling()
    
    print("\n场景1: 4月清晨 (清晨5时，轻度融雪")
    factors_early = seasonal_coupling.calculate_environmental_factors(
        air_temperature=-2.0,
        relative_humidity=65.0,
        snow_depth_cm=8.0,
        hour_of_day=5,
        month=4
    )
    
    print(f"  气温: {factors_early.air_temperature:.1f}°C")
    print(f"  湿度: {factors_early.relative_humidity:.1f}%")
    print(f"  积雪深度: {factors_early.snow_depth_cm:.1f} cm")
    print(f"  地面湿润度: {factors_early.surface_wetness.value}")
    print(f"  湿润因子: {factors_early.wetness_factor:.2f}")
    print(f"  积雪状态: {factors_early.snow_cover_status.value}")
    print(f"  融雪状态: {'是' if factors_early.melting_status else '否'}")
    print(f"  融雪速率: {factors_early.melting_rate_cm_hour:.2f} cm/h")
    print(f"  声速: {factors_early.sound_speed:.2f} m/s")
    print(f"  空气吸收系数(1kHz): {factors_early.air_absorption_1khz:.6f} m^-1")
    
    print("\n场景2: 4月正午 (正午12时，融雪高峰期)")
    factors_noon = seasonal_coupling.calculate_environmental_factors(
        air_temperature=8.0,
        relative_humidity=55.0,
        snow_depth_cm=5.0,
        hour_of_day=12,
        month=4
    )
    
    print(f"  气温: {factors_noon.air_temperature:.1f}°C")
    print(f"  湿度: {factors_noon.relative_humidity:.1f}%")
    print(f"  积雪深度: {factors_noon.snow_depth_cm:.1f} cm")
    print(f"  地面湿润度: {factors_noon.surface_wetness.value}")
    print(f"  湿润因子: {factors_noon.wetness_factor:.2f}")
    print(f"  积雪状态: {factors_noon.snow_cover_status.value}")
    print(f"  融雪状态: {'是' if factors_noon.melting_status else '否'}")
    print(f"  融雪速率: {factors_noon.melting_rate_cm_hour:.2f} cm/h")
    print(f"  声速: {factors_noon.sound_speed:.2f} m/s")
    print(f"  空气吸收系数(1kHz): {factors_noon.air_absorption_1khz:.6f} m^-1")
    
    print("\n" + "-" * 60)
    print("2. 湿润增益因子与吸声系数调整")
    print("-" * 60)
    
    ground_types = ["asphalt", "concrete", "grass", "dirt"]
    frequencies = [125, 250, 500, 1000, 2000, 4000, 8000]
    
    print("\n干燥条件下的基础吸声系数 (1kHz):")
    for gt in ground_types:
        response = seasonal_coupling.get_frequency_dependent_response(gt, factors_early)
        base_1khz = response.get(1000)
        if base_1khz:
            print(f"  {gt}: 吸声系数={base_1khz.original_absorption:.4f}, 反射系数={base_1khz.original_reflection:.4f}")
    
    print("\n融雪高峰时的吸声系数调整 (1kHz):")
    for gt in ground_types:
        response = seasonal_coupling.get_frequency_dependent_response(gt, factors_noon)
        adjusted_1khz = response.get(1000)
        if adjusted_1khz:
            print(f"\n  {gt}:")
            print(f"    原始吸声系数: {adjusted_1khz.original_absorption:.4f}")
            print(f"    调整后吸声系数: {adjusted_1khz.adjusted_absorption:.4f}")
            print(f"    湿润增益因子: {adjusted_1khz.wetness_gain_factor:.2f}x")
            print(f"    低频反射增强: {adjusted_1khz.low_freq_reflection_enhancement:.2f}x")
            print(f"    高频吸收增加: {adjusted_1khz.high_freq_absorption_increase:.2f}x")
            print(f"    有效吸声系数: {adjusted_1khz.effective_absorption:.4f}")
            print(f"    有效反射系数: {adjusted_1khz.effective_reflection:.4f}")
    
    print("\n" + "-" * 60)
    print("3. 频率依赖性分析")
    print("-" * 60)
    
    print("\n沥青路面 - 不同频率的吸声系数变化 (融雪高峰):")
    asphalt_response = seasonal_coupling.get_frequency_dependent_response("asphalt", factors_noon)
    
    print(f"{'频率':>8} {'原始α':>10} {'调整后α':>10} {'增益因子':>10} {'变化%':>10}")
    print("-" * 55)
    
    for freq in frequencies:
        coeff = asphalt_response.get(freq)
        if coeff:
            change_pct = (coeff.adjusted_absorption - coeff.original_absorption) / coeff.original_absorption * 100 if coeff.original_absorption > 0 else 0
            print(f"{freq:>8}Hz {coeff.original_absorption:>10.4f} {coeff.adjusted_absorption:>10.4f} {coeff.wetness_gain_factor:>10.2f}x {change_pct:>+10.1f}%")
    
    print("\n草地 - 不同频率的吸声系数变化 (融雪高峰):")
    grass_response = seasonal_coupling.get_frequency_dependent_response("grass", factors_noon)
    
    print(f"{'频率':>8} {'原始α':>10} {'调整后α':>10} {'增益因子':>10} {'变化%':>10}")
    print("-" * 55)
    
    for freq in frequencies:
        coeff = grass_response.get(freq)
        if coeff:
            change_pct = (coeff.adjusted_absorption - coeff.original_absorption) / coeff.original_absorption * 100 if coeff.original_absorption > 0 else 0
            print(f"{freq:>8}Hz {coeff.original_absorption:>10.4f} {coeff.adjusted_absorption:>10.4f} {coeff.wetness_gain_factor:>10.2f}x {change_pct:>+10.1f}%")
    
    print("\n" + "-" * 60)
    print("4. 长春4月环境报告")
    print("-" * 60)
    
    report = seasonal_coupling.get_changchun_april_report(
        hour_of_day=12,
        snow_depth_cm=5.0,
        air_temperature=8.0
    )
    
    print(f"\n报告时间: {report['report_time']}")
    print(f"小时: {report['hour_of_day']}时")
    print(f"是4月: {report['is_april']}")
    
    print("\n环境因素:")
    env_factors = report['environmental_factors']
    print(f"  气温: {env_factors['air_temperature']:.1f}°C")
    print(f"  湿度: {env_factors['relative_humidity']:.1f}%")
    print(f"  声速: {env_factors['sound_speed']:.1f} m/s")
    print(f"  地面湿润度: {env_factors['surface_wetness']}")
    print(f"  积雪状态: {env_factors['snow_cover_status']}")
    print(f"  融雪状态: {env_factors['melting_status']}")
    print(f"  融雪速率: {env_factors['melting_rate_cm_hour']:.2f} cm/h")
    
    print("\n融雪模式:")
    melting_pattern = report['melting_pattern']
    print(f"  温度范围: {melting_pattern['temperature_range']}")
    print(f"  融化速率: {melting_pattern['melting_rate_cm_hour']} cm/h")
    print(f"  湿润度等级: {melting_pattern['wetness_level']}")
    
    print("\n关键观察:")
    for i, obs in enumerate(report['key_observations'], 1):
        print(f"  {i}. {obs}")
    
    print("\n声学影响:")
    for i, imp in enumerate(report['acoustic_implications'], 1):
        print(f"  {i}. {imp}")
    
    print("\n" + "-" * 60)
    print("5. ChangchunCIMModel整合季节性环境耦合")
    print("-" * 60)
    
    cim_model = get_changchun_cim_model()
    
    print("\n更新季节性环境因素到CIM模型:")
    updated_factors = cim_model.update_seasonal_environmental_factors(
        air_temperature=8.0,
        relative_humidity=55.0,
        snow_depth_cm=5.0,
        hour_of_day=12,
        month=4
    )
    
    print(f"  更新完成: T={updated_factors.air_temperature:.1f}°C, "
          f"湿润度={updated_factors.surface_wetness.value}")
    
    print("\n获取长春4月环境报告 (CIM模型):")
    cim_report = cim_model.get_changchun_april_environmental_report(
        hour_of_day=12,
        snow_depth_cm=5.0,
        air_temperature=8.0
    )
    
    print(f"  网格单元状态:")
    grid_status = cim_report.get('grid_cell_status', {})
    print(f"    总调整单元数: {grid_status.get('total_adjusted', 0)}")
    print(f"    湿润单元数: {grid_status.get('wet_cells', 0)}")
    print(f"    融雪单元数: {grid_status.get('melting_cells', 0)}")
    
    print("\n  频率响应比较:")
    freq_comp = cim_report.get('frequency_response_comparison', {})
    
    print(f"    干燥条件 vs 湿润条件 vs 融雪条件")
    
    freq_comparison = freq_comp.get('changes', {})
    if freq_comparison:
        for freq_str, changes in freq_comparison.items():
            print(f"\n      {freq_str}Hz:")
            print(f"        低频反射增强: {changes.get('low_freq_reflection_enhancement', 1.0):.2f}x")
            print(f"        高频吸收增加: {changes.get('high_freq_absorption_increase', 1.0):.2f}x")
            print(f"        沥青吸声变化: {changes.get('asphalt_alpha_change_pct', 0):+.1f}%")
            print(f"        草地吸声变化: {changes.get('grass_alpha_change_pct', 0):+.1f}%")
    
    print("\n" + "-" * 60)
    print("6. 春季融雪声学特性总结")
    print("-" * 60)
    
    characteristics = cim_model.get_spring_melting_acoustic_characteristics()
    
    print(f"\n描述: {characteristics['description']}")
    
    print("\n关键特性:")
    for i, char in enumerate(characteristics['key_characteristics'], 1):
        print(f"  {i}. {char}")
    
    print("\n频率响应总结:")
    freq_summary = characteristics['frequency_response_summary']
    for band, info in freq_summary.items():
        print(f"\n  {band}:")
        print(f"    反射变化: {info['reflection_change']}")
        print(f"    吸收变化: {info['absorption_change']}")
        print(f"    影响: {info['effect']}")
    
    print("\n时间变化特性:")
    time_var = characteristics['time_variation']
    for time_period, desc in time_var.items():
        print(f"  {time_period}: {desc}")
    
    print("\n建议:")
    for i, rec in enumerate(characteristics['recommendations'], 1):
        print(f"  {i}. {rec}")
    
    print("\n" + "=" * 60)
    print("示例完成")
    print("=" * 60)
    
    return {
        "seasonal_coupling": seasonal_coupling,
        "cim_model": cim_model,
        "factors_early": factors_early,
        "factors_noon": factors_noon,
        "report": report,
        "cim_report": cim_report
    }


def demonstrate_typical_use_cases():
    print("\n" + "=" * 60)
    print("典型使用场景示例")
    print("=" * 60)
    
    seasonal_coupling = get_seasonal_environment_coupling()
    cim_model = get_changchun_cim_model()
    
    print("\n场景A: 实时监测系统集成")
    print("-" * 40)
    
    def update_ground_acoustics(
        air_temperature: float,
        relative_humidity: float,
        snow_depth_cm: float,
        hour_of_day: int
    ) -> Dict[str, Any]:
        factors = cim_model.update_seasonal_environmental_factors(
            air_temperature=air_temperature,
            relative_humidity=relative_humidity,
            snow_depth_cm=snow_depth_cm,
            hour_of_day=hour_of_day,
            month=4
        )
        
        return {
            "wetness_level": factors.surface_wetness.value,
            "wetness_factor": factors.wetness_factor,
            "is_melting": factors.melting_status,
            "sound_speed": factors.sound_speed
        }
    
    print("\n模拟每小时更新:")
    hourly_data = [
        (6, -1.0, 70.0, 7.0),
        (9, 3.0, 60.0, 6.5),
        (12, 8.0, 50.0, 5.0),
        (15, 6.0, 55.0, 4.5),
        (18, 1.0, 65.0, 4.0),
        (21, -3.0, 75.0, 3.8),
    ]
    
    print(f"{'小时':>6} {'气温':>8} {'湿度':>8} {'积雪':>8} {'湿润度':>16} {'融雪':>6} {'声速':>8}")
    print("-" * 70)
    
    for hour, temp, humidity, snow in hourly_data:
        result = update_ground_acoustics(temp, humidity, snow, hour)
        print(f"{hour:>6} {temp:>8.1f}°C {humidity:>8.1f}% {snow:>8.1f}cm {result['wetness_level']:>16} {'是' if result['is_melting'] else '否':>6} {result['sound_speed']:>8.1f}")
    
    print("\n场景B: 降噪效果评估")
    print("-" * 40)
    
    def estimate_noise_reduction_adjustment(
        base_reduction_db: float,
        ground_type: str,
        frequency: float,
        environmental_factors: SeasonalEnvironmentalFactors
    ) -> float:
        response = seasonal_coupling.get_frequency_dependent_response(
            ground_type, environmental_factors
        )
        
        coeff = response.get(frequency)
        if coeff:
            absorption_ratio = coeff.effective_absorption / coeff.original_absorption
            
            if frequency <= 250:
                if coeff.low_freq_reflection_enhancement > 1.0:
                    adjustment = -1.5
                else:
                    adjustment = 0.0
            elif frequency >= 2000:
                adjustment = min(3.0, absorption_ratio * 2.0)
            else:
                adjustment = absorption_ratio * 1.0
            
            return base_reduction_db + adjustment
        
        return base_reduction_db
    
    factors_noon = seasonal_coupling.calculate_environmental_factors(
        air_temperature=8.0,
        relative_humidity=55.0,
        snow_depth_cm=5.0,
        hour_of_day=12,
        month=4
    )
    
    base_reduction = 5.0
    ground_types_eval = ["asphalt", "grass", "concrete"]
    frequencies_eval = [125, 1000, 4000]
    
    print("\n融雪高峰期降噪效果调整 (基础降噪=5.0dB):")
    print(f"\n{'地面类型':>12} {'频率':>10} {'原始降噪':>10} {'调整后降噪':>12} {'调整量':>10}")
    print("-" * 60)
    
    for gt in ground_types_eval:
        for freq in frequencies_eval:
            adjusted = estimate_noise_reduction_adjustment(
                base_reduction, gt, freq, factors_noon
            )
            delta = adjusted - base_reduction
            print(f"{gt:>12} {freq:>8}Hz {base_reduction:>10.1f}dB {adjusted:>12.1f}dB {delta:>+10.1f}dB")
    
    print("\n" + "-" * 60)
    print("使用场景示例完成")
    print("-" * 60)


if __name__ == "__main__":
    results = demonstrate_seasonal_environment_coupling()
    demonstrate_typical_use_cases()
