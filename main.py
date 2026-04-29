#!/usr/bin/env python
"""
城市声景生态规划师 - 主入口文件

使用方法:
1. 运行API服务器: python main.py
2. 或使用示例: python main.py --example
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def run_api_server():
    """启动API服务器"""
    import uvicorn
    from src.api.app import app
    
    print("=" * 70)
    print("  城市声景生态规划师 - API服务器 (重构版)")
    print("=" * 70)
    print("\n📋 架构改进:")
    print("  ✓ Pydantic Settings 配置管理")
    print("  ✓ 精细化错误处理 (9大类错误码)")
    print("  ✓ 结构化日志与请求ID追踪")
    print("  ✓ 异步任务队列 (Celery/Redis)")
    print("  ✓ Prometheus 监控集成")
    print("  ✓ 依赖注入容器")
    print("  ✓ 真实Librosa信号处理")
    print("  ✓ 预训练模型加载与版本管理")
    
    print("\n📁 API文档地址:")
    print("  - Swagger UI: http://localhost:8000/docs")
    print("  - ReDoc: http://localhost:8000/redoc")
    print("  - Metrics: http://localhost:9090/metrics")
    
    print("\n🔌 新增端点:")
    print("  - POST /api/noise/analyze/async  异步音频分析")
    print("  - GET  /api/tasks               任务列表")
    print("  - GET  /api/tasks/{task_id}     任务状态查询")
    print("  - GET  /api/models              模型信息")
    print("  - GET  /metrics                 Prometheus指标")
    
    print("\n⚙️  配置文件:")
    print("  - 复制 .env.example 为 .env")
    print("  - 修改环境变量配置")
    
    print("=" * 70)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)

def run_example():
    """运行示例演示"""
    import numpy as np
    from datetime import datetime
    
    print("=" * 60)
    print("  城市声景生态规划师 - 示例演示")
    print("=" * 60)
    
    print("\n[1] 初始化模块...")
    from src.data_collection.audio_collector import AudioCollector
    from src.data_collection.preprocessor import AudioPreprocessor
    from src.stress_analysis.stress_evaluator import StressEvaluator
    from src.data_integration.integration import DataIntegrator
    from src.recommendation.strategy_recommender import StrategyRecommender
    from src.visualization.heatmap import SoundHeatmapGenerator
    
    print("[2] 模拟音频数据采集...")
    collector = AudioCollector(sensor_id="demo_sensor", location=(116.40, 39.90))
    audio_data = collector.collect(simulate=True)
    
    print(f"   - 采集类型: {audio_data.get('simulated_type', 'unknown')}")
    print(f"   - 分贝水平: {audio_data['metadata'].db_level:.2f} dB")
    print(f"   - 采样率: {audio_data['metadata'].sample_rate} Hz")
    
    print("\n[3] 声学特征提取...")
    preprocessor = AudioPreprocessor()
    features = preprocessor.preprocess(audio_data['signal'])
    
    print(f"   - 梅尔频谱图形状: {features.mel_spectrogram.shape}")
    print(f"   - MFCC特征形状: {features.mfcc.shape}")
    print(f"   - 平均RMS: {np.mean(features.rms):.4f}")
    print(f"   - 过零率: {np.mean(features.zero_crossing_rate):.4f}")
    
    print("\n[4] 心理压力评估...")
    stress_evaluator = StressEvaluator()
    noise_type = audio_data.get('simulated_type', 'traffic')
    
    stress_assessment = stress_evaluator.evaluate(
        noise_type=noise_type,
        db_level=audio_data['metadata'].db_level,
        duration_minutes=60.0
    )
    
    print(f"   - 整体压力评分: {stress_assessment.overall_stress_score:.4f}")
    print(f"   - 压力等级: {stress_assessment.stress_level}")
    print(f"   - 贡献因子: {stress_assessment.contributing_factors}")
    print(f"   - 健康建议:")
    for rec in stress_assessment.health_recommendations:
        print(f"     * {rec}")
    if stress_assessment.risk_indicators:
        print(f"   - 风险指标:")
        for risk in stress_assessment.risk_indicators:
            print(f"     ! {risk}")
    
    print("\n[5] 环境数据集成...")
    data_integrator = DataIntegrator()
    integrated = data_integrator.get_integrated_data(
        location=(116.40, 39.90),
        area_type='commercial'
    )
    
    print(f"   - 温度: {integrated.weather.temperature:.1f}°C")
    print(f"   - 湿度: {integrated.weather.humidity:.1f}%")
    print(f"   - 风速: {integrated.weather.wind_speed:.1f} m/s")
    print(f"   - 人流量: {integrated.people_flow.pedestrian_count} 人")
    print(f"   - 车流量: {integrated.people_flow.vehicle_count} 辆")
    print(f"   - 拥堵等级: {integrated.people_flow.congestion_level:.2f}")
    print(f"   - 噪音放大因子: {integrated.additional_features.get('noise_amplification_factor', 1.0):.2f}")
    
    print("\n[6] 干预策略推荐...")
    strategy_recommender = StrategyRecommender()
    
    current_noise = {
        'db_level': audio_data['metadata'].db_level,
        'noise_type': noise_type,
        'noise_types': {noise_type: 1.0}
    }
    
    predicted_noise = {
        'db_level': audio_data['metadata'].db_level * 1.05,
        'trend': 'stable'
    }
    
    recommendation = strategy_recommender.recommend(
        current_noise=current_noise,
        predicted_noise=predicted_noise,
        location=(116.40, 39.90),
        area_type='commercial'
    )
    
    print(f"   - 推荐置信度: {recommendation.confidence_score:.2%}")
    print(f"   - 首要策略 ({len(recommendation.primary_strategies)} 项):")
    for s in recommendation.primary_strategies[:3]:
        print(f"     * [{s.strategy_id}] {s.name}")
        print(f"       预期影响: {s.expected_impact:.0%} | 成本: {s.implementation_cost} | 时间: {s.time_to_implement}")
    
    if recommendation.quick_wins:
        print(f"   - 速赢策略 ({len(recommendation.quick_wins)} 项):")
        for s in recommendation.quick_wins[:2]:
            print(f"     * {s.name} (成本: {s.implementation_cost})")
    
    print("\n[7] 影响分析...")
    impact = recommendation.impact_analysis
    print(f"   - 当前分贝: {impact.get('current_db', 'N/A')} dB")
    print(f"   - 预期降低: {impact.get('expected_reduction_db', 'N/A'):.1f} dB")
    print(f"   - 预期最终: {impact.get('expected_final_db', 'N/A'):.1f} dB")
    print(f"   - 成本分布: {impact.get('cost_distribution', {})}")
    
    print("\n[8] 热力图数据生成...")
    heatmap_generator = SoundHeatmapGenerator()
    
    sensor_data = [
        {'x': 116.38, 'y': 39.90, 'db_level': 72.5, 'noise_type': 'traffic', 'stress_score': 0.65},
        {'x': 116.40, 'y': 39.92, 'db_level': 65.3, 'noise_type': 'crowd', 'stress_score': 0.45},
        {'x': 116.42, 'y': 39.90, 'db_level': 78.2, 'noise_type': 'construction', 'stress_score': 0.78},
        {'x': 116.40, 'y': 39.88, 'db_level': 58.9, 'noise_type': 'wind', 'stress_score': 0.22},
        {'x': 116.39, 'y': 39.91, 'db_level': 70.1, 'noise_type': 'traffic', 'stress_score': 0.58},
    ]
    
    heatmap_data = heatmap_generator.generate_heatmap_data(
        sensor_data=sensor_data,
        bounds=(116.37, 39.87, 116.43, 39.93),
        resolution=(100, 100)
    )
    
    export_data = heatmap_generator.export_heatmap_json(heatmap_data)
    
    print(f"   - 传感器数量: {len(heatmap_data.points)}")
    print(f"   - 热力图分辨率: {heatmap_data.resolution}")
    print(f"   - 统计信息:")
    stats = export_data['statistics']
    print(f"     * 最小分贝: {stats['min_db']:.1f} dB")
    print(f"     * 最大分贝: {stats['max_db']:.1f} dB")
    print(f"     * 平均分贝: {stats['mean_db']:.1f} dB")
    print(f"     * 75dB以上区域: {stats['high_noise_areas']['above_75db']:.1%}")
    print(f"     * 85dB以上区域: {stats['high_noise_areas']['above_85db']:.1%}")
    
    print("\n" + "=" * 60)
    print("  示例演示完成！")
    print("=" * 60)
    print("\n下一步操作:")
    print("  1. 运行 'python main.py' 启动API服务器")
    print("  2. 访问 http://localhost:8000/docs 查看API文档")
    print("  3. 使用各模块进行自定义分析")

def main():
    parser = argparse.ArgumentParser(
        description="城市声景生态规划师 - 利用声学指纹识别和机器学习分析城市噪音"
    )
    
    parser.add_argument(
        '--api',
        action='store_true',
        help='启动API服务器 (默认行为)'
    )
    
    parser.add_argument(
        '--example',
        action='store_true',
        help='运行示例演示'
    )
    
    args = parser.parse_args()
    
    if args.example:
        run_example()
    else:
        run_api_server()

if __name__ == "__main__":
    main()
