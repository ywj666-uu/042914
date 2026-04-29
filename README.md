# 城市声景生态规划师 (Urban Soundscape Ecological Planner)

## 项目简介

"城市声景生态规划师"是一个利用声学指纹识别算法与机器学习模型，实时分析并分类城市噪音源的智能系统。不同于传统的噪音监测，该系统不仅生成可视化的"听觉热力图"，还能结合气象数据与人流密度，预测未来时段的声环境质量，并自动向市政部门推荐最优的"声音景观干预策略"。

## 核心功能

### 1. 声学数据采集与预处理
- 麦克风阵列音频数据模拟采集
- 梅尔频谱图、MFCC等声学特征提取
- 支持实时流式处理和批量文件处理

### 2. 声学指纹识别
- 基于频谱峰值检测的指纹生成算法
- 局部敏感哈希(LSH)高效匹配
- 时间偏移一致性验证

### 3. 机器学习噪音分类
- 传统机器学习模型（随机森林、梯度提升）
- 深度学习CNN模型（基于梅尔频谱图）
- 混合分类器（传统特征+CNN特征融合）
- 支持9种城市噪音类型分类

### 4. 心理压力评估
- 基于噪音类型、分贝水平、持续时间的综合评分
- 时段权重系数（夜间、午休、高峰时段）
- 健康建议和风险指标自动生成
- 历史数据趋势分析

### 5. 多维度数据集成
- 气象数据（温度、湿度、风速、降水）
- 人流密度数据（行人、车辆、拥堵等级）
- 噪音放大因子计算

### 6. 声环境预测
- 基于梯度提升回归的分贝值预测
- 置信区间估计
- 噪音类型概率分布预测
- 多维度贡献因子分析
- 高风险时段识别

### 7. 干预策略推荐
- 5大策略类别：
  - 交通管理（动态信号灯、限行措施）
  - 绿色基础设施（绿植隔离带、垂直绿化）
  - 声音掩蔽（白噪音系统、动态声景）
  - 城市规划（噪音分区、步行友好设计）
  - 时间管制（分时段施工、弹性工作制）
- 智能策略筛选与评分
- 速赢策略与长期规划分类
- 影响分析与成本评估

### 8. 可视化热力图
- 分贝水平热力图（绿→黄→红渐变）
- 心理压力指数热力图
- IDW反距离加权空间插值
- 传感器点位标注
- 动态动画热力图生成
- JSON/图片格式导出

## 项目结构

```
042914/
├── src/
│   ├── __init__.py              # 包初始化
│   ├── config.py                # 全局配置
│   │
│   ├── data_collection/          # 数据采集模块
│   │   ├── __init__.py
│   │   ├── audio_collector.py    # 音频采集器
│   │   └── preprocessor.py       # 声学特征提取
│   │
│   ├── acoustic_fingerprint/     # 声学指纹模块
│   │   ├── __init__.py
│   │   └── fingerprint.py        # 指纹提取与匹配
│   │
│   ├── ml_models/                # 机器学习模型
│   │   ├── __init__.py
│   │   └── noise_classifier.py   # 噪音分类器
│   │
│   ├── stress_analysis/          # 压力分析模块
│   │   ├── __init__.py
│   │   └── stress_evaluator.py   # 压力评估引擎
│   │
│   ├── data_integration/         # 数据集成模块
│   │   ├── __init__.py
│   │   └── integration.py        # 气象/人流数据整合
│   │
│   ├── prediction/               # 预测模块
│   │   ├── __init__.py
│   │   └── sound_predictor.py    # 声环境预测
│   │
│   ├── recommendation/           # 推荐模块
│   │   ├── __init__.py
│   │   └── strategy_recommender.py # 策略推荐引擎
│   │
│   ├── visualization/            # 可视化模块
│   │   ├── __init__.py
│   │   └── heatmap.py            # 热力图生成
│   │
│   └── api/                      # API接口
│       ├── __init__.py
│       └── main.py               # FastAPI应用
│
├── main.py                        # 主入口文件
├── requirements.txt               # Python依赖
├── README.md                      # 项目文档
├── LICENSE                        # 许可证
└── .gitignore                     # Git忽略配置
```

## 安装与运行

### 环境要求
- Python 3.8+
- pip 包管理器

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行示例

```bash
# 运行示例演示
python main.py --example
```

### 启动API服务器

```bash
# 启动API服务器 (默认端口8000)
python main.py

# 或使用uvicorn直接运行
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### API文档

启动服务器后访问：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## API接口说明

### 1. 噪音分析 `/api/noise/analyze`
分析音频数据，识别噪音类型，评估心理压力影响。

### 2. 声环境预测 `/api/predict/future`
结合气象和人流数据，预测未来时段的声环境质量。

### 3. 策略推荐 `/api/recommend/strategies`
基于当前噪音状况，智能推荐最优干预策略。

### 4. 热力图生成 `/api/visualization/heatmap`
生成可视化的声景热力图和压力热力图。

### 5. 综合分析 `/api/integrated/analysis`
执行完整的分析流程：采集→分类→评估→推荐。

### 6. 压力趋势 `/api/stress/trend`
获取历史压力数据的趋势分析。

## 噪音类型分类

系统支持以下9种城市噪音类型：

| 类型 | 描述 | 典型场景 |
|------|------|----------|
| traffic | 交通噪音 | 道路车辆、引擎声 |
| construction | 施工噪音 | 建筑施工、机械作业 |
| crowd | 人群喧哗 | 步行街、商圈 |
| wind | 风声 | 自然风力 |
| rain | 雨声 | 降水天气 |
| bird | 鸟鸣 | 公园、绿化区 |
| siren | 警笛声 | 紧急车辆 |
| music | 音乐声 | 商业场所 |
| other | 其他 | 未分类噪音 |

## 压力等级划分

| 等级 | 评分范围 | 描述 |
|------|----------|------|
| 低 | 0.0 - 0.3 | 声环境良好，对心理健康影响较小 |
| 中 | 0.3 - 0.6 | 建议使用隔音设备，适度放松 |
| 高 | 0.6 - 1.0 | 强烈建议降噪措施，必要时咨询专业医生 |

## 技术栈

- **语言**: Python 3.8+
- **Web框架**: FastAPI
- **音频处理**: librosa, soundfile
- **机器学习**: scikit-learn, TensorFlow/Keras
- **数据处理**: numpy, pandas
- **可视化**: matplotlib
- **数据存储**: joblib, JSON

## 开发说明

### 添加新的噪音类型
在 `src/config.py` 的 `ModelConfig.noise_classes` 中添加新类型。

### 自定义干预策略
在 `src/recommendation/strategy_recommender.py` 的 `StrategyDatabase._initialize_default_strategies` 方法中添加新策略。

### 调整预测模型参数
修改 `src/prediction/sound_predictor.py` 中的模型超参数。

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题或建议，请通过以下方式联系：
- 提交 GitHub Issue
- 发送邮件至项目维护者