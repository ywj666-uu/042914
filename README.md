# 城市声景生态规划师 (Urban Soundscape Ecological Planner)

## 项目简介

"城市声景生态规划师"是一个利用声学指纹识别算法与机器学习模型，实时分析并分类城市噪音源的智能系统。不同于传统的噪音监测，该系统不仅生成可视化的"听觉热力图"，还能结合气象数据与人流密度，预测未来时段的声环境质量，并自动向市政部门推荐最优的"声音景观干预策略"。

## 架构改进 (重构版)

本项目已完成全面的架构重构，针对长春市复杂的城市环境数据，提升了系统的高可用性与可维护性：

### ✅ 配置管理
- **Pydantic Settings** - 支持环境变量和 `.env` 文件
- 所有硬编码参数已外部化
- 支持多环境配置（开发/测试/生产）

### ✅ 错误处理
- **9大类错误码** - 精细化异常分类
- 可重试错误标识
- 结构化错误响应
- 完整的堆栈追踪

### ✅ 日志系统
- **结构化日志** - 支持JSON格式
- **请求ID链路追踪** - 每个请求唯一标识
- 日志轮转与备份
- 多输出目标（控制台/文件）

### ✅ 异步任务队列
- **Celery + Redis** - 生产级异步任务
- **开发环境同步模拟** - 无需外部依赖
- 任务状态追踪
- 超时与取消支持

### ✅ Prometheus监控
- **模型预测延迟** - Histogram指标
- **HTTP请求指标** - 计数、耗时、进行中
- **系统健康状态** - Gauge指标
- **噪音水平与压力评分** - 实时监控

### ✅ 依赖注入容器
- **三种生命周期** - Singleton/Transient/Scoped
- 服务自动注册
- 延迟初始化
- 装饰器支持

### ✅ 真实信号处理
- **Librosa原生处理** - 不再使用随机数模拟
- **信号质量校验** - RMS/SNR/是否静音/是否削波
- 多格式支持（WAV/MP3/FLAC/OGG/M4A）
- 文件大小限制

### ✅ 模型版本管理
- **模型注册表** - JSON格式存储
- 懒加载与热更新
- GPU/CPU自动检测
- 版本回滚支持

## 核心功能

### 1. 声学数据采集与预处理
- 真实Librosa信号处理
- 梅尔频谱图、MFCC、频谱对比、色度特征
- 信号质量评估（RMS/SNR/静音检测/削波检测）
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

## 错误码列表

| 错误码 | 类别 | 描述 | 可重试 |
|--------|------|------|--------|
| AUDIO_001 | AUDIO | 无法读取音频文件 | ✓ |
| AUDIO_002 | AUDIO | 音频解码失败 | ✓ |
| AUDIO_003 | AUDIO | 不支持的音频格式 | ✗ |
| AUDIO_004 | AUDIO | 音频时长不符合要求 | ✗ |
| AUDIO_005 | AUDIO | 采样率不兼容 | ✗ |
| AUDIO_006 | AUDIO | 音频文件过大 | ✗ |
| AUDIO_007 | AUDIO | 音频文件已损坏 | ✗ |
| AUDIO_008 | AUDIO | 音频信号为空或静音 | ✗ |
| MODEL_001 | MODEL | 模型加载失败 | ✓ |
| MODEL_002 | MODEL | 模型推理异常 | ✗ |
| MODEL_003 | MODEL | 模型版本不匹配 | ✗ |
| MODEL_004 | MODEL | 模型文件不存在 | ✗ |
| MODEL_005 | MODEL | 模型未初始化 | ✗ |
| MODEL_006 | MODEL | GPU推理错误 | ✓ |
| MODEL_007 | MODEL | 模型预测超时 | ✓ |
| DATA_001 | DATA | 缺少必要数据 | ✗ |
| DATA_002 | DATA | 数据格式无效 | ✗ |
| DATA_003 | DATA | 数据完整性校验失败 | ✗ |
| DATA_004 | DATA | 数据模式不匹配 | ✗ |
| DATA_005 | DATA | 数据超出有效范围 | ✗ |
| NET_001 | NETWORK | 网络请求超时 | ✓ |
| NET_002 | NETWORK | 网络连接失败 | ✓ |
| NET_003 | NETWORK | API调用失败 | ✓ |
| NET_004 | NETWORK | API认证失败 | ✗ |
| NET_005 | NETWORK | API请求频率超限 | ✓ |
| CONFIG_001 | CONFIG | 缺少配置项 | ✗ |
| CONFIG_002 | CONFIG | 配置值无效 | ✗ |
| CONFIG_003 | CONFIG | 配置类型错误 | ✗ |
| CONFIG_004 | CONFIG | 配置路径无效 | ✗ |
| VAL_001 | VALIDATION | 字段验证失败 | ✗ |
| VAL_002 | VALIDATION | 值超出有效范围 | ✗ |
| VAL_003 | VALIDATION | 格式验证失败 | ✗ |
| VAL_004 | VALIDATION | 缺少必填字段 | ✗ |
| TASK_001 | TASK | 任务提交失败 | ✓ |
| TASK_002 | TASK | 任务执行超时 | ✓ |
| TASK_003 | TASK | 任务已取消 | ✗ |
| TASK_004 | TASK | 任务执行失败 | ✓ |
| TASK_005 | TASK | 任务不存在 | ✗ |
| SYS_001 | SYSTEM | 内存不足 | ✗ |
| SYS_002 | SYSTEM | 磁盘空间不足 | ✗ |
| SYS_003 | SYSTEM | 权限不足 | ✗ |
| SYS_004 | SYSTEM | 系统资源耗尽 | ✗ |
| UNK_001 | UNKNOWN | 未知错误 | - |

## 项目结构

```
042914/
├── src/
│   ├── __init__.py                  # 包初始化
│   │
│   ├── core/                         # 核心基础设施模块 (新增)
│   │   ├── __init__.py
│   │   ├── settings.py                # Pydantic配置管理
│   │   ├── errors.py                  # 错误码与异常类
│   │   ├── logging.py                 # 结构化日志与链路追踪
│   │   ├── container.py               # 依赖注入容器
│   │   ├── tasks.py                   # 异步任务队列
│   │   └── monitoring.py              # Prometheus监控
│   │
│   ├── data_collection/               # 数据采集模块
│   │   ├── __init__.py
│   │   ├── audio_service.py           # 音频服务 (重构版)
│   │   ├── feature_extractor.py       # 特征提取服务 (重构版)
│   │   ├── audio_collector.py         # 旧版采集器 (兼容)
│   │   └── preprocessor.py            # 旧版预处理器 (兼容)
│   │
│   ├── acoustic_fingerprint/          # 声学指纹模块
│   │   ├── __init__.py
│   │   └── fingerprint.py             # 指纹提取与匹配
│   │
│   ├── ml_models/                     # 机器学习模型
│   │   ├── __init__.py
│   │   ├── model_manager.py           # 模型管理服务 (新增)
│   │   └── noise_classifier.py        # 噪音分类器
│   │
│   ├── stress_analysis/               # 压力分析模块
│   │   ├── __init__.py
│   │   └── stress_evaluator.py        # 压力评估引擎
│   │
│   ├── data_integration/              # 数据集成模块
│   │   ├── __init__.py
│   │   └── integration.py             # 气象/人流数据整合
│   │
│   ├── prediction/                    # 预测模块
│   │   ├── __init__.py
│   │   └── sound_predictor.py         # 声环境预测
│   │
│   ├── recommendation/                # 推荐模块
│   │   ├── __init__.py
│   │   └── strategy_recommender.py    # 策略推荐引擎
│   │
│   ├── visualization/                 # 可视化模块
│   │   ├── __init__.py
│   │   └── heatmap.py                 # 热力图生成
│   │
│   └── api/                           # API接口
│       ├── __init__.py
│       ├── app.py                     # FastAPI应用 (重构版)
│       └── main.py                    # 旧版API (兼容)
│
├── main.py                            # 主入口文件
├── requirements.txt                   # Python依赖
├── .env.example                       # 环境变量示例 (新增)
├── README.md                          # 项目文档
├── LICENSE                            # 许可证
└── .gitignore                         # Git忽略配置
```

## 安装与运行

### 环境要求
- Python 3.8+
- pip 包管理器
- (可选) Redis 6.0+ (用于异步任务队列)
- (可选) Prometheus 2.0+ (用于监控)

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置环境变量

```bash
# 复制配置示例
cp .env.example .env

# 编辑配置文件
# 修改 .env 中的配置项（如API密钥、数据库连接等）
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

# 或使用uvicorn直接运行重构版API
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

### 启动Celery Worker (生产环境)

```bash
# 确保Redis已启动
redis-server

# 启动Celery Worker
celery -A src.core.tasks worker --loglevel=info
```

### API文档

启动服务器后访问：
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Metrics**: http://localhost:9090/metrics

## API端点说明

### 1. 噪音分析 `POST /api/noise/analyze`
分析音频数据，识别噪音类型，评估心理压力影响。

**Request Body:**
- `audio_file`: 上传音频文件（支持WAV/MP3/FLAC/OGG/M4A）
- `sensor_id`: 传感器ID
- `location_x/location_y`: 地理位置坐标

**Response:**
```json
{
    "status": "success",
    "request_id": "uuid-string",
    "audio_quality": {
        "rms": 0.05,
        "snr_estimate": 25.5,
        "is_silent": false,
        "is_clipped": false,
        "quality_score": 0.85
    },
    "classification": {
        "predicted_class": "traffic",
        "confidence": 0.92,
        "all_probabilities": {
            "traffic": 0.92,
            "construction": 0.03,
            "...": 0.05
        }
    },
    "stress_assessment": {
        "overall_stress_score": 0.75,
        "stress_level": "high",
        "health_recommendations": [],
        "risk_indicators": []
    }
}```

## API端点列表

| 方法 | 路径 | 描述 |
|------|------|------|
| GET | `/` | 根路径 |
| GET | `/api/health` | 健康检查 |
| GET | `/metrics` | Prometheus指标 |
| POST | `/api/noise/analyze` | 同步音频分析 |
| POST | `/api/noise/analyze/async` | 异步音频分析 |
| GET | `/api/tasks` | 任务列表 |
| GET | `/api/tasks/{task_id}` | 任务状态查询 |
| POST | `/api/predict/future` | 声环境预测 |
| POST | `/api/recommend/strategies` | 策略推荐 |
| POST | `/api/visualization/heatmap` | 热力图生成 |
| POST |`/api/integrated/analysis` | 综合分析 |
| GET | `/api/stress/trend` | 压力趋势 |
| GET | `/api/models` |模型信息 |

## 配置变量说明

所有配置变量均可通过环境变量设置，支持 `AUDIO_*`, `MODEL_*`, `QUEUE_*`, `LOG_*`, `MONITOR_*`, `ERROR_*`等前缀格式。详细配置见 `.env.example` 文件。

## 快速开始指南

### 方式一: 开发环境（无需外部依赖）

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 启动服务器
python main.py

# 3. 访问文档
# http://localhost:8000/docs
```

### 方式二: 生产环境（完整功能）

```bash
# 1. 启动Redis
docker run -d -p 6379:6379 redis:alpine

# 2. 复制配置
cp .env.example .env
# 编辑 .env，设置 QUEUE_USE_MOCK=false

# 3. 启动API服务器
uvicorn src.api.app:app --host 0.0.0.0 --port 8000

# 4. 启动Celery Worker (新开终端)
celery -A src.core.tasks worker --loglevel=info

# 5. (可选)启动Prometheus监控
# 配置 prometheus.yml 抓取 metrics端点
```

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

### 核心框架
- **语言**: Python 3.8+
- **Web框架**: FastAPI 0.100+
- **配置管理**: Pydantic Settings 2.0+

### 音频处理
- **音频处理**: librosa 0.10+, soundfile 0.12+
- **图像处理**: opencv-python 4.5+

### 机器学习
- **传统ML**: scikit-learn 1.3+
- **深度学习**: TensorFlow/Keras 2.13+

### 异步任务
- **任务队列**: Celery 5.3+
- **消息中间件**: Redis 4.5+

### 监控运维
- **监控指标**: prometheus-client 0.17+
- **系统监控**: psutil 5.9+

### 数据处理
- **数据计算**: numpy 1.25+, scipy 1.11+
- **数据处理**: pandas 2.0+
- **数据存储**: joblib 1.3+

### 可视化
- **可视化**: matplotlib 3.7+, seaborn 0.12+

### 网络
- **HTTP客户端**: httpx 0.24+, requests 2.31+
- **文件上传**: python-multipart 0.0.6+

## 开发说明

### 添加新的噪音类型

1. 修改环境变量或配置文件:
```python
# .env
MODEL_NOISE_CLASSES=traffic,construction,crowd,wind,rain,bird,siren,music,other,new_type
```

2. 或通过代码注册:
```python
from src.core.settings import get_settings
settings = get_settings()
settings.model.noise_classes.append("new_type")
```

### 自定义干预策略

在 `src/recommendation/strategy_recommender.py` 的 `StrategyDatabase._initialize_default_strategies` 方法中添加新策略。

### 调整预测模型参数

通过环境变量设置:
```bash
# .env
PREDICT_GB_N_ESTIMATORS=300
PREDICT_GB_MAX_DEPTH=10
PREDICT_LEARNING_RATE=0.03
```

### 扩展监控指标

在 `src/core/monitoring.py` 中添加新的 metric 定义，使用 `metrics_manager.record_noise_level()` 和 `metrics_manager.record_stress_score()` 等方法记录业务指标。

## 部署建议

### 开发环境

使用模拟模式，无需外部依赖：
```bash
# .env
ENVIRONMENT=development
QUEUE_USE_MOCK=true
DEBUG=true
```

### 测试环境

部分启用外部服务：
```bash
# .env
ENVIRONMENT=staging
QUEUE_USE_MOCK=false
QUEUE_BROKER_URL=redis://redis:6379/0
DEBUG=true
```

### 生产环境

完全启用生产级功能：
```bash
# .env
ENVIRONMENT=production
QUEUE_USE_MOCK=false
QUEUE_BROKER_URL=redis://redis:6379/0
DEBUG=false
ERROR_RETURN_DETAILED_ERRORS=false
ERROR_INCLUDE_TRACEBACK=false
```

### Docker部署

参考以下Dockerfile模板：
```dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 9090

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题或建议，请通过以下方式联系：
- 提交 GitHub Issue
- 发送邮件至项目维护者

## 更新日志

### v2.0.0 (重构版)
- ✅ 引入 Pydantic Settings 配置管理
- ✅ 精细化错误码与异常分类
- ✅ 结构化日志与请求ID链路追踪
- ✅ 异步任务队列（Celery/Redis）
- ✅ Prometheus 监控集成
- ✅ 依赖注入容器
- ✅ 真实 Librosa 信号处理
- ✅ 预训练模型加载与版本管理
- ✅ 重构 API 层

### v1.0.0
- ✅ 初始版本发布
- ✅ 核心功能实现
- ✅ 基础 API 接口
