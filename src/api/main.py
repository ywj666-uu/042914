from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime
import numpy as np
import os

from src.config import config
from src.data_collection.audio_collector import AudioCollector
from src.data_collection.preprocessor import AudioPreprocessor
from src.acoustic_fingerprint.fingerprint import AcousticFingerprintMatcher
from src.ml_models.noise_classifier import NoiseClassifier, CNNNoiseClassifier, HybridClassifier
from src.stress_analysis.stress_evaluator import StressEvaluator
from src.data_integration.integration import DataIntegrator
from src.prediction.sound_predictor import SoundEnvironmentPredictor
from src.recommendation.strategy_recommender import StrategyRecommender
from src.visualization.heatmap import SoundHeatmapGenerator

app = FastAPI(
    title="城市声景生态规划师 API",
    description="利用声学指纹识别和机器学习分析城市噪音，预测声环境质量并推荐干预策略",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class NoiseAnalysisRequest(BaseModel):
    sensor_id: str = "sensor_001"
    location_x: float = 0.0
    location_y: float = 0.0
    simulate: bool = True
    audio_file: Optional[str] = None

class PredictionRequest(BaseModel):
    location_x: float = 0.0
    location_y: float = 0.0
    area_type: str = "commercial"
    prediction_hours: int = 24

class RecommendationRequest(BaseModel):
    location_x: float = 0.0
    location_y: float = 0.0
    db_level: float = 70.0
    noise_type: str = "traffic"
    area_type: str = "commercial"
    noise_types: Optional[Dict[str, float]] = None

class HeatmapRequest(BaseModel):
    sensor_data: List[Dict[str, Any]]
    bounds: List[float] = [0.0, 0.0, 10.0, 10.0]
    resolution_x: int = 100
    resolution_y: int = 100
    show_stress: bool = True
    title: str = "城市声景热力图"

audio_collector = AudioCollector(sensor_id="api_sensor", location=(0, 0))
preprocessor = AudioPreprocessor()
fingerprint_matcher = AcousticFingerprintMatcher()
noise_classifier = NoiseClassifier(model_type='random_forest')
stress_evaluator = StressEvaluator()
data_integrator = DataIntegrator()
sound_predictor = SoundEnvironmentPredictor()
strategy_recommender = StrategyRecommender()
heatmap_generator = SoundHeatmapGenerator()

is_initialized = False

def initialize_models():
    global is_initialized
    if is_initialized:
        return
    
    n_samples = 100
    np.random.seed(42)
    
    X = np.random.randn(n_samples, 50)
    y = np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8], size=n_samples)
    
    try:
        noise_classifier.train(X, y)
    except Exception as e:
        print(f"分类器训练警告: {e}")
    
    n_pred_samples = 50
    X_pred = np.random.randn(n_pred_samples, 15)
    y_pred = 55 + 30 * np.random.rand(n_pred_samples)
    
    try:
        import pandas as pd
        pred_df = pd.DataFrame(X_pred, columns=[
            'temperature', 'humidity', 'wind_speed', 'wind_direction',
            'precipitation', 'pressure', 'pedestrian_count', 'vehicle_count',
            'congestion_level', 'movement_speed', 'hour', 'day_of_week',
            'is_peak_hour', 'wind_effect', 'noise_amplification_factor'
        ])
        sound_predictor.train(pred_df, y_pred)
    except Exception as e:
        print(f"预测模型训练警告: {e}")
    
    is_initialized = True

@app.on_event("startup")
async def startup_event():
    initialize_models()

@app.get("/")
async def root():
    return {
        "name": "城市声景生态规划师 API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "noise_analysis": "/api/noise/analyze",
            "prediction": "/api/predict/future",
            "recommendation": "/api/recommend/strategies",
            "heatmap": "/api/visualization/heatmap",
            "integrated": "/api/integrated/analysis"
        }
    }

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_initialized": is_initialized
    }

@app.post("/api/noise/analyze")
async def analyze_noise(request: NoiseAnalysisRequest):
    try:
        collector = AudioCollector(
            sensor_id=request.sensor_id,
            location=(request.location_x, request.location_y)
        )
        
        audio_data = collector.collect(
            simulate=request.simulate,
            audio_file=request.audio_file
        )
        
        signal = audio_data['signal']
        metadata = audio_data['metadata']
        simulated_type = audio_data.get('simulated_type', 'unknown')
        
        features = preprocessor.preprocess(signal)
        
        feature_vector = preprocessor.prepare_features_for_model(features)
        
        classification = noise_classifier.predict(feature_vector)
        
        stress_assessment = stress_evaluator.evaluate(
            noise_type=classification.predicted_class,
            db_level=metadata.db_level,
            duration_minutes=30.0
        )
        
        return {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "sensor_info": {
                "sensor_id": request.sensor_id,
                "location": {
                    "x": request.location_x,
                    "y": request.location_y
                }
            },
            "audio_metadata": {
                "db_level": metadata.db_level,
                "duration": metadata.duration,
                "sample_rate": metadata.sample_rate,
                "simulated_type": simulated_type
            },
            "acoustic_features": {
                "rms_mean": float(np.mean(features.rms)),
                "zero_crossing_rate_mean": float(np.mean(features.zero_crossing_rate)),
                "spectral_centroid_mean": float(np.mean(features.spectral_centroid)),
                "spectral_bandwidth_mean": float(np.mean(features.spectral_bandwidth))
            },
            "classification": {
                "predicted_class": classification.predicted_class,
                "confidence": classification.confidence,
                "is_ambiguous": classification.is_ambiguous,
                "all_probabilities": classification.all_probabilities
            },
            "stress_assessment": {
                "overall_stress_score": stress_assessment.overall_stress_score,
                "stress_level": stress_assessment.stress_level,
                "contributing_factors": stress_assessment.contributing_factors,
                "health_recommendations": stress_assessment.health_recommendations,
                "risk_indicators": stress_assessment.risk_indicators
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"噪音分析失败: {str(e)}")

@app.post("/api/predict/future")
async def predict_future(request: PredictionRequest):
    try:
        integrated_data = data_integrator.get_integrated_data(
            location=(request.location_x, request.location_y),
            area_type=request.area_type
        )
        
        historical_features = data_integrator.get_features_for_prediction(
            hours=24,
            location=(request.location_x, request.location_y),
            area_type=request.area_type
        )
        
        if not sound_predictor.is_trained:
            return {
                "status": "partial",
                "message": "预测模型未训练，返回模拟数据",
                "current_conditions": {
                    "weather": integrated_data.weather.to_dict(),
                    "people_flow": integrated_data.people_flow.to_dict(),
                    "additional_features": integrated_data.additional_features
                },
                "predictions": []
            }
        
        prediction_result = sound_predictor.predict_hourly(
            base_features=historical_features,
            hours=request.prediction_hours,
            location=(request.location_x, request.location_y)
        )
        
        predictions_summary = []
        for pred in prediction_result.predictions:
            predictions_summary.append({
                "hour": pred.prediction_horizon,
                "timestamp": pred.timestamp.isoformat(),
                "predicted_db": pred.predicted_db,
                "confidence_interval": {
                    "lower": pred.confidence_interval[0],
                    "upper": pred.confidence_interval[1]
                },
                "predicted_noise_types": [
                    {"type": t[0], "probability": t[1]}
                    for t in pred.predicted_noise_types
                ],
                "stress_score_prediction": pred.stress_score_prediction,
                "contributing_factors": pred.contributing_factors
            })
        
        return {
            "status": "success",
            "location": {
                "x": request.location_x,
                "y": request.location_y
            },
            "area_type": request.area_type,
            "prediction_horizon_hours": request.prediction_hours,
            "current_conditions": {
                "weather": integrated_data.weather.to_dict(),
                "people_flow": integrated_data.people_flow.to_dict(),
                "additional_features": integrated_data.additional_features
            },
            "predictions": predictions_summary,
            "analysis": {
                "overall_trend": prediction_result.overall_trend,
                "risk_periods": prediction_result.risk_periods
            },
            "model_info": sound_predictor.get_model_info()
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")

@app.post("/api/recommend/strategies")
async def recommend_strategies(request: RecommendationRequest):
    try:
        current_noise = {
            'db_level': request.db_level,
            'noise_type': request.noise_type,
            'noise_types': request.noise_types or {request.noise_type: 1.0}
        }
        
        predicted_noise = {
            'db_level': request.db_level * 1.05,
            'trend': 'stable'
        }
        
        result = strategy_recommender.recommend(
            current_noise=current_noise,
            predicted_noise=predicted_noise,
            location=(request.location_x, request.location_y),
            area_type=request.area_type
        )
        
        primary_strategies = []
        for s in result.primary_strategies:
            primary_strategies.append({
                "strategy_id": s.strategy_id,
                "category": s.category.value,
                "name": s.name,
                "description": s.description,
                "expected_impact": s.expected_impact,
                "implementation_cost": s.implementation_cost,
                "time_to_implement": s.time_to_implement,
                "priority": s.priority,
                "target_noise_types": s.target_noise_types,
                "metrics_for_success": s.metrics_for_success
            })
        
        secondary_strategies = []
        for s in result.secondary_strategies:
            secondary_strategies.append({
                "strategy_id": s.strategy_id,
                "category": s.category.value,
                "name": s.name,
                "description": s.description,
                "expected_impact": s.expected_impact,
                "implementation_cost": s.implementation_cost,
                "time_to_implement": s.time_to_implement
            })
        
        quick_wins = []
        for s in result.quick_wins:
            quick_wins.append({
                "strategy_id": s.strategy_id,
                "name": s.name,
                "expected_impact": s.expected_impact,
                "implementation_cost": s.implementation_cost,
                "time_to_implement": s.time_to_implement
            })
        
        long_term = []
        for s in result.long_term_recommendations:
            long_term.append({
                "strategy_id": s.strategy_id,
                "name": s.name,
                "expected_impact": s.expected_impact,
                "implementation_cost": s.implementation_cost,
                "time_to_implement": s.time_to_implement
            })
        
        return {
            "status": "success",
            "timestamp": result.timestamp.isoformat(),
            "location": {
                "x": result.location[0],
                "y": result.location[1]
            },
            "current_noise_profile": result.current_noise_profile,
            "primary_strategies": primary_strategies,
            "secondary_strategies": secondary_strategies,
            "quick_wins": quick_wins,
            "long_term_recommendations": long_term,
            "impact_analysis": result.impact_analysis,
            "confidence_score": result.confidence_score
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"策略推荐失败: {str(e)}")

@app.post("/api/visualization/heatmap")
async def generate_heatmap(request: HeatmapRequest):
    try:
        if len(request.bounds) != 4:
            raise ValueError("bounds 必须包含4个值: [min_x, min_y, max_x, max_y]")
        
        bounds = (
            request.bounds[0],
            request.bounds[1],
            request.bounds[2],
            request.bounds[3]
        )
        
        resolution = (request.resolution_x, request.resolution_y)
        
        for data in request.sensor_data:
            if 'timestamp' not in data:
                data['timestamp'] = datetime.now()
        
        heatmap_data = heatmap_generator.generate_heatmap_data(
            sensor_data=request.sensor_data,
            bounds=bounds,
            resolution=resolution
        )
        
        export_data = heatmap_generator.export_heatmap_json(heatmap_data)
        
        return {
            "status": "success",
            "title": request.title,
            "heatmap_data": export_data['heatmap'],
            "sensors": export_data['sensors'],
            "metadata": export_data['metadata'],
            "statistics": export_data['statistics'],
            "show_stress": request.show_stress
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"热力图生成失败: {str(e)}")

@app.post("/api/integrated/analysis")
async def integrated_analysis(
    sensor_id: str = Query(default="sensor_001"),
    location_x: float = Query(default=0.0),
    location_y: float = Query(default=0.0),
    area_type: str = Query(default="commercial"),
    prediction_hours: int = Query(default=24)
):
    try:
        collector = AudioCollector(
            sensor_id=sensor_id,
            location=(location_x, location_y)
        )
        
        audio_data = collector.collect(simulate=True)
        signal = audio_data['signal']
        metadata = audio_data['metadata']
        
        features = preprocessor.preprocess(signal)
        feature_vector = preprocessor.prepare_features_for_model(features)
        
        classification = noise_classifier.predict(feature_vector)
        
        stress_assessment = stress_evaluator.evaluate(
            noise_type=classification.predicted_class,
            db_level=metadata.db_level
        )
        
        integrated_data = data_integrator.get_integrated_data(
            location=(location_x, location_y),
            area_type=area_type
        )
        
        current_noise = {
            'db_level': metadata.db_level,
            'noise_type': classification.predicted_class,
            'noise_types': classification.all_probabilities
        }
        
        predicted_noise = {
            'db_level': metadata.db_level * 1.05,
            'trend': 'stable'
        }
        
        recommendation = strategy_recommender.recommend(
            current_noise=current_noise,
            predicted_noise=predicted_noise,
            location=(location_x, location_y),
            area_type=area_type
        )
        
        return {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "sensor_info": {
                "sensor_id": sensor_id,
                "location": {"x": location_x, "y": location_y},
                "area_type": area_type
            },
            "noise_analysis": {
                "db_level": metadata.db_level,
                "simulated_type": audio_data.get('simulated_type'),
                "classification": {
                    "predicted_class": classification.predicted_class,
                    "confidence": classification.confidence
                },
                "stress_assessment": {
                    "overall_score": stress_assessment.overall_stress_score,
                    "stress_level": stress_assessment.stress_level
                }
            },
            "environmental_context": {
                "weather": integrated_data.weather.to_dict(),
                "people_flow": integrated_data.people_flow.to_dict(),
                "additional_features": integrated_data.additional_features
            },
            "recommendations": {
                "primary_strategies_count": len(recommendation.primary_strategies),
                "quick_wins_count": len(recommendation.quick_wins),
                "impact_analysis": recommendation.impact_analysis,
                "confidence": recommendation.confidence_score
            },
            "prediction_available": sound_predictor.is_trained
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"综合分析失败: {str(e)}")

@app.get("/api/stress/trend")
async def get_stress_trend(hours: int = Query(default=24)):
    try:
        trend = stress_evaluator.get_stress_trend(hours=hours)
        hourly_avg = stress_evaluator.get_hourly_average(hours=hours)
        
        return {
            "status": "success",
            "time_range_hours": hours,
            "trend_analysis": trend,
            "hourly_statistics": hourly_avg
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取压力趋势失败: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
