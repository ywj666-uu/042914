import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import joblib
import os

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

@dataclass
class SoundPrediction:
    timestamp: datetime
    predicted_db: float
    confidence_interval: Tuple[float, float]
    predicted_noise_types: List[Tuple[str, float]]
    stress_score_prediction: float
    contributing_factors: Dict[str, float]
    prediction_horizon: int

@dataclass
class PredictionResult:
    location: Tuple[float, float]
    predictions: List[SoundPrediction]
    overall_trend: str
    risk_periods: List[Dict[str, Any]]
    model_metrics: Dict[str, float]

class SoundEnvironmentPredictor:
    def __init__(self):
        self.db_predictor = None
        self.stress_predictor = None
        self.noise_type_classifier = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
        self.feature_importance: Dict[str, float] = {}
        
        self.weather_features = [
            'temperature', 'humidity', 'wind_speed', 'wind_direction',
            'precipitation', 'pressure'
        ]
        self.flow_features = [
            'pedestrian_count', 'vehicle_count', 'congestion_level',
            'movement_speed'
        ]
        self.temporal_features = [
            'hour', 'day_of_week', 'is_peak_hour'
        ]
        self.derived_features = [
            'wind_effect', 'humidity_impact', 'precipitation_intensity',
            'activity_index', 'noise_amplification_factor'
        ]
        
        self.all_features = (
            self.weather_features + 
            self.flow_features + 
            self.temporal_features + 
            self.derived_features
        )
    
    def _prepare_features(self, data: pd.DataFrame) -> np.ndarray:
        features = []
        for feature in self.all_features:
            if feature in data.columns:
                features.append(data[feature].values)
            else:
                features.append(np.zeros(len(data)))
        
        return np.column_stack(features)
    
    def train(self, historical_data: pd.DataFrame, 
              historical_db: np.ndarray,
              historical_stress: Optional[np.ndarray] = None):
        if len(historical_data) < 10:
            raise ValueError("Insufficient training data. Need at least 10 samples.")
        
        X = self._prepare_features(historical_data)
        X_scaled = self.scaler.fit_transform(X)
        
        X_train, X_test, y_train_db, y_test_db = train_test_split(
            X_scaled, historical_db, test_size=0.2, random_state=42
        )
        
        self.db_predictor = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.05,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        self.db_predictor.fit(X_train, y_train_db)
        
        self.feature_importance = dict(zip(
            self.all_features[:X.shape[1]],
            self.db_predictor.feature_importances_
        ))
        
        if historical_stress is not None:
            y_train_stress, y_test_stress = train_test_split(
                historical_stress, test_size=0.2, random_state=42
            )
            
            self.stress_predictor = RandomForestRegressor(
                n_estimators=150,
                max_depth=10,
                random_state=42
            )
            self.stress_predictor.fit(X_train, y_train_stress)
        
        db_pred = self.db_predictor.predict(X_test)
        metrics = {
            'db_rmse': np.sqrt(mean_squared_error(y_test_db, db_pred)),
            'db_mae': mean_absolute_error(y_test_db, db_pred),
            'db_r2': r2_score(y_test_db, db_pred)
        }
        
        self.is_trained = True
        return metrics
    
    def predict_single(self, features: pd.DataFrame, 
                        prediction_hours: int = 1) -> SoundPrediction:
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        X = self._prepare_features(features)
        X_scaled = self.scaler.transform(X)
        
        predicted_db = self.db_predictor.predict(X_scaled)[0]
        
        db_std = 3.0
        lower_bound = max(30, predicted_db - db_std * 1.96)
        upper_bound = min(110, predicted_db + db_std * 1.96)
        
        noise_types = self._predict_noise_types(features, predicted_db)
        
        stress_score = 0.5
        if self.stress_predictor is not None:
            stress_score = self.stress_predictor.predict(X_scaled)[0]
        
        contributing = self._calculate_contributing_factors(features, predicted_db)
        
        return SoundPrediction(
            timestamp=datetime.now() + timedelta(hours=prediction_hours),
            predicted_db=predicted_db,
            confidence_interval=(lower_bound, upper_bound),
            predicted_noise_types=noise_types,
            stress_score_prediction=stress_score,
            contributing_factors=contributing,
            prediction_horizon=prediction_hours
        )
    
    def predict_batch(self, features_list: List[pd.DataFrame],
                       start_hour: int = 1, end_hour: int = 24) -> List[SoundPrediction]:
        predictions = []
        
        for i, features in enumerate(features_list):
            hour = start_hour + i
            if hour > end_hour:
                break
            
            prediction = self.predict_single(features, hour)
            predictions.append(prediction)
        
        return predictions
    
    def _predict_noise_types(self, features: pd.DataFrame, 
                              predicted_db: float) -> List[Tuple[str, float]]:
        noise_probs = {}
        
        vehicle_count = features.get('vehicle_count', [0])[0] if 'vehicle_count' in features.columns else 0
        pedestrian_count = features.get('pedestrian_count', [0])[0] if 'pedestrian_count' in features.columns else 0
        precipitation = features.get('precipitation', [0])[0] if 'precipitation' in features.columns else 0
        wind_speed = features.get('wind_speed', [0])[0] if 'wind_speed' in features.columns else 0
        is_peak_hour = features.get('is_peak_hour', [False])[0] if 'is_peak_hour' in features.columns else False
        hour = features.get('hour', [12])[0] if 'hour' in features.columns else 12
        
        traffic_prob = min(0.8, vehicle_count / 300 + (0.3 if is_peak_hour else 0))
        noise_probs['traffic'] = traffic_prob
        
        crowd_prob = min(0.6, pedestrian_count / 200)
        noise_probs['crowd'] = crowd_prob
        
        rain_prob = min(0.7, precipitation / 5.0) if precipitation > 0 else 0.1
        noise_probs['rain'] = rain_prob
        
        wind_prob = min(0.5, wind_speed / 20.0)
        noise_probs['wind'] = wind_prob
        
        if 7 <= hour < 18:
            construction_prob = 0.4 if predicted_db > 70 else 0.1
        else:
            construction_prob = 0.05
        noise_probs['construction'] = construction_prob
        
        if hour < 6 or hour >= 22:
            noise_probs['siren'] = 0.1
        else:
            noise_probs['siren'] = 0.2 if predicted_db > 75 else 0.05
        
        total = sum(noise_probs.values())
        if total > 0:
            for key in noise_probs:
                noise_probs[key] /= total
        
        sorted_noise = sorted(noise_probs.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_noise[:5]
    
    def _calculate_contributing_factors(self, features: pd.DataFrame,
                                          predicted_db: float) -> Dict[str, float]:
        factors = {}
        
        baseline_db = 55.0
        total_variance = max(1, predicted_db - baseline_db)
        
        vehicle_count = features.get('vehicle_count', [0])[0] if 'vehicle_count' in features.columns else 0
        factors['traffic'] = min(0.5, vehicle_count / 400) * total_variance
        
        pedestrian_count = features.get('pedestrian_count', [0])[0] if 'pedestrian_count' in features.columns else 0
        factors['crowd'] = min(0.3, pedestrian_count / 300) * total_variance
        
        precipitation = features.get('precipitation', [0])[0] if 'precipitation' in features.columns else 0
        factors['weather'] = min(0.25, precipitation / 10.0) * total_variance
        
        wind_speed = features.get('wind_speed', [0])[0] if 'wind_speed' in features.columns else 0
        factors['wind'] = min(0.2, wind_speed / 25.0) * total_variance
        
        is_peak_hour = features.get('is_peak_hour', [False])[0] if 'is_peak_hour' in features.columns else False
        factors['time'] = 0.15 if is_peak_hour else 0.05
        
        return factors
    
    def analyze_trend(self, predictions: List[SoundPrediction]) -> Tuple[str, List[Dict[str, Any]]]:
        if not predictions:
            return 'unknown', []
        
        dbs = [p.predicted_db for p in predictions]
        hours = list(range(len(dbs)))
        
        if len(dbs) >= 3:
            first_half = dbs[:len(dbs)//2]
            second_half = dbs[len(dbs)//2:]
            
            avg_first = np.mean(first_half)
            avg_second = np.mean(second_half)
            
            change = (avg_second - avg_first) / avg_first if avg_first > 0 else 0
            
            if change > 0.1:
                trend = 'increasing'
            elif change < -0.1:
                trend = 'decreasing'
            else:
                trend = 'stable'
        else:
            trend = 'stable'
        
        risk_periods = []
        for i, pred in enumerate(predictions):
            if pred.predicted_db >= 75:
                risk_periods.append({
                    'hour': i + 1,
                    'predicted_db': pred.predicted_db,
                    'confidence': (pred.confidence_interval[0] + pred.confidence_interval[1]) / 2,
                    'primary_noise': pred.predicted_noise_types[0][0] if pred.predicted_noise_types else 'unknown',
                    'severity': 'critical' if pred.predicted_db >= 85 else 'high'
                })
        
        return trend, risk_periods
    
    def predict_hourly(self, base_features: pd.DataFrame,
                        hours: int = 24,
                        location: Tuple[float, float] = (0, 0)) -> PredictionResult:
        all_predictions = []
        
        base_data = base_features.iloc[0:1].copy() if len(base_features) > 0 else pd.DataFrame()
        
        for hour in range(1, hours + 1):
            hour_data = base_data.copy()
            hour_data['hour'] = (datetime.now().hour + hour) % 24
            
            predicted_hour = (datetime.now().hour + hour) % 24
            is_peak = (7 <= predicted_hour < 9) or (17 <= predicted_hour < 19)
            hour_data['is_peak_hour'] = float(is_peak)
            
            if is_peak:
                hour_data['vehicle_count'] = hour_data.get('vehicle_count', [200])[0] * 1.5
                hour_data['pedestrian_count'] = hour_data.get('pedestrian_count', [100])[0] * 1.3
                hour_data['congestion_level'] = min(1.0, hour_data.get('congestion_level', [0.5])[0] * 1.4)
            
            prediction = self.predict_single(hour_data, hour)
            all_predictions.append(prediction)
        
        trend, risk_periods = self.analyze_trend(all_predictions)
        
        return PredictionResult(
            location=location,
            predictions=all_predictions,
            overall_trend=trend,
            risk_periods=risk_periods,
            model_metrics=self.get_model_info()
        )
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            'is_trained': self.is_trained,
            'feature_importance': dict(sorted(
                self.feature_importance.items(),
                key=lambda x: x[1],
                reverse=True
            )) if self.feature_importance else {}
        }
    
    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        save_data = {
            'db_predictor': self.db_predictor,
            'stress_predictor': self.stress_predictor,
            'scaler': self.scaler,
            'feature_importance': self.feature_importance,
            'is_trained': self.is_trained,
            'all_features': self.all_features
        }
        
        joblib.dump(save_data, filepath)
    
    def load(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        saved_data = joblib.load(filepath)
        
        self.db_predictor = saved_data['db_predictor']
        self.stress_predictor = saved_data['stress_predictor']
        self.scaler = saved_data['scaler']
        self.feature_importance = saved_data['feature_importance']
        self.is_trained = saved_data['is_trained']
        self.all_features = saved_data.get('all_features', self.all_features)
