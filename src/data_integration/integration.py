import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import random
import json
import os

@dataclass
class WeatherData:
    timestamp: datetime
    temperature: float
    humidity: float
    wind_speed: float
    wind_direction: float
    precipitation: float
    pressure: float
    cloud_cover: float
    visibility: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp.isoformat(),
            'temperature': self.temperature,
            'humidity': self.humidity,
            'wind_speed': self.wind_speed,
            'wind_direction': self.wind_direction,
            'precipitation': self.precipitation,
            'pressure': self.pressure,
            'cloud_cover': self.cloud_cover,
            'visibility': self.visibility
        }

@dataclass
class PeopleFlowData:
    timestamp: datetime
    location: Tuple[float, float]
    pedestrian_count: int
    vehicle_count: int
    congestion_level: float
    movement_speed: float
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp.isoformat(),
            'location': list(self.location),
            'pedestrian_count': self.pedestrian_count,
            'vehicle_count': self.vehicle_count,
            'congestion_level': self.congestion_level,
            'movement_speed': self.movement_speed
        }

@dataclass
class IntegratedData:
    timestamp: datetime
    location: Tuple[float, float]
    weather: WeatherData
    people_flow: PeopleFlowData
    additional_features: Dict[str, Any] = field(default_factory=dict)

class WeatherDataProvider:
    def __init__(self):
        self.historical_data: List[WeatherData] = []
    
    def get_current_weather(self, location: Tuple[float, float] = (0, 0)) -> WeatherData:
        now = datetime.now()
        
        base_temp = 20 + 10 * np.sin(2 * np.pi * (now.month - 3) / 12)
        diurnal_variation = -5 * np.cos(2 * np.pi * (now.hour - 6) / 24)
        temperature = base_temp + diurnal_variation + random.uniform(-3, 3)
        
        humidity = random.uniform(30, 80)
        if random.random() < 0.3:
            humidity = random.uniform(60, 95)
        
        wind_speed = random.uniform(0, 15)
        if random.random() < 0.1:
            wind_speed = random.uniform(15, 30)
        
        precipitation = 0.0
        if humidity > 70 and random.random() < 0.4:
            precipitation = random.uniform(0.1, 10.0)
        
        weather = WeatherData(
            timestamp=now,
            temperature=temperature,
            humidity=humidity,
            wind_speed=wind_speed,
            wind_direction=random.uniform(0, 360),
            precipitation=precipitation,
            pressure=random.uniform(1000, 1030),
            cloud_cover=random.uniform(0, 100),
            visibility=random.uniform(5, 20) if precipitation == 0 else random.uniform(1, 8)
        )
        
        self.historical_data.append(weather)
        return weather
    
    def get_historical_weather(self, hours: int = 24, 
                                location: Tuple[float, float] = (0, 0)) -> List[WeatherData]:
        historical = []
        now = datetime.now()
        
        for hour in range(hours):
            timestamp = now - timedelta(hours=hour)
            base_temp = 20 + 10 * np.sin(2 * np.pi * (timestamp.month - 3) / 12)
            diurnal_variation = -5 * np.cos(2 * np.pi * (timestamp.hour - 6) / 24)
            temperature = base_temp + diurnal_variation + random.uniform(-2, 2)
            
            weather = WeatherData(
                timestamp=timestamp,
                temperature=temperature,
                humidity=random.uniform(40, 70),
                wind_speed=random.uniform(2, 12),
                wind_direction=random.uniform(0, 360),
                precipitation=random.uniform(0, 5) if random.random() < 0.2 else 0,
                pressure=random.uniform(1005, 1025),
                cloud_cover=random.uniform(20, 80),
                visibility=random.uniform(8, 15)
            )
            historical.append(weather)
        
        return sorted(historical, key=lambda x: x.timestamp)
    
    def get_weather_forecast(self, hours: int = 24, 
                              location: Tuple[float, float] = (0, 0)) -> List[WeatherData]:
        forecast = []
        now = datetime.now()
        
        for hour in range(hours):
            timestamp = now + timedelta(hours=hour)
            base_temp = 20 + 10 * np.sin(2 * np.pi * (timestamp.month - 3) / 12)
            diurnal_variation = -5 * np.cos(2 * np.pi * (timestamp.hour - 6) / 24)
            temperature = base_temp + diurnal_variation
            
            weather = WeatherData(
                timestamp=timestamp,
                temperature=temperature,
                humidity=random.uniform(35, 75),
                wind_speed=random.uniform(3, 10),
                wind_direction=random.uniform(0, 360),
                precipitation=random.uniform(0, 3) if random.random() < 0.15 else 0,
                pressure=random.uniform(1010, 1020),
                cloud_cover=random.uniform(10, 90),
                visibility=random.uniform(10, 18)
            )
            forecast.append(weather)
        
        return forecast

class PeopleFlowDataProvider:
    def __init__(self):
        self.historical_data: List[PeopleFlowData] = []
    
    def _calculate_time_factor(self, timestamp: datetime) -> float:
        hour = timestamp.hour
        weekday = timestamp.weekday()
        
        if weekday >= 5:
            if 10 <= hour < 20:
                return 0.8
            else:
                return 0.3
        else:
            if 7 <= hour < 9:
                return 1.2
            elif 9 <= hour < 12:
                return 0.9
            elif 12 <= hour < 14:
                return 1.0
            elif 14 <= hour < 17:
                return 0.85
            elif 17 <= hour < 19:
                return 1.3
            else:
                return 0.25
    
    def get_current_people_flow(self, location: Tuple[float, float] = (0, 0),
                                  area_type: str = 'commercial') -> PeopleFlowData:
        now = datetime.now()
        time_factor = self._calculate_time_factor(now)
        
        area_factors = {
            'commercial': 1.5,
            'residential': 0.8,
            'industrial': 0.6,
            'transport': 2.0,
            'park': 0.7
        }
        area_factor = area_factors.get(area_type, 1.0)
        
        base_pedestrians = int(50 * time_factor * area_factor)
        pedestrian_count = int(base_pedestrians * random.uniform(0.8, 1.2))
        
        base_vehicles = int(100 * time_factor * area_factor)
        vehicle_count = int(base_vehicles * random.uniform(0.8, 1.2))
        
        congestion_level = min(1.0, (pedestrian_count + vehicle_count * 0.5) / 500)
        
        movement_speed = 5.0 * (1 - congestion_level * 0.6) + random.uniform(-0.5, 0.5)
        
        people_flow = PeopleFlowData(
            timestamp=now,
            location=location,
            pedestrian_count=pedestrian_count,
            vehicle_count=vehicle_count,
            congestion_level=congestion_level,
            movement_speed=max(0.5, movement_speed)
        )
        
        self.historical_data.append(people_flow)
        return people_flow
    
    def get_historical_people_flow(self, hours: int = 24,
                                     location: Tuple[float, float] = (0, 0),
                                     area_type: str = 'commercial') -> List[PeopleFlowData]:
        historical = []
        now = datetime.now()
        
        for hour in range(hours):
            timestamp = now - timedelta(hours=hour)
            time_factor = self._calculate_time_factor(timestamp)
            
            area_factors = {
                'commercial': 1.5,
                'residential': 0.8,
                'industrial': 0.6,
                'transport': 2.0,
                'park': 0.7
            }
            area_factor = area_factors.get(area_type, 1.0)
            
            base_pedestrians = int(50 * time_factor * area_factor)
            pedestrian_count = int(base_pedestrians * random.uniform(0.9, 1.1))
            
            base_vehicles = int(100 * time_factor * area_factor)
            vehicle_count = int(base_vehicles * random.uniform(0.9, 1.1))
            
            congestion_level = min(1.0, (pedestrian_count + vehicle_count * 0.5) / 500)
            movement_speed = 5.0 * (1 - congestion_level * 0.6)
            
            people_flow = PeopleFlowData(
                timestamp=timestamp,
                location=location,
                pedestrian_count=pedestrian_count,
                vehicle_count=vehicle_count,
                congestion_level=congestion_level,
                movement_speed=max(0.5, movement_speed)
            )
            historical.append(people_flow)
        
        return sorted(historical, key=lambda x: x.timestamp)

class DataIntegrator:
    def __init__(self):
        self.weather_provider = WeatherDataProvider()
        self.people_flow_provider = PeopleFlowDataProvider()
        self.integrated_history: List[IntegratedData] = []
    
    def get_integrated_data(self, location: Tuple[float, float] = (0, 0),
                            area_type: str = 'commercial') -> IntegratedData:
        weather = self.weather_provider.get_current_weather(location)
        people_flow = self.people_flow_provider.get_current_people_flow(location, area_type)
        
        additional_features = self._derive_additional_features(weather, people_flow)
        
        integrated = IntegratedData(
            timestamp=datetime.now(),
            location=location,
            weather=weather,
            people_flow=people_flow,
            additional_features=additional_features
        )
        
        self.integrated_history.append(integrated)
        return integrated
    
    def _derive_additional_features(self, weather: WeatherData, 
                                     people_flow: PeopleFlowData) -> Dict[str, Any]:
        features = {}
        
        features['wind_effect'] = weather.wind_speed * np.cos(np.radians(weather.wind_direction))
        
        features['humidity_impact'] = (weather.humidity - 50) / 50
        
        features['precipitation_intensity'] = min(1.0, weather.precipitation / 10.0)
        
        features['activity_index'] = (
            people_flow.pedestrian_count * 0.3 +
            people_flow.vehicle_count * 0.7
        ) / 100
        
        features['is_peak_hour'] = self._is_peak_hour(people_flow.timestamp)
        
        features['noise_amplification_factor'] = self._calculate_noise_amplification(
            weather, people_flow
        )
        
        return features
    
    def _is_peak_hour(self, timestamp: datetime) -> bool:
        hour = timestamp.hour
        weekday = timestamp.weekday()
        
        if weekday >= 5:
            return False
        
        return (7 <= hour < 9) or (17 <= hour < 19)
    
    def _calculate_noise_amplification(self, weather: WeatherData,
                                        people_flow: PeopleFlowData) -> float:
        factor = 1.0
        
        if weather.wind_speed > 10:
            factor += (weather.wind_speed - 10) * 0.02
        
        if weather.precipitation > 0:
            factor += min(0.3, weather.precipitation * 0.05)
        
        if people_flow.congestion_level > 0.5:
            factor += (people_flow.congestion_level - 0.5) * 0.4
        
        return factor
    
    def get_features_for_prediction(self, hours: int = 24,
                                     location: Tuple[float, float] = (0, 0),
                                     area_type: str = 'commercial') -> pd.DataFrame:
        weather_history = self.weather_provider.get_historical_weather(hours, location)
        people_flow_history = self.people_flow_provider.get_historical_people_flow(
            hours, location, area_type
        )
        
        records = []
        for i, (weather, people_flow) in enumerate(zip(weather_history, people_flow_history)):
            additional = self._derive_additional_features(weather, people_flow)
            
            record = {
                'timestamp': weather.timestamp,
                'hour': weather.timestamp.hour,
                'day_of_week': weather.timestamp.weekday(),
                'temperature': weather.temperature,
                'humidity': weather.humidity,
                'wind_speed': weather.wind_speed,
                'wind_direction': weather.wind_direction,
                'precipitation': weather.precipitation,
                'pressure': weather.pressure,
                'pedestrian_count': people_flow.pedestrian_count,
                'vehicle_count': people_flow.vehicle_count,
                'congestion_level': people_flow.congestion_level,
                'movement_speed': people_flow.movement_speed,
                **additional
            }
            records.append(record)
        
        return pd.DataFrame(records)
    
    def save_to_file(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        export_data = {
            'integrated_history': [
                {
                    'timestamp': data.timestamp.isoformat(),
                    'location': list(data.location),
                    'weather': data.weather.to_dict(),
                    'people_flow': data.people_flow.to_dict(),
                    'additional_features': data.additional_features
                }
                for data in self.integrated_history
            ]
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, default=str)
