import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import os
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

from src.config import config
from src.data_collection.preprocessor import AudioFeatures

@dataclass
class ClassificationResult:
    predicted_class: str
    confidence: float
    all_probabilities: Dict[str, float]
    is_ambiguous: bool
    ambiguous_threshold: float = 0.6

class NoiseClassifier:
    def __init__(self, model_type: str = 'random_forest'):
        self.model_type = model_type
        self.classes = config.model.noise_classes
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.model = None
        self.is_trained = False
        
        self.label_encoder.fit(self.classes)
    
    def train(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2, random_state: int = 42):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=random_state
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        self.model.fit(X_train_scaled, y_train)
        
        train_accuracy = self.model.score(X_train_scaled, y_train)
        test_accuracy = self.model.score(X_test_scaled, y_test)
        
        y_pred = self.model.predict(X_test_scaled)
        
        self.is_trained = True
        
        return {
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'classification_report': classification_report(y_test, y_pred, target_names=self.classes),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
    
    def predict(self, features: np.ndarray) -> ClassificationResult:
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        if features.ndim == 1:
            features = features.reshape(1, -1)
        
        features_scaled = self.scaler.transform(features)
        
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        class_probabilities = dict(zip(self.classes, probabilities))
        
        predicted_idx = np.argmax(probabilities)
        predicted_class = self.classes[predicted_idx]
        confidence = probabilities[predicted_idx]
        
        sorted_probs = sorted(probabilities, reverse=True)
        is_ambiguous = sorted_probs[0] - sorted_probs[1] < 0.15
        
        return ClassificationResult(
            predicted_class=predicted_class,
            confidence=float(confidence),
            all_probabilities={k: float(v) for k, v in class_probabilities.items()},
            is_ambiguous=is_ambiguous
        )
    
    def predict_batch(self, features_list: List[np.ndarray]) -> List[ClassificationResult]:
        return [self.predict(features) for features in features_list]
    
    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        save_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'model_type': self.model_type,
            'classes': self.classes,
            'is_trained': self.is_trained
        }
        
        joblib.dump(save_data, filepath)
    
    def load(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        saved_data = joblib.load(filepath)
        
        self.model = saved_data['model']
        self.scaler = saved_data['scaler']
        self.label_encoder = saved_data['label_encoder']
        self.model_type = saved_data['model_type']
        self.classes = saved_data['classes']
        self.is_trained = saved_data['is_trained']

class CNNNoiseClassifier:
    def __init__(self, input_shape: Tuple[int, int, int] = (128, 128, 1)):
        self.input_shape = input_shape
        self.classes = config.model.noise_classes
        self.num_classes = len(self.classes)
        self.model = None
        self.is_trained = False
        self.history = None
    
    def build_model(self):
        model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2), padding='same'),
            layers.Dropout(0.2),
            
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2), padding='same'),
            layers.Dropout(0.3),
            
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2), padding='same'),
            layers.Dropout(0.4),
            
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2), padding='same'),
            layers.Dropout(0.5),
            
            layers.GlobalAveragePooling2D(),
            
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 50, 
              batch_size: int = 32, validation_split: float = 0.2):
        if self.model is None:
            self.build_model()
        
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        self.history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        self.is_trained = True
        
        return self.history
    
    def predict(self, features: np.ndarray) -> ClassificationResult:
        if not self.is_trained or self.model is None:
            raise ValueError("Model not trained. Call train() or load() first.")
        
        if features.ndim == 3:
            features = np.expand_dims(features, axis=0)
        
        probabilities = self.model.predict(features, verbose=0)[0]
        
        class_probabilities = dict(zip(self.classes, probabilities))
        
        predicted_idx = np.argmax(probabilities)
        predicted_class = self.classes[predicted_idx]
        confidence = probabilities[predicted_idx]
        
        sorted_probs = sorted(probabilities, reverse=True)
        is_ambiguous = sorted_probs[0] - sorted_probs[1] < 0.15
        
        return ClassificationResult(
            predicted_class=predicted_class,
            confidence=float(confidence),
            all_probabilities={k: float(v) for k, v in class_probabilities.items()},
            is_ambiguous=is_ambiguous
        )
    
    def save(self, filepath: str):
        if self.model is None:
            raise ValueError("No model to save.")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        
        history_path = filepath.replace('.h5', '_history.pkl')
        if self.history is not None:
            joblib.dump(self.history.history, history_path)
    
    def load(self, filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        self.model = models.load_model(filepath)
        self.is_trained = True

class HybridClassifier:
    def __init__(self):
        self.rf_classifier = NoiseClassifier(model_type='random_forest')
        self.cnn_classifier = CNNNoiseClassifier()
        self.classes = config.model.noise_classes
        
        self.weights = {
            'rf': 0.4,
            'cnn': 0.6
        }
    
    def train_rf(self, X: np.ndarray, y: np.ndarray):
        return self.rf_classifier.train(X, y)
    
    def train_cnn(self, X: np.ndarray, y: np.ndarray, epochs: int = 50):
        return self.cnn_classifier.train(X, y, epochs=epochs)
    
    def predict(self, traditional_features: np.ndarray, cnn_features: np.ndarray) -> ClassificationResult:
        rf_result = self.rf_classifier.predict(traditional_features)
        cnn_result = self.cnn_classifier.predict(cnn_features)
        
        combined_probs = {}
        for cls in self.classes:
            combined_probs[cls] = (
                rf_result.all_probabilities[cls] * self.weights['rf'] +
                cnn_result.all_probabilities[cls] * self.weights['cnn']
            )
        
        sorted_probs = sorted(combined_probs.items(), key=lambda x: x[1], reverse=True)
        predicted_class = sorted_probs[0][0]
        confidence = sorted_probs[0][1]
        
        is_ambiguous = sorted_probs[0][1] - sorted_probs[1][1] < 0.15
        
        return ClassificationResult(
            predicted_class=predicted_class,
            confidence=float(confidence),
            all_probabilities={k: float(v) for k, v in combined_probs.items()},
            is_ambiguous=is_ambiguous
        )
    
    def set_weights(self, rf_weight: float, cnn_weight: float):
        total = rf_weight + cnn_weight
        self.weights = {
            'rf': rf_weight / total,
            'cnn': cnn_weight / total
        }
