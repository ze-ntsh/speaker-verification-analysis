import numpy as np
from typing import Tuple
from .interface import ModelInterface


class SVMModel(ModelInterface):
    """Support Vector Machine model for speaker verification."""
    
    def __init__(self, kernel: str = 'rbf', C: float = 1.0, gamma: str = 'scale'):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.model = None
        self.enrollment_features = None
    
    def train(self, features: np.ndarray) -> None:
        """Train SVM with enrollment features."""
        from sklearn.svm import OneClassSVM
        
        # Flatten features if multi-dimensional
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        self.enrollment_features = features
        self.model = OneClassSVM(kernel=self.kernel, gamma=self.gamma, nu=0.05)
        self.model.fit(features)
    
    def predict(self, features: np.ndarray) -> Tuple[bool, float]:
        """Predict speaker verification."""
        if self.model is None:
            raise ValueError("Model not trained")
        
        # Flatten features if multi-dimensional
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        # Get decision scores
        scores = self.model.decision_function(features)
        mean_score = np.mean(scores)
        
        # Convert to confidence (sigmoid-like transformation)
        confidence = 1 / (1 + np.exp(-mean_score))
        decision = mean_score > 0
        
        return decision, confidence


class GMMModel(ModelInterface):
    """Gaussian Mixture Model for speaker verification."""
    
    def __init__(self, n_components: int = 8, covariance_type: str = 'full'):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.model = None
        self.threshold = None
    
    def train(self, features: np.ndarray) -> None:
        """Train GMM with enrollment features."""
        from sklearn.mixture import GaussianMixture
        
        # Flatten features if multi-dimensional
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        self.model = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            random_state=42
        )
        self.model.fit(features)
        
        # Set threshold based on training data likelihood
        train_scores = self.model.score_samples(features)
        self.threshold = np.percentile(train_scores, 5)  # 5th percentile as threshold
    
    def predict(self, features: np.ndarray) -> Tuple[bool, float]:
        """Predict speaker verification."""
        if self.model is None:
            raise ValueError("Model not trained")
        
        # Flatten features if multi-dimensional
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        # Get log likelihood scores
        scores = self.model.score_samples(features)
        mean_score = np.mean(scores)
        
        # Decision based on threshold
        decision = mean_score > self.threshold
        
        # Convert to confidence (normalize between 0 and 1)
        confidence = max(0, min(1, (mean_score - self.threshold) / abs(self.threshold) + 0.5))
        
        return decision, confidence


class EuclideanDistanceModel(ModelInterface):
    """Euclidean distance-based speaker verification."""
    
    def __init__(self, threshold: float = None):
        self.threshold = threshold
        self.template = None
        self.auto_threshold = None
    
    def train(self, features: np.ndarray) -> None:
        """Create speaker template from enrollment features."""
        # Flatten features if multi-dimensional
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        # Create template as mean of features
        self.template = np.mean(features, axis=0)
        
        # Auto-calculate threshold if not provided
        if self.threshold is None:
            distances = [np.linalg.norm(feat - self.template) for feat in features]
            self.auto_threshold = np.mean(distances) + 2 * np.std(distances)
    
    def predict(self, features: np.ndarray) -> Tuple[bool, float]:
        """Predict speaker verification using Euclidean distance."""
        if self.template is None:
            raise ValueError("Model not trained")
        
        # Flatten features if multi-dimensional
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        # Calculate distances
        distances = [np.linalg.norm(feat - self.template) for feat in features]
        mean_distance = np.mean(distances)
        
        # Use provided threshold or auto-calculated one
        threshold = self.threshold if self.threshold is not None else self.auto_threshold
        
        # Decision: closer distance means match
        decision = mean_distance < threshold
        
        # Confidence: inverse of normalized distance
        confidence = max(0, min(1, 1 - (mean_distance / (threshold * 2))))
        
        return decision, confidence


class CosineDistanceModel(ModelInterface):
    """Cosine distance-based speaker verification."""
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.template = None
    
    def train(self, features: np.ndarray) -> None:
        """Create speaker template from enrollment features."""
        # Flatten features if multi-dimensional
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        # Create template as mean of features
        self.template = np.mean(features, axis=0)
        # Normalize template
        self.template = self.template / (np.linalg.norm(self.template) + 1e-10)
    
    def predict(self, features: np.ndarray) -> Tuple[bool, float]:
        """Predict speaker verification using cosine similarity."""
        if self.template is None:
            raise ValueError("Model not trained")
        
        # Flatten features if multi-dimensional
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        # Calculate cosine similarities
        similarities = []
        for feat in features:
            feat_norm = feat / (np.linalg.norm(feat) + 1e-10)
            similarity = np.dot(self.template, feat_norm)
            similarities.append(similarity)
        
        mean_similarity = np.mean(similarities)
        
        # Decision: higher similarity means match
        decision = mean_similarity > self.threshold
        
        # Confidence: normalized similarity
        confidence = max(0, min(1, (mean_similarity + 1) / 2))  # Map [-1,1] to [0,1]
        
        return decision, confidence


class LogisticRegressionModel(ModelInterface):
    """Logistic Regression model for speaker verification."""
    
    def __init__(self, C: float = 1.0):
        self.C = C
        self.model = None
        self.enrollment_features = None
    
    def train(self, features: np.ndarray) -> None:
        """Train logistic regression with enrollment features."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        
        # Flatten features if multi-dimensional
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        self.enrollment_features = features
        
        # Create binary labels (1 for enrolled speaker, 0 for impostor)
        # Since we only have enrolled speaker data, create synthetic negative samples
        n_samples = features.shape[0]
        
        # Generate negative samples by adding noise to enrollment features
        negative_samples = features + np.random.normal(0, 0.5, features.shape)
        
        # Combine positive and negative samples
        X = np.vstack([features, negative_samples])
        y = np.hstack([np.ones(n_samples), np.zeros(n_samples)])
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model = LogisticRegression(C=self.C, random_state=42)
        self.model.fit(X_scaled, y)
    
    def predict(self, features: np.ndarray) -> Tuple[bool, float]:
        """Predict speaker verification."""
        if self.model is None:
            raise ValueError("Model not trained")
        
        # Flatten features if multi-dimensional
        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Get probabilities
        probabilities = self.model.predict_proba(features_scaled)[:, 1]  # Probability of class 1
        mean_prob = np.mean(probabilities)
        
        # Decision based on probability threshold
        decision = mean_prob > 0.5
        confidence = mean_prob
        
        return decision, confidence