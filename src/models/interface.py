from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple


class ModelInterface(ABC):
    """Base interface for speaker verification models."""
    
    @abstractmethod
    def train(self, features: np.ndarray) -> None:
        """
        Train the model with enrollment features.
        
        Args:
            features: Feature vectors for training
        """
        pass
    
    @abstractmethod
    def predict(self, features: np.ndarray) -> Tuple[bool, float]:
        """
        Predict if the features match the enrolled speaker.
        
        Args:
            features: Feature vectors for prediction
            
        Returns:
            Tuple of (decision, confidence_score)
        """
        pass