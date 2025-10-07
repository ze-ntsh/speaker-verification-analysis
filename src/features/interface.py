from abc import ABC, abstractmethod
import numpy as np


class FeatureExtractorInterface(ABC):
    """Base interface for feature extractors."""
    
    @abstractmethod
    def extract(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Extract features from audio data.
        
        Args:
            audio_data: Input audio signal
            sample_rate: Sample rate of the audio
            
        Returns:
            Extracted features as numpy array
        """
        pass