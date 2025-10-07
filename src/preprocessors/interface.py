from abc import ABC, abstractmethod
import numpy as np


class PreprocessorInterface(ABC):
    """Base interface for audio preprocessors."""
    
    @abstractmethod
    def process(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Process audio data.
        
        Args:
            audio_data: Input audio signal
            sample_rate: Sample rate of the audio
            
        Returns:
            Processed audio data
        """
        pass