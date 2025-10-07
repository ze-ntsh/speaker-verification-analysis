import numpy as np
from .interface import PreprocessorInterface


class SilenceRemoval(PreprocessorInterface):
    """Remove silence from audio based on energy threshold."""
    
    def __init__(self, threshold_db: float = -40, frame_length: int = 2048, hop_length: int = 512):
        self.threshold_db = threshold_db
        self.frame_length = frame_length
        self.hop_length = hop_length
    
    def process(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """Remove silent frames from audio."""
        # Convert to dB
        energy = np.array([
            np.sum(audio_data[i:i+self.frame_length]**2) 
            for i in range(0, len(audio_data) - self.frame_length, self.hop_length)
        ])
        
        energy_db = 10 * np.log10(energy + 1e-10)
        
        # Find non-silent frames
        non_silent_frames = energy_db > self.threshold_db
        
        # Reconstruct audio
        result = []
        for i, is_voice in enumerate(non_silent_frames):
            if is_voice:
                start_idx = i * self.hop_length
                end_idx = start_idx + self.frame_length
                result.extend(audio_data[start_idx:end_idx])
        
        return np.array(result) if result else audio_data


class NoiseReduction(PreprocessorInterface):
    """Basic noise reduction using spectral subtraction."""
    
    def __init__(self, alpha: float = 2.0, beta: float = 0.1):
        self.alpha = alpha
        self.beta = beta
    
    def process(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply basic noise reduction."""
        # Simple high-pass filter to remove low-frequency noise
        from scipy import signal
        b, a = signal.butter(4, 300.0 / (sample_rate / 2), btype='high')
        return signal.filtfilt(b, a, audio_data)


class AudioResampler(PreprocessorInterface):
    """Resample audio to target sample rate."""
    
    def __init__(self, target_sample_rate: int = 16000):
        self.target_sample_rate = target_sample_rate
    
    def process(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """Resample audio to target sample rate."""
        if sample_rate == self.target_sample_rate:
            return audio_data
        
        from scipy import signal
        num_samples = int(len(audio_data) * self.target_sample_rate / sample_rate)
        return signal.resample(audio_data, num_samples)