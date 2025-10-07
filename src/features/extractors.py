import numpy as np
from .interface import FeatureExtractorInterface


class MFCCExtractor(FeatureExtractorInterface):
    """Extract MFCC features from audio."""
    
    def __init__(self, n_mfcc: int = 13, n_fft: int = 2048, hop_length: int = 512, n_mels: int = 128):
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
    
    def extract(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """Extract MFCC features."""
        import librosa
        mfccs = librosa.feature.mfcc(
            y=audio_data, 
            sr=sample_rate, 
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels
        )
        return mfccs.T  # Return time x features


class ZCRExtractor(FeatureExtractorInterface):
    """Extract Zero Crossing Rate features."""
    
    def __init__(self, frame_length: int = 2048, hop_length: int = 512):
        self.frame_length = frame_length
        self.hop_length = hop_length
    
    def extract(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """Extract ZCR features."""
        import librosa
        zcr = librosa.feature.zero_crossing_rate(
            audio_data, 
            frame_length=self.frame_length, 
            hop_length=self.hop_length
        )
        return zcr.T


class PitchExtractor(FeatureExtractorInterface):
    """Extract pitch features from audio."""
    
    def __init__(self, hop_length: int = 512, fmin: float = 80.0, fmax: float = 400.0):
        self.hop_length = hop_length
        self.fmin = fmin
        self.fmax = fmax
    
    def extract(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """Extract pitch features."""
        import librosa
        pitches, magnitudes = librosa.piptrack(
            y=audio_data, 
            sr=sample_rate, 
            hop_length=self.hop_length,
            fmin=self.fmin,
            fmax=self.fmax
        )
        
        # Extract the pitch with highest magnitude at each time frame
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            pitch_values.append(pitch if pitch > 0 else 0)
        
        return np.array(pitch_values).reshape(-1, 1)


class FbankExtractor(FeatureExtractorInterface):
    """Extract filter bank features."""
    
    def __init__(self, n_mels: int = 40, n_fft: int = 2048, hop_length: int = 512):
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
    
    def extract(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """Extract filter bank features."""
        import librosa
        mel_spec = librosa.feature.melspectrogram(
            y=audio_data,
            sr=sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        # Convert to log scale
        log_mel_spec = librosa.power_to_db(mel_spec)
        return log_mel_spec.T


class PLPExtractor(FeatureExtractorInterface):
    """Extract PLP (Perceptual Linear Prediction) features."""
    
    def __init__(self, n_coeffs: int = 13, n_fft: int = 2048, hop_length: int = 512):
        self.n_coeffs = n_coeffs
        self.n_fft = n_fft
        self.hop_length = hop_length
    
    def extract(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """Extract PLP features (simplified implementation)."""
        # Simplified PLP: use mel-frequency cepstral coefficients with different weighting
        import librosa
        
        # Get mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio_data,
            sr=sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # Apply equal loudness pre-emphasis (simplified)
        equal_loudness = np.power(mel_spec, 0.33)
        
        # Convert to DCT (similar to MFCC but with different preprocessing)
        log_spec = np.log(equal_loudness + 1e-10)
        plp_coeffs = np.fft.dct(log_spec, axis=0, norm='ortho')[:self.n_coeffs]
        
        return plp_coeffs.T