import numpy as np
from typing import List, Tuple, Optional
from ..preprocessors.interface import PreprocessorInterface
from ..features.interface import FeatureExtractorInterface
from ..models.interface import ModelInterface
from ..utils import PerformanceProfiler


class SpeakerVerificationSystem:
    """Main speaker verification system class."""
    
    def __init__(
        self,
        feature_extractors: List[FeatureExtractorInterface],
        model: ModelInterface,
        preprocessors: Optional[List[PreprocessorInterface]] = None,
        profiler: Optional[PerformanceProfiler] = None,
        window_size: int = 2048,
        hop_length: int = 512
    ):
        """
        Initialize the speaker verification system.
        
        Args:
            feature_extractors: List of feature extractors to use
            model: Model for speaker verification
            preprocessors: Optional list of preprocessors
            profiler: Optional performance profiler
            window_size: Window size for audio processing
            hop_length: Hop length for audio processing
        """
        self.feature_extractors = feature_extractors
        self.model = model
        self.preprocessors = preprocessors or []
        self.profiler = profiler
        self.window_size = window_size
        self.hop_length = hop_length
        self.is_enrolled = False
        
    def _preprocess_audio(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply preprocessing steps to audio data."""
        if self.profiler:
            self.profiler.start_timing("preprocessing")
        
        processed_audio = audio_data.copy()
        for preprocessor in self.preprocessors:
            processed_audio = preprocessor.process(processed_audio, sample_rate)
        
        if self.profiler:
            self.profiler.end_timing("preprocessing")
        
        return processed_audio
    
    def _extract_features(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """Extract features from audio data using all feature extractors."""
        if self.profiler:
            self.profiler.start_timing("feature_extraction")
        
        all_features = []
        
        for extractor in self.feature_extractors:
            features = extractor.extract(audio_data, sample_rate)
            
            # Ensure features are 2D (time x features)
            if features.ndim == 1:
                features = features.reshape(-1, 1)
            
            all_features.append(features)
        
        # Concatenate all features along feature dimension
        if len(all_features) > 1:
            # Find minimum time dimension
            min_time = min(feat.shape[0] for feat in all_features)
            # Truncate all features to same time dimension
            all_features = [feat[:min_time] for feat in all_features]
            combined_features = np.hstack(all_features)
        else:
            combined_features = all_features[0]
        
        if self.profiler:
            self.profiler.end_timing("feature_extraction")
        
        return combined_features
    
    def enroll(self, audio_data: np.ndarray, sample_rate: int = 16000) -> None:
        """
        Enroll a speaker using their voice sample.
        
        Args:
            audio_data: Audio data as numpy array
            sample_rate: Sample rate of the audio
        """
        # Preprocess audio
        processed_audio = self._preprocess_audio(audio_data, sample_rate)
        
        # Extract features
        features = self._extract_features(processed_audio, sample_rate)
        
        # Train model
        if self.profiler:
            self.profiler.start_timing("model_training")
        
        self.model.train(features)
        
        if self.profiler:
            self.profiler.end_timing("model_training")
        
        self.is_enrolled = True
    
    def verify(self, audio_data: np.ndarray, sample_rate: int = 16000) -> Tuple[bool, float]:
        """
        Verify if the given voice sample matches the enrolled speaker.
        
        Args:
            audio_data: Audio data as numpy array
            sample_rate: Sample rate of the audio
            
        Returns:
            Tuple of (decision, confidence_score)
        """
        if not self.is_enrolled:
            raise ValueError("No speaker enrolled. Call enroll() first.")
        
        if self.profiler:
            self.profiler.start_timing("verification")
        
        # Preprocess audio
        processed_audio = self._preprocess_audio(audio_data, sample_rate)
        
        # Extract features
        features = self._extract_features(processed_audio, sample_rate)
        
        # Make prediction
        decision, confidence = self.model.predict(features)
        
        if self.profiler:
            self.profiler.end_timing("verification")
        
        return decision, confidence
    
    def reset(self) -> None:
        """Reset the system (clear enrollment)."""
        self.is_enrolled = False
        if hasattr(self.model, 'reset'):
            self.model.reset()
        if self.profiler:
            self.profiler.reset()