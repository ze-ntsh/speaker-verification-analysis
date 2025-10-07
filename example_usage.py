"""
Example usage of the Speaker Verification System.
"""

import numpy as np
from src.core.speaker_verification_system import SpeakerVerificationSystem
from src.features import MFCCExtractor, ZCRExtractor, PitchExtractor
from src.preprocessors import SilenceRemoval, NoiseReduction, AudioResampler
from src.models import SVMModel, GMMModel, CosineDistanceModel, EuclideanDistanceModel
from src.utils import PerformanceProfiler


def generate_sample_audio(duration=3, sample_rate=16000, freq=440):
    """Generate sample audio data for testing."""
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    # Generate a simple sine wave with some noise
    audio = np.sin(2 * np.pi * freq * t) + 0.1 * np.random.randn(len(t))
    return audio


def main():
    # Configure feature extractors
    feature_extractors = [
        MFCCExtractor(n_mfcc=13),
        ZCRExtractor(),
        PitchExtractor(),
    ]
    
    # Configure preprocessors
    preprocessors = [
        SilenceRemoval(),
        NoiseReduction(),
        AudioResampler(target_sample_rate=16000),
    ]
    
    # Configure profiler
    profiler = PerformanceProfiler({
        "preprocessing": True,
        "feature_extraction": True,
        "model_training": True,
        "verification": True
    })
    
    # Test different models
    models_to_test = [
        ("Cosine Distance", CosineDistanceModel(threshold=0.7)),
        ("Euclidean Distance", EuclideanDistanceModel()),
        ("SVM", SVMModel()),
        ("GMM", GMMModel(n_components=4)),
    ]
    
    for model_name, model in models_to_test:
        print(f"\n{'='*50}")
        print(f"Testing {model_name} Model")
        print(f"{'='*50}")
        
        # Create system
        system = SpeakerVerificationSystem(
            feature_extractors=feature_extractors,
            preprocessors=preprocessors,
            model=model,
            profiler=profiler,
        )
        
        # Generate enrollment audio (speaker 1)
        enrollment_audio = generate_sample_audio(duration=3, freq=440)
        
        # Generate verification audio (same speaker)
        verification_audio_same = generate_sample_audio(duration=2, freq=445)  # Slightly different
        
        # Generate verification audio (different speaker)
        verification_audio_different = generate_sample_audio(duration=2, freq=330)  # Different frequency
        
        try:
            # Enroll speaker
            print("Enrolling speaker...")
            system.enroll(enrollment_audio, sample_rate=16000)
            
            # Verify same speaker
            print("Verifying same speaker...")
            decision1, confidence1 = system.verify(verification_audio_same, sample_rate=16000)
            print(f"Same speaker - Decision: {decision1}, Confidence: {confidence1:.3f}")
            
            # Verify different speaker
            print("Verifying different speaker...")
            decision2, confidence2 = system.verify(verification_audio_different, sample_rate=16000)
            print(f"Different speaker - Decision: {decision2}, Confidence: {confidence2:.3f}")
            
            # Print performance metrics
            print("\nPerformance Metrics:")
            metrics = profiler.get_metrics()
            for metric, value in metrics.items():
                if isinstance(value, float):
                    print(f"  {metric}: {value:.4f}")
                else:
                    print(f"  {metric}: {value}")
            
            # Reset profiler for next model
            profiler.reset()
            
        except Exception as e:
            print(f"Error testing {model_name}: {e}")


if __name__ == "__main__":
    main()