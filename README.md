# Speaker Verification System

A modular, black-box-style speaker verification system that verifies whether a person speaking is the enrolled speaker.

## Features

- **Configurable Feature Extraction**: Support for MFCC, ZCR, Pitch, Filter Bank, and PLP features
- **Interchangeable Models**: SVM, GMM, Logistic Regression, and distance-based models (Euclidean, Cosine)
- **Preprocessing Pipeline**: Silence removal, noise reduction, and audio resampling
- **Performance Profiling**: Built-in performance metrics tracking
- **Modular Design**: Easy to extend with new features and models

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from src.core.speaker_verification_system import SpeakerVerificationSystem
from src.features import MFCCExtractor, ZCRExtractor
from src.preprocessors import SilenceRemoval, AudioResampler
from src.models import CosineDistanceModel
from src.utils import PerformanceProfiler

# Configure components
feature_extractors = [
    MFCCExtractor(n_mfcc=13),
    ZCRExtractor(),
]

preprocessors = [
    SilenceRemoval(),
    AudioResampler(target_sample_rate=16000),
]

profiler = PerformanceProfiler({
    "preprocessing": True,
    "feature_extraction": True,
    "model_training": True,
    "verification": True
})

model = CosineDistanceModel(threshold=0.7)

# Create system
system = SpeakerVerificationSystem(
    feature_extractors=feature_extractors,
    preprocessors=preprocessors,
    model=model,
    profiler=profiler,
)

# Enroll speaker
system.enroll(enrollment_audio_data, sample_rate=16000)

# Verify speaker
decision, confidence = system.verify(test_audio_data, sample_rate=16000)

# Get performance metrics
metrics = system.profiler.get_metrics()
print(metrics)
```

### Running the Example

```bash
python example_usage.py
```

## Architecture

### Directory Structure

```
src/
├── core/
│   └── speaker_verification_system.py  # Main system class
├── preprocessors/
│   ├── interface.py                     # Base preprocessor interface
│   ├── audio_processors.py             # Preprocessor implementations
│   └── __init__.py
├── features/
│   ├── interface.py                     # Base feature extractor interface
│   ├── extractors.py                    # Feature extractor implementations
│   └── __init__.py
├── models/
│   ├── interface.py                     # Base model interface
│   ├── classifiers.py                   # Model implementations
│   └── __init__.py
└── utils.py                            # Performance profiler and utilities
```

### Components

#### Feature Extractors
- **MFCCExtractor**: Mel-frequency cepstral coefficients
- **ZCRExtractor**: Zero crossing rate
- **PitchExtractor**: Fundamental frequency extraction
- **FbankExtractor**: Filter bank features
- **PLPExtractor**: Perceptual linear prediction

#### Models
- **SVMModel**: One-class Support Vector Machine
- **GMMModel**: Gaussian Mixture Model
- **EuclideanDistanceModel**: Distance-based verification
- **CosineDistanceModel**: Cosine similarity-based verification
- **LogisticRegressionModel**: Binary classification approach

#### Preprocessors
- **SilenceRemoval**: Remove silent segments
- **NoiseReduction**: Basic noise filtering
- **AudioResampler**: Sample rate conversion

#### Performance Profiler
Tracks computational metrics:
- Preprocessing time
- Feature extraction time
- Model training time
- Verification time
- CPU time for each operation

## Extending the System

### Adding New Feature Extractors

```python
from src.features.interface import FeatureExtractorInterface

class CustomFeatureExtractor(FeatureExtractorInterface):
    def extract(self, audio_data, sample_rate):
        # Implement feature extraction
        return features
```

### Adding New Models

```python
from src.models.interface import ModelInterface

class CustomModel(ModelInterface):
    def train(self, features):
        # Implement training
        pass
    
    def predict(self, features):
        # Implement prediction
        return decision, confidence
```

### Adding New Preprocessors

```python
from src.preprocessors.interface import PreprocessorInterface

class CustomPreprocessor(PreprocessorInterface):
    def process(self, audio_data, sample_rate):
        # Implement preprocessing
        return processed_audio
```

## Performance Metrics

The system tracks the following metrics:
- `preprocessing_time`: Time spent on audio preprocessing
- `feature_extraction_time`: Time spent extracting features
- `model_training_time`: Time spent training the model
- `verification_time`: Time spent on verification
- `*_cpu_time`: CPU time for each operation

All metrics exclude I/O operations and focus on computational performance.