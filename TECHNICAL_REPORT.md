# Technical Report: Underwater Acoustic Classification System
## AI Grand Challenge - Problem Statement No. 12 (Underwater Domain Awareness)

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Models Description](#3-models-description)
4. [Inference Pipeline](#4-inference-pipeline)
5. [Docker Implementation](#5-docker-implementation)
6. [Input/Output Specifications](#6-inputoutput-specifications)
7. [Commands to Run](#7-commands-to-run)
8. [Technical Specifications](#8-technical-specifications)

---

## 1. Project Overview

### 1.1 Objective
Develop an ensemble-based acoustic classification system for underwater domain awareness that can detect and classify underwater sounds into four categories:
- **Vessel** (category_id: 1)
- **Marine Animal** (category_id: 2)
- **Natural Sound** (category_id: 3)
- **Other Anthropogenic** (category_id: 4)

### 1.2 Key Features
- ✅ **Ensemble Model**: Combines CNN, LightGBM, and XGBoost for robust predictions
- ✅ **Individual Model Support**: Can run any model independently
- ✅ **GPU/CPU Auto-Detection**: Automatically uses GPU if available, falls back to CPU
- ✅ **Flexible Input**: Supports single files and directories (WAV, MP3, FLAC, OGG, M4A)
- ✅ **Dockerized**: Fully containerized for consistent deployment
- ✅ **Competition-Ready**: Output format matches submission requirements

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    INFERENCE PIPELINE                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │  Audio   │───▶│  Librosa     │───▶│  Mel Spectrogram     │  │
│  │  Input   │    │  Load & SR   │    │  Feature Extraction  │  │
│  └──────────┘    │  (16kHz)     │    │  (128 mels, 512 hop) │  │
│                  └──────────────┘    └──────────┬───────────┘  │
│                                                  │               │
│                  ┌───────────────────────────────┼───────────┐  │
│                  │           MODEL SELECTION     ▼           │  │
│                  │  ┌─────────────────────────────────────┐  │  │
│                  │  │         ENSEMBLE (Default)          │  │  │
│                  │  │  ┌─────┐  ┌───────┐  ┌─────────┐   │  │  │
│                  │  │  │ CNN │  │LightGBM│  │ XGBoost │   │  │  │
│                  │  │  │ 40% │  │  30%   │  │   30%   │   │  │  │
│                  │  │  └──┬──┘  └───┬───┘  └────┬────┘   │  │  │
│                  │  │     └─────────┴───────────┘         │  │  │
│                  │  │              ▼                      │  │  │
│                  │  │     Weighted Average                │  │  │
│                  │  └─────────────────────────────────────┘  │  │
│                  │                                           │  │
│                  │  ┌─────────────────────────────────────┐  │  │
│                  │  │      INDIVIDUAL MODELS              │  │  │
│                  │  │  • CNN only    • LightGBM only      │  │  │
│                  │  │  • XGBoost only • YAMNet (separate) │  │  │
│                  │  └─────────────────────────────────────┘  │  │
│                  └───────────────────────────────────────────┘  │
│                                      │                          │
│                                      ▼                          │
│                  ┌───────────────────────────────────────────┐  │
│                  │          POST-PROCESSING                  │  │
│                  │  • Confidence Threshold (≥0.50)          │  │
│                  │  • Segment Merging (consecutive same class)│  │
│                  │  • Score Averaging for merged segments    │  │
│                  └───────────────────────────────────────────┘  │
│                                      │                          │
│                                      ▼                          │
│                  ┌───────────────────────────────────────────┐  │
│                  │          JSON OUTPUT                      │  │
│                  │  (Competition submission format)          │  │
│                  └───────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Models Description

### 3.1 CNN Model (1D Convolutional Neural Network)
- **Architecture**: 1D CNN with multiple convolutional layers
- **Input**: Mel spectrogram features (scaled)
- **File**: `cnn/cnn/saved_1dcnn_model/1dcnn_model.h5`
- **Scaler**: `cnn/cnn/saved_1dcnn_model/scaler.pkl`
- **Ensemble Weight**: 40%
- **Strengths**: Excellent at capturing temporal patterns in audio

### 3.2 LightGBM Model
- **Architecture**: Gradient Boosting Decision Tree
- **Input**: Flattened mel spectrogram features (scaled)
- **File**: `lightgbm/lightgbm/acoustic_classifier_output_v1/classifier.pkl`
- **Scaler**: `lightgbm/lightgbm/acoustic_classifier_output_v1/scaler.pkl`
- **Ensemble Weight**: 30%
- **Strengths**: Fast, efficient, good for feature-based classification

### 3.3 XGBoost Model
- **Architecture**: Extreme Gradient Boosting
- **Input**: Flattened mel spectrogram features (scaled)
- **File**: `xgboost/xgboost/saved_model/classifier.pkl`
- **Scaler**: `xgboost/xgboost/saved_model/scaler.pkl`
- **Ensemble Weight**: 30%
- **Strengths**: Robust, handles overfitting well

### 3.4 YAMNet Ocean Classifier (Standalone)
- **Architecture**: Transfer learning from Google's YAMNet
- **Input**: Raw audio waveform (16kHz)
- **File**: `oceanclassifieryamnet/oceanclassifieryamnet/oceanclassifier_improved.h5`
- **Note**: NOT included in ensemble, runs independently

---

## 4. Inference Pipeline

### 4.1 Audio Processing
```python
# Configuration
SAMPLE_RATE = 16000 Hz
SEGMENT_DURATION = 5.0 seconds
N_MELS = 128
HOP_LENGTH = 512
```

### 4.2 Processing Steps
1. **Load Audio**: Using librosa at 16kHz sample rate, mono channel
2. **Segmentation**: Split audio into 5-second segments (80,000 samples)
3. **Feature Extraction**: Compute mel spectrogram (128 mel bands)
4. **Model Inference**: 
   - For ensemble: Get predictions from CNN, LightGBM, XGBoost
   - Apply weighted averaging (40%, 30%, 30%)
5. **Confidence Filtering**: Only keep predictions with score ≥ 0.50
6. **Segment Merging**: Combine consecutive segments with same class
7. **Output Generation**: Create JSON in submission format

### 4.3 Category Mapping
| Internal Class Name | Category ID | Output Name |
|---------------------|-------------|-------------|
| Vessels | 1 | vessel |
| Marine Animals | 2 | marine_animal |
| Natural Sounds | 3 | natural_sound |
| Anthropogenic | 4 | other_anthropogenic |

---

## 5. Docker Implementation

### 5.1 Dockerfile Overview
```dockerfile
# Base Image
FROM python:3.10-slim

# System Dependencies
- libsndfile1 (audio file handling)
- ffmpeg (audio format conversion)
- libgomp1 (OpenMP for parallel processing)

# Python Dependencies
- tensorflow>=2.10.0
- tensorflow-hub>=0.12.0
- librosa>=0.10.0
- lightgbm>=3.3.0
- xgboost>=1.7.0
- scikit-learn>=1.0.0
- numpy, joblib, soundfile, audioread

# Entry Point
ENTRYPOINT ["python", "inference.py"]
CMD ["--input", "/data", "--output", "/output/submission_results.json", "--model", "ensemble"]
```

### 5.2 Docker Image Details
- **Image Name**: `acoustic-classifier_3.0`
- **Base**: Python 3.10-slim
- **Size**: ~3-4 GB (includes all models and dependencies)

### 5.3 GPU/CPU Auto-Detection
The inference script automatically:
1. Checks for available GPU using `tf.config.list_physical_devices('GPU')`
2. Configures GPU memory growth if available
3. Falls back to CPU if GPU initialization fails
4. Logs device information at startup

---

## 6. Input/Output Specifications

### 6.1 Input Formats Supported
- WAV (recommended)
- MP3
- FLAC
- OGG
- M4A

### 6.2 Input Modes
- **Single File**: `/data/audio.wav`
- **Directory**: `/data/` (processes all audio files recursively)

### 6.3 Output Format (JSON)
```json
{
    "info": {
        "description": "Grand Challenge UDA",
        "version": "1.0",
        "year": 2025
    },
    "audios": [
        {
            "id": 1,
            "file_name": "Test_001.wav",
            "file_path": "/data/Test_001.wav",
            "duration": 380.0
        }
    ],
    "categories": [
        {"id": 1, "name": "vessel"},
        {"id": 2, "name": "marine_animal"},
        {"id": 3, "name": "natural_sound"},
        {"id": 4, "name": "other_anthropogenic"}
    ],
    "annotations": [
        {
            "id": 1,
            "audio_id": 1,
            "category_id": 1,
            "start_time": 10.0,
            "end_time": 100.0,
            "duration": 90.0,
            "score": 0.884
        }
    ]
}
```

---

## 7. Commands to Run

### 7.1 Load Docker Image (On VM)
```bash
# Load from .tar file
docker load -i acoustic-classifier_3.0.tar

# Verify image loaded
docker images | grep acoustic
```

### 7.2 Run Ensemble Model (Default - Recommended)
```bash
docker run --rm --gpus all \
  -v /path/to/audio:/data \
  -v /path/to/output:/output \
  acoustic-classifier_3.0 \
  --input /data \
  --output /output/ensemble_results.json \
  --model ensemble
```

### 7.3 Run CNN Model Only
```bash
docker run --rm --gpus all \
  -v /path/to/audio:/data \
  -v /path/to/output:/output \
  acoustic-classifier_3.0 \
  --input /data \
  --output /output/cnn_results.json \
  --model cnn
```

### 7.4 Run LightGBM Model Only
```bash
docker run --rm --gpus all \
  -v /path/to/audio:/data \
  -v /path/to/output:/output \
  acoustic-classifier_3.0 \
  --input /data \
  --output /output/lgbm_results.json \
  --model lgbm
```

### 7.5 Run XGBoost Model Only
```bash
docker run --rm --gpus all \
  -v /path/to/audio:/data \
  -v /path/to/output:/output \
  acoustic-classifier_3.0 \
  --input /data \
  --output /output/xgb_results.json \
  --model xgb
```

### 7.6 Run on Single File
```bash
docker run --rm --gpus all \
  -v /path/to/audio:/data \
  -v /path/to/output:/output \
  acoustic-classifier_3.0 \
  --input /data/Test_001.wav \
  --output /output/single_result.json \
  --model ensemble
```

### 7.7 Run Without GPU (CPU Only)
```bash
docker run --rm \
  -v /path/to/audio:/data \
  -v /path/to/output:/output \
  acoustic-classifier_3.0 \
  --input /data \
  --output /output/results.json \
  --model ensemble
```

---

## 8. Technical Specifications

### 8.1 Hardware Requirements
| Resource | Minimum | Recommended |
|----------|---------|-------------|
| CPU | 4 cores | 8+ cores |
| RAM | 8 GB | 16 GB |
| Storage | 5 GB | 10 GB |
| GPU | Optional | NVIDIA (CUDA compatible) |

### 8.2 Software Requirements
- Docker Engine 20.10+
- NVIDIA Container Toolkit (for GPU support)
- Ubuntu 20.04+ / Windows 10+ (with WSL2)

### 8.3 Processing Time (Approximate)
| Input Size | CPU Time | GPU Time |
|------------|----------|----------|
| 1 minute audio | ~5 sec | ~2 sec |
| 10 minute audio | ~30 sec | ~10 sec |
| 60 files (mixed) | ~15 min | ~5 min |

### 8.4 Submission Package
| File | Description |
|------|-------------|
| `acoustic-classifier_3.0.tar` | Docker image |
| `acoustic-classifier_3.0.zip` | Compressed Docker image |
| `acoustic-classifier_3.0_SHA256.txt` | SHA256 hash for verification |

**SHA256 Hash**: `3E924403903865A3096DD9B5489FF71F15AC815017FC846F6F6B21219CF0DC52`

---

## Summary

This underwater acoustic classification system provides:
1. **High Accuracy**: Ensemble of 3 diverse models for robust predictions
2. **Flexibility**: Run individual models or ensemble based on requirements
3. **Portability**: Fully dockerized for consistent deployment
4. **Scalability**: Handles single files or large directories
5. **Compatibility**: Works on both GPU and CPU environments
6. **Competition Ready**: Output matches exact submission format

---

*Report Generated: November 2025*
*Team: AI Grand Challenge - Problem Statement 12*
