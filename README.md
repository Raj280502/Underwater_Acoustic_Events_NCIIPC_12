# 🌊 Underwater Acoustic Classification System

> AI Grand Challenge - Problem Statement No. 12 (Underwater Domain Awareness)

An ensemble-based deep learning system for classifying underwater acoustic sounds into four categories.

## 📋 Table of Contents

- [Overview](#overview)
- [Categories](#categories)
- [Quick Start](#quick-start)
- [Installation](#installation)
- [Usage](#usage)
- [Models](#models)
- [Docker](#docker)
- [Project Structure](#project-structure)
- [Training](#training)
- [License](#license)

---

## Overview

This system uses an **ensemble approach** combining three machine learning models:
- **CNN (1D Convolutional Neural Network)** - 40% weight
- **LightGBM** - 30% weight  
- **XGBoost** - 30% weight

The system processes audio files, extracts mel-spectrogram features, and classifies underwater sounds with high accuracy.

## Categories

| Category ID | Name | Description |
|-------------|------|-------------|
| 1 | **Vessel** | Ship engines, propellers, motor boats |
| 2 | **Marine Animal** | Whale calls, dolphin clicks, fish sounds |
| 3 | **Natural Sound** | Waves, rain, underwater currents |
| 4 | **Other Anthropogenic** | Sonar, construction, industrial noise |

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download pre-trained models
python download_models.py

# 4. Run inference
python inference.py --input /path/to/audio --output results.json
```

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-compatible GPU for faster inference

### Step 1: Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download Pre-trained Models

The model files are not included in the repository due to their size. Download them using:

```bash
python download_models.py
```

**Alternative: Manual Download**

Download models from [GitHub Releases](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME/releases) and place them in:

```
cnn/cnn/saved_1dcnn_model/
├── 1dcnn_model.h5
├── best_1dcnn.h5
└── scaler.pkl

lightgbm/lightgbm/acoustic_classifier_output_v1/
├── classifier.pkl
└── scaler.pkl

xgboost/xgboost/saved_model/
├── classifier.pkl
├── scaler.pkl
└── pca.pkl

oceanclassifieryamnet/oceanclassifieryamnet/
└── oceanclassifier_improved.h5
```

---

## Usage

### Basic Inference

```bash
# Process a single audio file
python inference.py --input audio.wav --output results.json

# Process a directory of audio files
python inference.py --input /path/to/audio/folder --output results.json
```

### Model Selection

```bash
# Ensemble model (default - recommended)
python inference.py --input audio/ --output results.json --model ensemble

# Individual models
python inference.py --input audio/ --output results.json --model cnn
python inference.py --input audio/ --output results.json --model lgbm
python inference.py --input audio/ --output results.json --model xgb
python inference.py --input audio/ --output results.json --model yamnet
```

### Custom Confidence Threshold

```bash
# Only include predictions with confidence >= 0.60
python inference.py --input audio/ --output results.json --threshold 0.60
```

### Supported Audio Formats

- WAV (recommended)
- MP3
- FLAC
- OGG
- M4A

---

## Models

### Ensemble Architecture

```
Audio Input → Mel Spectrogram → ┬─→ CNN (40%) ──────┐
                                ├─→ LightGBM (30%) ─┼─→ Weighted Average → Output
                                └─→ XGBoost (30%) ──┘
```

### Audio Processing Parameters

| Parameter | Value |
|-----------|-------|
| Sample Rate | 16,000 Hz |
| Segment Duration | 5.0 seconds |
| Mel Bands | 128 |
| Hop Length | 512 |
| Confidence Threshold | 0.50 |

---

## Docker

### Build Image

```bash
docker build -t acoustic-classifier .
```

### Run Inference

```bash
# Windows PowerShell
docker run --rm -v "D:\audio":/data -v "D:\output":/output acoustic-classifier

# Linux/Mac
docker run --rm -v /path/to/audio:/data -v /path/to/output:/output acoustic-classifier
```

### Using Helper Script (Windows)

```cmd
docker_run.bat build
docker_run.bat ensemble "D:\test_audio"
```

See [DOCKER_README.md](DOCKER_README.md) for detailed Docker instructions.

---

## Project Structure

```
├── inference.py              # Main inference pipeline
├── download_models.py        # Model downloader script
├── requirements.txt          # Python dependencies
├── Dockerfile               # Docker configuration
├── docker_run.bat           # Windows Docker helper
├── DOCKER_README.md         # Docker documentation
├── TECHNICAL_REPORT.md      # Detailed technical report
│
├── cnn/cnn/                  # CNN model
│   ├── cnntesting.py
│   └── saved_1dcnn_model/   # Model files (download required)
│
├── lightgbm/lightgbm/       # LightGBM model
│   ├── lighttest.py
│   └── acoustic_classifier_output_v1/
│
├── xgboost/xgboost/         # XGBoost model
│   ├── trainingscript.py    # Training script
│   └── saved_model/
│
└── oceanclassifieryamnet/   # YAMNet model (standalone)
    └── oceanclassifieryamnet/
```

---

## Training

To train models from scratch, you need the underwater acoustic dataset.

### XGBoost Training

```bash
cd xgboost/xgboost
# Update DATA_DIR in trainingscript.py to point to your dataset
python trainingscript.py
```

### Dataset Structure

```
raw_data/
├── Vessels/
│   └── *.wav
├── Marine Animals/
│   └── *.wav
├── Natural Sounds/
│   └── *.wav
└── Anthropogenic/
    └── *.wav
```

---

## Output Format

The output JSON follows the competition submission format:

```json
{
  "annotations": [
    {
      "audio_id": "audio_001.wav",
      "category_id": 1,
      "category_name": "vessel",
      "start_time": 0.0,
      "end_time": 5.0,
      "score": 0.85
    }
  ]
}
```

---

## Performance

| Model | Accuracy | Notes |
|-------|----------|-------|
| CNN | ~85% | Best for temporal patterns |
| LightGBM | ~82% | Fastest inference |
| XGBoost | ~83% | Most robust |
| **Ensemble** | **~87%** | **Recommended** |

---

## License

This project was developed for the AI Grand Challenge - Underwater Domain Awareness.

---

## Authors

- Team EnsambleDoc

---

## Acknowledgments

- AI Grand Challenge organizers
- Google YAMNet for transfer learning base model
- Open-source audio processing libraries (librosa, soundfile)
