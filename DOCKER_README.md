# Docker Instructions for Underwater Acoustic Classification

## Quick Start

### 1. Build the Docker Image
```powershell
cd C:\Users\patle\Desktop\EnsambleDoc
docker build -t acoustic-classifier .
```

### 2. Run Inference

#### Run Ensemble Model (Default - Recommended)
```powershell
docker run --rm -v "D:\your\audio\folder":/data -v "D:\output\folder":/output acoustic-classifier
```

#### Run Specific Model
```powershell
# CNN Model
docker run --rm -v "D:\audio":/data -v "D:\output":/output acoustic-classifier --input /data --output /output/cnn_results.json --model cnn

# LightGBM Model
docker run --rm -v "D:\audio":/data -v "D:\output":/output acoustic-classifier --input /data --output /output/lgbm_results.json --model lgbm

# XGBoost Model
docker run --rm -v "D:\audio":/data -v "D:\output":/output acoustic-classifier --input /data --output /output/xgb_results.json --model xgb

# YAMNet Ocean Classifier
docker run --rm -v "D:\audio":/data -v "D:\output":/output acoustic-classifier --input /data --output /output/yamnet_results.json --model yamnet
```

#### Custom Confidence Threshold
```powershell
docker run --rm -v "D:\audio":/data -v "D:\output":/output acoustic-classifier --input /data --output /output/results.json --model ensemble --threshold 0.60
```

---

## Using the Helper Script (Windows)

### Build
```cmd
docker_run.bat build
```

### Run Models
```cmd
docker_run.bat ensemble "D:\test_audio"
docker_run.bat cnn "D:\test_audio"
docker_run.bat lgbm "D:\test_audio"
docker_run.bat xgb "D:\test_audio"
docker_run.bat yamnet "D:\test_audio"
```

### Interactive Shell (for debugging)
```cmd
docker_run.bat shell "D:\test_audio"
```

---

## Volume Mapping

| Container Path | Description |
|---------------|-------------|
| `/data` | Input audio files (mount your audio folder here) |
| `/output` | Output JSON results (mount your output folder here) |

---

## Available Models

| Model | Flag | Description |
|-------|------|-------------|
| **ensemble** | `--model ensemble` | Weighted combination of CNN, LightGBM, XGBoost (default) |
| **cnn** | `--model cnn` | 1D Convolutional Neural Network |
| **lgbm** | `--model lgbm` | LightGBM Gradient Boosting |
| **xgb** | `--model xgb` | XGBoost Classifier |
| **yamnet** | `--model yamnet` | YAMNet Ocean Classifier (standalone) |

---

## Output Format

The output JSON follows this structure:
```json
{
    "audios": [
        {"id": 1, "file_name": "audio1.wav", "duration": 120.5}
    ],
    "annotations": [
        {
            "id": 1,
            "audio_id": 1,
            "category_id": 1,
            "start_time": 0.0,
            "end_time": 5.0,
            "duration": 5.0,
            "score": 0.85
        }
    ],
    "categories": [
        {"id": 1, "name": "vessel"},
        {"id": 2, "name": "marine_animal"},
        {"id": 3, "name": "natural_sound"},
        {"id": 4, "name": "other_anthropogenic"}
    ]
}
```

---

## Troubleshooting

### Check Docker image
```powershell
docker images | findstr acoustic-classifier
```

### View container logs
```powershell
docker logs <container_id>
```

### Remove image and rebuild
```powershell
docker rmi acoustic-classifier
docker build -t acoustic-classifier .
```

### Run with verbose output
```powershell
docker run --rm -v "D:\audio":/data -v "D:\output":/output -e PYTHONUNBUFFERED=1 acoustic-classifier
```
