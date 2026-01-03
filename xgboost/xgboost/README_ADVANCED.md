# Advanced Underwater Acoustic Classifier

## Overview

Production-grade acoustic classifier for underwater sounds with advanced noise handling, robust feature extraction, and Test-Time Augmentation (TTA) for superior generalization to unseen noisy data.

## Key Features

### 1. **Advanced Noise Handling**
- Adaptive spectral subtraction with over-subtraction factor
- Wiener filtering
- Noise profile estimation from ambient audio
- Robust to real-world noisy conditions

### 2. **Multi-Scale Robust Features**
- **Spectral features**: Centroid, Contrast, Rolloff, Bandwidth, ZCR
- **MFCC** with delta and delta-delta coefficients
- **Mel spectrogram** with statistical aggregation
- **Chromagram** for harmonic content
- **Tonnetz** for tonal relationships
- **Frequency band analysis** (ships=low freq, dolphins=high freq)

### 3. **Aggressive Data Augmentation**
- Handles severe class imbalance (35 vs 6000 files)
- Class-specific augmentation factors
- Time stretching, pitch shifting, noise injection, time masking
- SMOTE for synthetic minority oversampling

### 4. **Domain-Robust Architecture**
- Ensemble of XGBoost + Random Forest
- Balanced class weights
- Proper regularization to prevent overfitting
- File-level train/test split (no data leakage)
- Overlapping segments for better coverage

### 5. **Test-Time Augmentation (TTA)**
- Predicts on multiple augmented versions of test audio
- Averages predictions for robustness
- Handles distribution shift between train/test

## Installation

```powershell
# Install dependencies
pip install -r requirements_advanced.txt
```

## Usage

### Training

```powershell
# Train the advanced model
python advanced_training.py
```

**Configuration** (edit in script):
- `DATA_DIR`: Path to your dataset
- `TARGET_CLASSES`: Class names
- `AUGMENTATION_FACTOR`: Per-class augmentation multiplier
- Model hyperparameters

**Output**:
- `saved_model_advanced/ensemble_classifier.pkl`: Trained ensemble model
- `saved_model_advanced/scaler.pkl`: Feature scaler
- `saved_model_advanced/metadata.json`: Configuration & performance metrics

### Inference

**With TTA (Recommended for noisy test data)**:
```powershell
python advanced_inference.py --input "path/to/test/audio/files" --output predictions.json
```

**Without TTA (Faster but less robust)**:
```powershell
python advanced_inference.py --input "path/to/test/audio/files" --output predictions.json --no_tta
```

**Custom TTA augmentations**:
```powershell
python advanced_inference.py --input "path/to/test/audio/files" --output predictions.json --n_aug 10
```

**Output**: JSON file with per-file predictions and confidence scores.

## Architecture Details

### Feature Extraction Pipeline

1. **Load audio** at 22050 Hz (higher than 16k for better frequency resolution)
2. **Denoise** using adaptive spectral subtraction
3. **Segment** into 5-second overlapping windows (50% overlap)
4. **Extract features**:
   - 25 spectral features
   - 240 MFCC features (20 MFCCs × 3 derivatives × 4 statistics)
   - 690 mel features (128 mels × 5 statistics + 50 temporal)
   - 36 chroma features
   - 12 tonnetz features
   - 16 frequency band features
   - **Total: ~1000+ dimensional feature vector**

5. **Scale** with StandardScaler
6. **Predict** using ensemble model

### Training Pipeline

1. **File-level split** (prevents leakage)
2. **Extract features** with aggressive augmentation for minority classes
3. **Apply SMOTE** for additional synthetic samples
4. **Train ensemble**:
   - XGBoost (600 trees, depth=6, heavy regularization)
   - Random Forest (500 trees, depth=20)
   - Soft voting for final prediction

5. **Evaluate** with balanced accuracy and per-class metrics

### Why This Works for Your Problem

#### Problem 1: **Noisy Test Data**
✅ **Solution**: 
- Adaptive spectral subtraction removes noise
- Spectral contrast is inherently noise-robust
- TTA averages over multiple noise realizations

#### Problem 2: **Domain Shift**
✅ **Solution**:
- Augmentation simulates different recording conditions
- Robust features (ZCR, contrast) generalize better
- Ensemble reduces variance

#### Problem 3: **Severe Class Imbalance**
✅ **Solution**:
- 20× augmentation for Natural Sounds (47 files)
- 20× augmentation for Anthropogenic (35 files)
- Balanced class weights in XGBoost
- SMOTE for synthetic samples

#### Problem 4: **Small Minority Classes**
✅ **Solution**:
- Overlapping segments (2× more samples per file)
- Rich feature set captures rare patterns
- Per-class performance monitoring

## Performance Expectations

### On Your Training Data (expected):
- **Accuracy**: 90-95%
- **Balanced Accuracy**: 85-92%
- All classes should have >80% recall

### On Hackathon Test Data (target):
- **With TTA**: 75-85% (depends on noise level)
- **Without TTA**: 70-80%
- **Key**: Minority classes should not collapse to 0%

## Computational Requirements

### Training:
- **Time**: 2-4 hours (depends on augmentation)
- **RAM**: 8-16 GB
- **CPU**: Multi-core recommended (uses all cores)
- **GPU**: Not required (XGBoost/sklearn are CPU-optimized)

### Inference (60 files with TTA):
- **Time**: ~10-15 minutes
- **RAM**: 4-8 GB

## Tuning for Better Results

If results are still not satisfactory:

### 1. **Increase Augmentation**
```python
AUGMENTATION_FACTOR = {
    "Natural Sounds": 30,      # More aggressive
    "Anthropogenic": 30,
    "Vessels": 1,
    "Marine Animals": 8
}
```

### 2. **Adjust Noise Reduction**
```python
# More aggressive denoising
y_clean = denoise_audio(y, sr, alpha=3.0, beta=0.05)
```

### 3. **More TTA Augmentations**
```bash
python advanced_inference.py --input test_data --n_aug 15
```

### 4. **Ensemble More Models**
Add SVM or LightGBM to the ensemble for diversity.

### 5. **Frequency Range Tuning**
If your hydrophone has limited bandwidth, adjust frequency bands:
```python
bands = [
    (0, 500),      # Ships
    (500, 2000),   # Machinery  
    (2000, 8000),  # Marine mammals (adjust based on your data)
]
```

## Troubleshooting

### Issue: "Out of Memory"
**Solution**: Reduce batch size or augmentation factor

### Issue: "Training too slow"
**Solution**: 
- Reduce `n_estimators` in models
- Reduce augmentation factor for Vessels class
- Use fewer TTA augmentations during inference

### Issue: "Still poor on test data"
**Solution**:
1. Analyze test data spectrograms - what's different?
2. Extract features from test data and compare distributions
3. Increase `alpha` in spectral subtraction (more aggressive denoising)
4. Try training with even more noise augmentation

## Expected Output

### Training:
```
[1/8] Collecting files by class...
  Natural Sounds: 47 files
  Anthropogenic: 35 files
  Vessels: 6000 files
  Marine Animals: 1000 files

[2/8] Performing FILE-LEVEL train/test split...
  Train files: 5666
  Test files: 1416

[3/8] Extracting training features with augmentation...
  Training segments: ~50000 (after augmentation)
  Feature dimension: 1019
  Class distribution: Counter({0: 12000, 1: 11000, 2: 15000, 3: 12000})

...

FINAL MODEL PERFORMANCE
Accuracy:          91.23%
Balanced Accuracy: 88.45%
F1-Score (Weighted): 0.9105
F1-Score (Macro):    0.8832
```

### Inference:
```
ADVANCED INFERENCE WITH TEST-TIME AUGMENTATION
[1/3] Loading model...
  Model: Ensemble (XGBoost + RF)
  Classes: ['Natural Sounds', 'Anthropogenic', 'Vessels', 'Marine Animals']
  TTA: Enabled
  Augmentations per segment: 5

[2/3] Collecting audio files...
  Found 60 audio files

[3/3] Running inference...
Processing: 100%|████████████| 60/60

Results saved to: predictions.json

Successful predictions: 60
Errors: 0

Prediction distribution:
  Vessels: 25
  Marine Animals: 20
  Natural Sounds: 10
  Anthropogenic: 5

Average confidence: 78.34%
```

## Citation

Based on best practices from:
- Domain adaptation for acoustic classification
- Robust audio feature extraction (librosa)
- Test-time augmentation for improved generalization
- Handling imbalanced datasets in real-world scenarios

## License

For AI Grand Challenge IIT Delhi - PS9

---

**Good luck with your hackathon! 🚀**
