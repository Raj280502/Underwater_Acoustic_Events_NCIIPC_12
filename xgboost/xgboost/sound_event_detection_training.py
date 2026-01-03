# ============================================================
# SOUND EVENT DETECTION (SED) - Training
# Detects WHEN sounds occur (start_time, end_time), not just WHAT
# ============================================================

import os
import numpy as np
import librosa
import scipy.signal as signal
from pathlib import Path
from tqdm import tqdm
import joblib
import json
import warnings
from collections import Counter
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, 
    classification_report, 
    confusion_matrix,
    balanced_accuracy_score,
    f1_score
)
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.utils.class_weight import compute_class_weight

try:
    from xgboost import XGBClassifier
    USE_XGB = True
except:
    USE_XGB = False
    print("XGBoost not available, using RandomForest only")

try:
    from imblearn.over_sampling import SMOTE
    USE_SMOTE = True
except:
    USE_SMOTE = False
    print("imbalanced-learn not available, skipping SMOTE")


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = r"E:\projectdpiit\raw_data (2)\raw_data"

# Map your classes to ground truth format
TARGET_CLASSES = [
    "Vessels",              # category_id: 1
    "Marine Animals",       # category_id: 2  
    "Natural Sounds",       # category_id: 3
    "Anthropogenic"         # category_id: 4 (other_anthropogenic)
]

CLASS_TO_ID = {
    "Vessels": 1,
    "Marine Animals": 2,
    "Natural Sounds": 3,
    "Anthropogenic": 4
}

# Window-based detection parameters
WINDOW_SIZE = 2.0       # 2-second sliding window
HOP_SIZE = 0.5          # 0.5-second hop (75% overlap for better temporal resolution)
SR = 22050
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048

# Activity detection threshold
ACTIVITY_THRESHOLD = 0.7  # Confidence threshold to consider as "active"

# Augmentation (less aggressive for temporal detection)
AUGMENTATION_FACTOR = {
    "Natural Sounds": 10,
    "Anthropogenic": 10,
    "Vessels": 1,
    "Marine Animals": 4
}

NOISE_SNR_RANGE = [10, 15, 20]


# ============================================================
# NOISE REDUCTION
# ============================================================

def estimate_noise_profile(y, sr, noise_duration=1.0):
    """Estimate noise from the first second"""
    noise_samples = int(noise_duration * sr)
    noise_segment = y[:min(noise_samples, len(y))]
    
    D_noise = librosa.stft(noise_segment, n_fft=N_FFT, hop_length=HOP_LENGTH)
    noise_profile = np.mean(np.abs(D_noise), axis=1, keepdims=True)
    
    return noise_profile


def adaptive_spectral_subtraction(y, sr, alpha=2.0, beta=0.1):
    """Advanced spectral subtraction"""
    noise_profile = estimate_noise_profile(y, sr)
    
    D = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    magnitude = np.abs(D)
    phase = np.angle(D)
    
    magnitude_cleaned = magnitude - alpha * noise_profile
    magnitude_cleaned = np.maximum(magnitude_cleaned, beta * magnitude)
    
    D_cleaned = magnitude_cleaned * np.exp(1j * phase)
    y_cleaned = librosa.istft(D_cleaned, hop_length=HOP_LENGTH)
    
    return y_cleaned


# ============================================================
# FEATURE EXTRACTION (Window-based)
# ============================================================

def extract_spectral_features(y, sr):
    """Extract robust spectral features from window"""
    features = []
    
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP_LENGTH)[0]
    features.extend([np.mean(centroid), np.std(centroid)])
    
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=HOP_LENGTH, n_bands=6)
    features.extend(np.mean(contrast, axis=1))
    features.extend(np.std(contrast, axis=1))
    
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=HOP_LENGTH)[0]
    features.extend([np.mean(rolloff), np.std(rolloff)])
    
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)[0]
    features.extend([np.mean(zcr), np.std(zcr)])
    
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=HOP_LENGTH)[0]
    features.extend([np.mean(bandwidth), np.std(bandwidth)])
    
    return np.array(features)


def extract_mfcc_features(y, sr, n_mfcc=20):
    """Extract MFCC features"""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=HOP_LENGTH)
    mfcc_delta = librosa.feature.delta(mfcc)
    
    features = []
    for feat in [mfcc, mfcc_delta]:
        features.extend(np.mean(feat, axis=1))
        features.extend(np.std(feat, axis=1))
    
    return np.array(features)


def extract_mel_features(y, sr):
    """Extract mel spectrogram features"""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH, fmax=sr//2, n_fft=N_FFT
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    features = []
    features.extend(np.mean(mel_db, axis=1))
    features.extend(np.std(mel_db, axis=1))
    
    return np.array(features)


def extract_energy_features(y):
    """Extract energy-based features for activity detection"""
    rms = np.sqrt(np.mean(y ** 2))
    peak = np.max(np.abs(y))
    energy = np.sum(y ** 2)
    
    return np.array([rms, peak, energy])


def extract_window_features(y, sr):
    """Extract all features from a time window"""
    features = []
    
    features.extend(extract_spectral_features(y, sr))
    features.extend(extract_mfcc_features(y, sr, n_mfcc=20))
    features.extend(extract_mel_features(y, sr))
    features.extend(extract_energy_features(y))
    
    return np.array(features)


# ============================================================
# AUGMENTATION
# ============================================================

def add_noise(y, noise_level_db):
    """Add noise for augmentation"""
    noise = np.random.randn(len(y))
    
    from scipy.signal import butter, lfilter
    b, a = butter(1, 0.1)
    noise = lfilter(b, a, noise)
    
    signal_power = np.mean(y ** 2)
    noise_power = np.mean(noise ** 2)
    
    if noise_power == 0:
        return y
    
    snr_linear = 10 ** (noise_level_db / 10)
    noise_scale = np.sqrt(signal_power / (noise_power * snr_linear))
    
    return y + noise_scale * noise


def augment_window(y, sr):
    """Light augmentation for window"""
    if np.random.random() < 0.3:
        # Add noise
        snr = np.random.choice(NOISE_SNR_RANGE)
        y = add_noise(y, snr)
    
    return y


# ============================================================
# WINDOW-BASED EXTRACTION
# ============================================================

def extract_windows_from_file(file_path, label, sr=SR, 
                               window_size=WINDOW_SIZE, hop_size=HOP_SIZE,
                               augment=False, n_augment=1):
    """
    Extract sliding windows from audio file
    Returns: list of (features, label) tuples
    """
    try:
        # Load audio
        y, _ = librosa.load(file_path, sr=sr, mono=True)
        
        # Denoise
        y_clean = adaptive_spectral_subtraction(y, sr, alpha=2.0, beta=0.1)
        
        # Calculate window parameters
        window_samples = int(window_size * sr)
        hop_samples = int(hop_size * sr)
        
        window_features = []
        
        # Sliding window
        for start in range(0, len(y_clean) - window_samples + 1, hop_samples):
            end = start + window_samples
            window = y_clean[start:end]
            
            # Extract features
            features = extract_window_features(window, sr)
            window_features.append(features)
            
            # Augmentation
            if augment and n_augment > 1:
                for _ in range(n_augment - 1):
                    window_aug = augment_window(window.copy(), sr)
                    features_aug = extract_window_features(window_aug, sr)
                    window_features.append(features_aug)
        
        return window_features
    
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return []


# ============================================================
# MAIN TRAINING
# ============================================================

def main():
    print("="*60)
    print("SOUND EVENT DETECTION - TRAINING")
    print("="*60)
    
    # Collect files
    print("\n[1/7] Collecting files...")
    all_files, all_labels = [], []
    
    for idx, cname in enumerate(TARGET_CLASSES):
        class_path = Path(DATA_DIR) / cname
        files = []
        
        # Recursively find all WAV files (handles subfolders)
        for ext in ['*.wav', '*.WAV']:
            files.extend(list(class_path.rglob(ext)))
        
        print(f"  {cname}: {len(files)} files")
        all_files.extend(files)
        all_labels.extend([idx] * len(files))
    
    all_files = np.array(all_files)
    all_labels = np.array(all_labels)
    
    # File-level split
    print("\n[2/7] File-level train/test split...")
    train_files, test_files, train_labels, test_labels = train_test_split(
        all_files, all_labels,
        test_size=0.2,
        random_state=42,
        stratify=all_labels
    )
    
    print(f"  Train files: {len(train_files)}")
    print(f"  Test files: {len(test_files)}")
    
    # Extract training windows
    print("\n[3/7] Extracting training windows...")
    X_train, y_train = [], []
    
    for fp, label in tqdm(zip(train_files, train_labels), total=len(train_files), desc="Training"):
        class_name = TARGET_CLASSES[label]
        aug_factor = AUGMENTATION_FACTOR.get(class_name, 1)
        
        windows = extract_windows_from_file(
            str(fp), label, sr=SR,
            window_size=WINDOW_SIZE, hop_size=HOP_SIZE,
            augment=True, n_augment=aug_factor
        )
        
        X_train.extend(windows)
        y_train.extend([label] * len(windows))
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    print(f"  Training windows: {len(X_train)}")
    print(f"  Feature dimension: {X_train.shape[1]}")
    print(f"  Class distribution: {Counter(y_train)}")
    
    # Extract test windows
    print("\n[4/7] Extracting test windows...")
    X_test, y_test = [], []
    
    for fp, label in tqdm(zip(test_files, test_labels), total=len(test_files), desc="Testing"):
        windows = extract_windows_from_file(
            str(fp), label, sr=SR,
            window_size=WINDOW_SIZE, hop_size=HOP_SIZE,
            augment=False, n_augment=1
        )
        
        X_test.extend(windows)
        y_test.extend([label] * len(windows))
    
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    
    print(f"  Test windows: {len(X_test)}")
    print(f"  Class distribution: {Counter(y_test)}")
    
    # SMOTE
    if USE_SMOTE and len(set(y_train)) > 1:
        print("\n[5/7] Applying SMOTE...")
        try:
            smote = SMOTE(random_state=42, k_neighbors=min(3, min(Counter(y_train).values())-1))
            X_train, y_train = smote.fit_resample(X_train, y_train)
            print(f"  After SMOTE: {len(X_train)} windows")
            print(f"  Class distribution: {Counter(y_train)}")
        except Exception as e:
            print(f"  SMOTE failed: {e}")
    else:
        print("\n[5/7] Skipping SMOTE")
    
    # Scaling
    print("\n[6/7] Scaling features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Train model
    print("\n[7/7] Training model...")
    
    # Class weights
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}
    print(f"  Class weights: {class_weight_dict}")
    
    # XGBoost
    if USE_XGB:
        sample_weights = np.array([class_weight_dict[y] for y in y_train])
        
        xgb_model = XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1
        )
        print("  Training XGBoost...")
        xgb_model.fit(X_train, y_train, sample_weight=sample_weights, verbose=False)
    
    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=400,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    print("  Training Random Forest...")
    rf_model.fit(X_train, y_train)
    
    # Ensemble
    if USE_XGB:
        ensemble = VotingClassifier(
            estimators=[('xgb', xgb_model), ('rf', rf_model)],
            voting='soft',
            n_jobs=-1
        )
        ensemble.fit(X_train, y_train)
        model = ensemble
        model_type = "Ensemble (XGBoost + RF)"
    else:
        model = rf_model
        model_type = "Random Forest"
    
    # Evaluate
    print("\n" + "="*60)
    print("EVALUATION")
    print("="*60)
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    print(f"\nAccuracy:          {acc*100:.2f}%")
    print(f"Balanced Accuracy: {balanced_acc*100:.2f}%")
    print(f"F1-Score (Weighted): {f1_weighted:.4f}")
    print(f"F1-Score (Macro):    {f1_macro:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=TARGET_CLASSES))
    
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Save model
    print("\n" + "="*60)
    print("SAVING MODEL")
    print("="*60)
    
    SAVE_DIR = "saved_model_sed"
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    joblib.dump(model, os.path.join(SAVE_DIR, "sed_classifier.pkl"))
    joblib.dump(scaler, os.path.join(SAVE_DIR, "scaler.pkl"))
    
    metadata = {
        "target_classes": TARGET_CLASSES,
        "class_to_id": CLASS_TO_ID,
        "window_size": WINDOW_SIZE,
        "hop_size": HOP_SIZE,
        "sample_rate": SR,
        "n_mels": N_MELS,
        "hop_length": HOP_LENGTH,
        "n_fft": N_FFT,
        "activity_threshold": ACTIVITY_THRESHOLD,
        "model_type": model_type,
        "feature_dimension": X_train.shape[1],
        "performance": {
            "accuracy": float(acc),
            "balanced_accuracy": float(balanced_acc),
            "f1_weighted": float(f1_weighted),
            "f1_macro": float(f1_macro)
        }
    }
    
    with open(os.path.join(SAVE_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=4)
    
    print(f"Model saved to: {SAVE_DIR}/")
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
