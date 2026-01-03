# ============================================================
# PRODUCTION-GRADE UNDERWATER ACOUSTIC CLASSIFIER
# - Advanced noise reduction (spectral subtraction + Wiener)
# - Multi-scale robust feature extraction
# - Aggressive augmentation for class balance
# - Ensemble of multiple models
# - Domain-robust architecture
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

from sklearn.model_selection import train_test_split, StratifiedKFold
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

# Update this path to your dataset location
DATA_DIR = r"E:\projectdpiit\raw_data (2)\raw_data"

TARGET_CLASSES = [
    "Natural Sounds",
    "Anthropogenic",
    "Vessels",
    "Marine Animals"
]

# Audio processing parameters
SR = 22050  # Higher SR for better frequency resolution
SEGMENT_DURATION = 5.0
OVERLAP = 0.5  # 50% overlap for segments
N_MELS = 128
HOP = 512
N_FFT = 2048

# Augmentation parameters
AUGMENTATION_FACTOR = {
    "Natural Sounds": 20,      # 47 files -> ~940 augmented
    "Anthropogenic": 20,       # 35 files -> ~700 augmented
    "Vessels": 1,              # 6000 files -> minimal augmentation
    "Marine Animals": 6        # 1000 files -> ~6000 augmented
}

# Noise types for augmentation
NOISE_SNR_RANGE = [5, 10, 15, 20]  # dB


# ============================================================
# ADVANCED NOISE REDUCTION
# ============================================================

def estimate_noise_profile(y, sr, noise_duration=1.0):
    """
    Estimate noise from the first second (assumed to be ambient)
    """
    noise_samples = int(noise_duration * sr)
    noise_segment = y[:min(noise_samples, len(y))]
    
    # Compute STFT of noise
    D_noise = librosa.stft(noise_segment, n_fft=N_FFT, hop_length=HOP)
    noise_profile = np.mean(np.abs(D_noise), axis=1, keepdims=True)
    
    return noise_profile


def adaptive_spectral_subtraction(y, sr, alpha=2.0, beta=0.1):
    """
    Advanced spectral subtraction with over-subtraction
    alpha: over-subtraction factor
    beta: spectral floor to prevent musical noise
    """
    # Estimate noise from first portion
    noise_profile = estimate_noise_profile(y, sr)
    
    # STFT of signal
    D = librosa.stft(y, n_fft=N_FFT, hop_length=HOP)
    magnitude = np.abs(D)
    phase = np.angle(D)
    
    # Spectral subtraction
    magnitude_cleaned = magnitude - alpha * noise_profile
    
    # Apply spectral floor
    magnitude_cleaned = np.maximum(magnitude_cleaned, beta * magnitude)
    
    # Reconstruct
    D_cleaned = magnitude_cleaned * np.exp(1j * phase)
    y_cleaned = librosa.istft(D_cleaned, hop_length=HOP)
    
    return y_cleaned


def wiener_filter(y, sr):
    """
    Wiener filtering for noise reduction
    """
    # Estimate noise power from first second
    noise_samples = int(1.0 * sr)
    noise_segment = y[:min(noise_samples, len(y))]
    noise_power = np.var(noise_segment)
    
    # Apply Wiener filter
    signal_power = np.var(y)
    wiener_gain = max(0, 1 - (noise_power / signal_power))
    
    # Simple Wiener filtering in frequency domain
    D = librosa.stft(y, n_fft=N_FFT, hop_length=HOP)
    D_filtered = D * wiener_gain
    y_filtered = librosa.istft(D_filtered, hop_length=HOP)
    
    return y_filtered


def denoise_audio(y, sr, method='spectral'):
    """
    Apply noise reduction
    """
    if method == 'spectral':
        return adaptive_spectral_subtraction(y, sr, alpha=2.0, beta=0.1)
    elif method == 'wiener':
        return wiener_filter(y, sr)
    else:
        return y


# ============================================================
# AUDIO AUGMENTATION
# ============================================================

def add_noise(y, noise_level_db):
    """
    Add white/pink noise at specified SNR
    """
    noise = np.random.randn(len(y))
    
    # Make it pink noise (1/f spectrum)
    from scipy.signal import butter, lfilter
    b, a = butter(1, 0.1)
    noise = lfilter(b, a, noise)
    
    # Normalize noise
    signal_power = np.mean(y ** 2)
    noise_power = np.mean(noise ** 2)
    
    # Calculate noise scaling factor for desired SNR
    snr_linear = 10 ** (noise_level_db / 10)
    noise_scale = np.sqrt(signal_power / (noise_power * snr_linear))
    
    return y + noise_scale * noise


def time_stretch(y, rate):
    """
    Time stretching without changing pitch
    """
    return librosa.effects.time_stretch(y, rate=rate)


def pitch_shift(y, sr, n_steps):
    """
    Pitch shifting
    """
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)


def time_mask(y, mask_param=0.1):
    """
    Mask random time segments
    """
    mask_len = int(len(y) * mask_param * np.random.random())
    mask_start = np.random.randint(0, max(1, len(y) - mask_len))
    y_masked = y.copy()
    y_masked[mask_start:mask_start + mask_len] = 0
    return y_masked


def augment_audio(y, sr, aggressive=False):
    """
    Apply random augmentation
    """
    augmentations = []
    
    # Time stretching
    if np.random.random() < 0.3:
        rate = np.random.uniform(0.9, 1.1)
        augmentations.append(('time_stretch', rate))
    
    # Pitch shifting
    if np.random.random() < 0.3:
        n_steps = np.random.uniform(-2, 2)
        augmentations.append(('pitch_shift', n_steps))
    
    # Add noise
    if np.random.random() < 0.5:
        snr = np.random.choice(NOISE_SNR_RANGE)
        augmentations.append(('noise', snr))
    
    # Time masking
    if aggressive and np.random.random() < 0.3:
        augmentations.append(('time_mask', None))
    
    # Apply augmentations
    y_aug = y.copy()
    for aug_type, param in augmentations:
        try:
            if aug_type == 'time_stretch':
                y_aug = time_stretch(y_aug, param)
            elif aug_type == 'pitch_shift':
                y_aug = pitch_shift(y_aug, sr, param)
            elif aug_type == 'noise':
                y_aug = add_noise(y_aug, param)
            elif aug_type == 'time_mask':
                y_aug = time_mask(y_aug)
        except:
            continue
    
    return y_aug


# ============================================================
# ROBUST FEATURE EXTRACTION
# ============================================================

def extract_spectral_features(y, sr):
    """
    Extract robust spectral features
    """
    features = []
    
    # Spectral Centroid
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP)[0]
    features.extend([np.mean(centroid), np.std(centroid), np.median(centroid)])
    
    # Spectral Contrast (very robust to noise)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=HOP, n_bands=6)
    features.extend(np.mean(contrast, axis=1))
    features.extend(np.std(contrast, axis=1))
    
    # Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=HOP)[0]
    features.extend([np.mean(rolloff), np.std(rolloff)])
    
    # Zero Crossing Rate (noise-invariant)
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP)[0]
    features.extend([np.mean(zcr), np.std(zcr)])
    
    # Spectral Bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=HOP)[0]
    features.extend([np.mean(bandwidth), np.std(bandwidth)])
    
    return np.array(features)


def extract_mfcc_features(y, sr, n_mfcc=20):
    """
    Extract MFCC with delta and delta-delta
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=HOP)
    
    # Delta and delta-delta
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    
    # Statistical aggregation
    features = []
    for feat in [mfcc, mfcc_delta, mfcc_delta2]:
        features.extend(np.mean(feat, axis=1))
        features.extend(np.std(feat, axis=1))
        features.extend(np.max(feat, axis=1))
        features.extend(np.min(feat, axis=1))
    
    return np.array(features)


def extract_mel_features(y, sr):
    """
    Extract mel spectrogram features with statistics
    """
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, hop_length=HOP, fmax=sr//2, n_fft=N_FFT
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # Per-band statistics (reduces dimensionality while preserving info)
    features = []
    features.extend(np.mean(mel_db, axis=1))
    features.extend(np.std(mel_db, axis=1))
    features.extend(np.median(mel_db, axis=1))
    features.extend(np.max(mel_db, axis=1))
    features.extend(np.min(mel_db, axis=1))
    
    # Temporal statistics
    features.extend(np.mean(mel_db, axis=0)[:50])  # First 50 time steps
    
    return np.array(features)


def extract_chroma_features(y, sr):
    """
    Extract chromagram (harmonic content)
    """
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=HOP, n_fft=N_FFT)
    
    features = []
    features.extend(np.mean(chroma, axis=1))
    features.extend(np.std(chroma, axis=1))
    features.extend(np.max(chroma, axis=1))
    
    return np.array(features)


def extract_tonnetz_features(y, sr):
    """
    Extract tonal centroid features
    """
    try:
        tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
        features = []
        features.extend(np.mean(tonnetz, axis=1))
        features.extend(np.std(tonnetz, axis=1))
        return np.array(features)
    except:
        return np.zeros(12)  # Return zeros if extraction fails


def extract_frequency_band_features(y, sr):
    """
    Extract features from different frequency bands
    Ships: low frequency, Marine animals: mid-high frequency
    """
    features = []
    
    # Define frequency bands
    bands = [
        (0, 500),      # Very low (ships, large vessels)
        (500, 2000),   # Low-mid (ship machinery)
        (2000, 5000),  # Mid (some marine mammals)
        (5000, 11000)  # High (dolphins, echolocation)
    ]
    
    for low, high in bands:
        # Bandpass filter
        sos = signal.butter(4, [low, high], btype='band', fs=sr, output='sos')
        y_band = signal.sosfilt(sos, y)
        
        # Energy in band
        energy = np.sum(y_band ** 2)
        features.append(energy)
        
        # RMS in band
        rms = np.sqrt(np.mean(y_band ** 2))
        features.append(rms)
    
    return np.array(features)


def extract_all_features(y, sr):
    """
    Combine all robust features
    """
    features = []
    
    # Spectral features (robust to noise)
    features.extend(extract_spectral_features(y, sr))
    
    # MFCC with deltas
    features.extend(extract_mfcc_features(y, sr, n_mfcc=20))
    
    # Mel spectrogram statistics
    features.extend(extract_mel_features(y, sr))
    
    # Chroma
    features.extend(extract_chroma_features(y, sr))
    
    # Tonnetz
    features.extend(extract_tonnetz_features(y, sr))
    
    # Frequency band energy
    features.extend(extract_frequency_band_features(y, sr))
    
    return np.array(features)


# ============================================================
# SEGMENT EXTRACTION WITH AUGMENTATION
# ============================================================

def extract_segments_with_augmentation(file_path, label, sr=SR, duration=SEGMENT_DURATION,
                                       overlap=OVERLAP, augment=True, n_augment=1):
    """
    Extract overlapping segments with optional augmentation
    """
    try:
        # Load audio
        y, _ = librosa.load(file_path, sr=sr, mono=True)
        
        # Apply noise reduction
        y_clean = denoise_audio(y, sr, method='spectral')
        
        samples = int(duration * sr)
        step = int(samples * (1 - overlap))
        
        segments = []
        segment_features = []
        
        # Extract overlapping segments
        for start in range(0, len(y_clean) - samples + 1, step):
            end = start + samples
            seg = y_clean[start:end]
            
            # Extract features from original segment
            features = extract_all_features(seg, sr)
            segment_features.append(features)
            segments.append(seg)
        
        # Augmentation for minority classes
        if augment and n_augment > 1:
            class_name = TARGET_CLASSES[label]
            aug_factor = AUGMENTATION_FACTOR.get(class_name, 1)
            
            if aug_factor > 1:
                # Aggressive augmentation for minority classes
                aggressive = (class_name in ["Natural Sounds", "Anthropogenic"])
                
                for seg in segments[:]:  # Copy to avoid modifying during iteration
                    for _ in range(aug_factor - 1):
                        # Augment segment
                        seg_aug = augment_audio(seg, sr, aggressive=aggressive)
                        features_aug = extract_all_features(seg_aug, sr)
                        segment_features.append(features_aug)
        
        return segment_features
    
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return []


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():
    print("="*60)
    print("PRODUCTION-GRADE UNDERWATER ACOUSTIC CLASSIFIER")
    print("="*60)
    
    # ========== 1. COLLECT FILES ==========
    print("\n[1/8] Collecting files by class...")
    
    all_files, all_labels = [], []
    
    for idx, cname in enumerate(TARGET_CLASSES):
        class_path = Path(DATA_DIR) / cname
        files = list(class_path.rglob("*.wav")) + list(class_path.rglob("*.WAV"))
        print(f"  {cname}: {len(files)} files")
        all_files.extend(files)
        all_labels.extend([idx] * len(files))
    
    all_files = np.array(all_files)
    all_labels = np.array(all_labels)
    
    # ========== 2. FILE-LEVEL SPLIT ==========
    print("\n[2/8] Performing FILE-LEVEL train/test split...")
    train_files, test_files, train_labels, test_labels = train_test_split(
        all_files, all_labels,
        test_size=0.2,
        random_state=42,
        stratify=all_labels
    )
    
    print(f"  Train files: {len(train_files)}")
    print(f"  Test files: {len(test_files)}")
    
    # ========== 3. EXTRACT TRAINING FEATURES ==========
    print("\n[3/8] Extracting training features with augmentation...")
    X_train, y_train = [], []
    
    for fp, label in tqdm(zip(train_files, train_labels), total=len(train_files), desc="Training"):
        features = extract_segments_with_augmentation(
            str(fp), label, sr=SR, duration=SEGMENT_DURATION,
            overlap=OVERLAP, augment=True, n_augment=5
        )
        X_train.extend(features)
        y_train.extend([label] * len(features))
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    print(f"  Training segments: {len(X_train)}")
    print(f"  Feature dimension: {X_train.shape[1]}")
    print(f"  Class distribution: {Counter(y_train)}")
    
    # ========== 4. EXTRACT TEST FEATURES ==========
    print("\n[4/8] Extracting test features...")
    X_test, y_test = [], []
    
    for fp, label in tqdm(zip(test_files, test_labels), total=len(test_files), desc="Testing"):
        features = extract_segments_with_augmentation(
            str(fp), label, sr=SR, duration=SEGMENT_DURATION,
            overlap=OVERLAP, augment=False, n_augment=1
        )
        X_test.extend(features)
        y_test.extend([label] * len(features))
    
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    
    print(f"  Test segments: {len(X_test)}")
    print(f"  Class distribution: {Counter(y_test)}")
    
    # ========== 5. APPLY SMOTE (if available and needed) ==========
    if USE_SMOTE:
        print("\n[5/8] Applying SMOTE for additional balancing...")
        try:
            smote = SMOTE(random_state=42, k_neighbors=3)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            print(f"  After SMOTE: {len(X_train)} samples")
            print(f"  Class distribution: {Counter(y_train)}")
        except Exception as e:
            print(f"  SMOTE failed: {e}, continuing without it")
    else:
        print("\n[5/8] Skipping SMOTE (not installed)")
    
    # ========== 6. SCALING ==========
    print("\n[6/8] Scaling features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # ========== 7. TRAIN ENSEMBLE MODEL ==========
    print("\n[7/8] Training ensemble model...")
    
    # Compute class weights
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}
    print(f"  Class weights: {class_weight_dict}")
    
    # Model 1: XGBoost with class weights
    if USE_XGB:
        # Convert class weights to sample weights
        sample_weights = np.array([class_weight_dict[y] for y in y_train])
        
        xgb_model = XGBClassifier(
            n_estimators=600,
            max_depth=6,
            learning_rate=0.03,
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
    
    # Model 2: Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    print("  Training Random Forest...")
    rf_model.fit(X_train, y_train)
    
    # Create ensemble
    if USE_XGB:
        ensemble = VotingClassifier(
            estimators=[
                ('xgb', xgb_model),
                ('rf', rf_model)
            ],
            voting='soft',
            n_jobs=-1
        )
        # Fit ensemble (needed for voting)
        ensemble.fit(X_train, y_train)
        model = ensemble
        model_type = "Ensemble (XGBoost + RF)"
    else:
        model = rf_model
        model_type = "Random Forest"
    
    print(f"  Model type: {model_type}")
    
    # ========== 8. EVALUATION ==========
    print("\n[8/8] Evaluating model...")
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    print("\n" + "="*60)
    print("FINAL MODEL PERFORMANCE")
    print("="*60)
    print(f"Accuracy:          {acc*100:.2f}%")
    print(f"Balanced Accuracy: {balanced_acc*100:.2f}%")
    print(f"F1-Score (Weighted): {f1_weighted:.4f}")
    print(f"F1-Score (Macro):    {f1_macro:.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=TARGET_CLASSES))
    
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Per-class accuracy
    print("\nPer-Class Accuracy:")
    for i, cname in enumerate(TARGET_CLASSES):
        class_acc = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
        print(f"  {cname}: {class_acc*100:.2f}%")
    
    # ========== 9. SAVE MODEL ==========
    print("\n" + "="*60)
    print("SAVING MODEL")
    print("="*60)
    
    SAVE_DIR = "saved_model_advanced"
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # Save model
    model_path = os.path.join(SAVE_DIR, "ensemble_classifier.pkl")
    joblib.dump(model, model_path)
    print(f"Model saved: {model_path}")
    
    # Save scaler
    scaler_path = os.path.join(SAVE_DIR, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved: {scaler_path}")
    
    # Save metadata
    metadata = {
        "target_classes": TARGET_CLASSES,
        "segment_duration": SEGMENT_DURATION,
        "overlap": OVERLAP,
        "sample_rate": SR,
        "n_mels": N_MELS,
        "hop_length": HOP,
        "n_fft": N_FFT,
        "model_type": model_type,
        "feature_dimension": X_train.shape[1],
        "augmentation_factors": AUGMENTATION_FACTOR,
        "class_weights": class_weight_dict,
        "performance": {
            "accuracy": float(acc),
            "balanced_accuracy": float(balanced_acc),
            "f1_weighted": float(f1_weighted),
            "f1_macro": float(f1_macro)
        }
    }
    
    metadata_path = os.path.join(SAVE_DIR, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Metadata saved: {metadata_path}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
