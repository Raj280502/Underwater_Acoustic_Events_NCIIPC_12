# ============================================================
# 4-Class Acoustic Classifier (NO TORCH, NO LEAKAGE)
# + High-Dimensional Separability Metrics (NO VISUALIZATIONS)
# ============================================================

import os
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    silhouette_score
)
from sklearn.decomposition import PCA

# ============================================================
# 1) Model Selection (LightGBM → CatBoost → MLP fallback)
# ============================================================

try:
    from lightgbm import LGBMClassifier
    model = LGBMClassifier(
        n_estimators=500,
        max_depth=10,
        learning_rate=0.05,
        num_leaves=127,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        n_jobs=-1,
        random_state=42,
        verbose=-1
    )
    MODEL_NAME = "LightGBM"

except ImportError:
    try:
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(
            iterations=500,
            depth=8,
            learning_rate=0.05,
            l2_leaf_reg=3,
            random_seed=42,
            verbose=False
        )
        MODEL_NAME = "CatBoost"

    except ImportError:
        from sklearn.neural_network import MLPClassifier
        model = MLPClassifier(
            hidden_layer_sizes=(512, 256, 128),
            activation='relu',
            solver='adam',
            alpha=0.001,
            batch_size=256,
            learning_rate='adaptive',
            max_iter=300,
            early_stopping=True,
            random_state=42
        )
        MODEL_NAME = "MLP"

print(f"\nUsing Model: {MODEL_NAME}")

# ============================================================
# 2) CONFIG
# ============================================================

DATA_DIR = r"D:\12thdataset\raw_data"   # <-- change to your dataset

TARGET_CLASSES = [
    "Natural Sounds",
    "Anthropogenic",
    "Vessels",
    "Marine Animals"
]

SEGMENT_DURATION = 5.0   # seconds
SR = 16000               # sample rate
N_MELS = 128
HOP = 512

# ============================================================
# 3) Mel-Spectrogram Extraction
# ============================================================

def extract_mel_segments(file_path, sr=SR, duration=SEGMENT_DURATION):
    """Split audio into fixed 5-sec segments → mel → log → flatten."""
    try:
        y, _ = librosa.load(file_path, sr=sr, mono=True)
        samples = int(duration * sr)

        segments = []

        for start in range(0, len(y), samples):
            end = start + samples
            if end > len(y):
                break

            seg = y[start:end]

            mel = librosa.feature.melspectrogram(
                y=seg,
                sr=sr,
                n_mels=N_MELS,
                hop_length=HOP,
                fmax=sr // 2
            )
            mel_db = librosa.power_to_db(mel, ref=np.max)

            segments.append(mel_db.flatten())

        return segments

    except Exception as e:
        print("Extraction Error:", file_path, e)
        return []

# ============================================================
# 4) File-Level Split (No Leakage!)
# ============================================================

print("\nCollecting dataset...")

all_files = []
all_labels = []

for idx, cname in enumerate(TARGET_CLASSES):
    class_path = Path(DATA_DIR) / cname
    files = list(class_path.rglob("*.wav")) + list(class_path.rglob("*.WAV"))

    print(f"  {cname}: {len(files)} files")

    all_files.extend(files)
    all_labels.extend([idx] * len(files))

all_files = np.array(all_files)
all_labels = np.array(all_labels)

print("\nSplitting into train/test (file-level)...")
train_files, test_files, train_labels, test_labels = train_test_split(
    all_files, all_labels,
    test_size=0.25,
    random_state=42,
    stratify=all_labels
)

print(f"Train files: {len(train_files)}")
print(f"Test files : {len(test_files)}")

# ============================================================
# 5) Extract Training Segments
# ============================================================

X_train = []
y_train = []

print("\nExtracting TRAIN segments...")
for fp, label in tqdm(zip(train_files, train_labels), total=len(train_files)):
    segs = extract_mel_segments(str(fp))
    X_train.extend(segs)
    y_train.extend([label] * len(segs))

X_train = np.array(X_train)
y_train = np.array(y_train)

print(f"Total train segments: {len(X_train)}")

# ============================================================
# 6) Extract Test Segments
# ============================================================

X_test = []
y_test = []

print("\nExtracting TEST segments...")
for fp, label in tqdm(zip(test_files, test_labels), total=len(test_files)):
    segs = extract_mel_segments(str(fp))
    X_test.extend(segs)
    y_test.extend([label] * len(segs))

X_test = np.array(X_test)
y_test = np.array(y_test)

print(f"Total test segments: {len(X_test)}")

# ============================================================
# 7) Scaling
# ============================================================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================================================
# 8) Train Classifier
# ============================================================

print(f"\nTraining {MODEL_NAME}...")
model.fit(X_train, y_train)

# ============================================================
# 9) Evaluate
# ============================================================

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n================ MAIN RESULTS (NO LEAKAGE) ================")
print("Accuracy:", round(acc * 100, 2), "%\n")
print(classification_report(y_test, y_pred, target_names=TARGET_CLASSES))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# ============================================================
# 10) High-Dimensional Metrics
# ============================================================

print("\n====================================================")
print("          HIGH-DIMENSIONAL SEPARABILITY METRICS")
print("====================================================")

# Silhouette
sil = silhouette_score(X_train, y_train)
print(f"\nSilhouette Score (N-D space): {sil:.4f}  (range: -1 to +1)")

# Centroid Distances
print("\nPairwise Class Distances (Euclidean):")
centroids = np.array([X_train[y_train == c].mean(axis=0) for c in range(len(TARGET_CLASSES))])

for i in range(len(TARGET_CLASSES)):
    for j in range(i + 1, len(TARGET_CLASSES)):
        dist = np.linalg.norm(centroids[i] - centroids[j])
        print(f"  {TARGET_CLASSES[i]} <-> {TARGET_CLASSES[j]} : {dist:.2f}")

# PCA Variance
print("\nPCA Explained Variance (Top 10 PCs):")
pca = PCA(n_components=10)
pca.fit(X_train)
exp = pca.explained_variance_ratio_

for i, v in enumerate(exp):
    print(f"  PC{i+1}: {v:.4f}")

print("\nTotal variance explained (top 10):", exp.sum())

# ============================================================
# 11) SAVE ARTIFACTS
# ============================================================

SAVE_DIR = r"D:\acoustic_classifier_output_v1"   # <<--- CHANGE THIS FOLDER
os.makedirs(SAVE_DIR, exist_ok=True)

# Save model
joblib.dump(model, os.path.join(SAVE_DIR, "classifier.pkl"))
# Save scaler
joblib.dump(scaler, os.path.join(SAVE_DIR, "scaler.pkl"))

# Save metadata
metadata = {
    "target_classes": TARGET_CLASSES,
    "segment_duration": SEGMENT_DURATION,
    "sample_rate": SR,
    "n_mels": N_MELS,
    "hop_length": HOP,
    "model_type": MODEL_NAME
}

with open(os.path.join(SAVE_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=4)

print("\nFiles saved successfully to:", SAVE_DIR)
print("==================== DONE ====================")
