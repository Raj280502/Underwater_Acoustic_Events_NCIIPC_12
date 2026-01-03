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

from sklearn.svm import LinearSVC
from sklearn.decomposition import PCA

try:
    from xgboost import XGBClassifier
    USE_XGB = True
except:
    from sklearn.ensemble import RandomForestClassifier
    USE_XGB = False


# ---------------- CONFIG ----------------
DATA_DIR = r"D:\12thdataset\raw_data"

TARGET_CLASSES = [
    "Natural Sounds",
    "Anthropogenic",
    "Vessels",
    "Marine Animals"
]

SEGMENT_DURATION = 5.0
SR = 16000
N_MELS = 128
HOP = 512


# ============================================================
# 1) Mel Extraction
# ============================================================

def extract_mel_segments(file_path, sr=SR, duration=SEGMENT_DURATION):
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
                y=seg, sr=sr, n_mels=N_MELS, hop_length=HOP, fmax=sr//2
            )
            mel_db = librosa.power_to_db(mel, ref=np.max)
            segments.append(mel_db.flatten())

        return segments

    except Exception as e:
        print("Error:", file_path, e)
        return []


# ============================================================
# 2) FILE-LEVEL TRAIN/TEST SPLIT (NO LEAKAGE)
# ============================================================

print("\nCollecting files by class...")

all_files, all_labels = [], []

for idx, cname in enumerate(TARGET_CLASSES):
    class_path = Path(DATA_DIR) / cname
    files = list(class_path.rglob("*.wav")) + list(class_path.rglob("*.WAV"))
    print(f"{cname}: {len(files)} files")
    all_files.extend(files)
    all_labels.extend([idx] * len(files))

all_files = np.array(all_files)
all_labels = np.array(all_labels)

print("\nPerforming FILE-LEVEL train/test split...")
train_files, test_files, train_labels, test_labels = train_test_split(
    all_files, all_labels,
    test_size=0.25,
    random_state=42,
    stratify=all_labels
)

print(f"Train files: {len(train_files)}")
print(f"Test  files: {len(test_files)}")


# ============================================================
# 3) Extract TRAIN segments
# ============================================================

X_train, y_train = [], []

print("\nExtracting training segments...")
for fp, label in tqdm(zip(train_files, train_labels), total=len(train_files)):
    segs = extract_mel_segments(str(fp))
    X_train.extend(segs)
    y_train.extend([label] * len(segs))

X_train = np.array(X_train)
y_train = np.array(y_train)

print(f"Training segments: {len(X_train)}")


# ============================================================
# 4) Extract TEST segments
# ============================================================

X_test, y_test = [], []

print("\nExtracting test segments...")
for fp, label in tqdm(zip(test_files, test_labels), total=len(test_files)):
    segs = extract_mel_segments(str(fp))
    X_test.extend(segs)
    y_test.extend([label] * len(segs))

X_test = np.array(X_test)
y_test = np.array(y_test)

print(f"Test segments: {len(X_test)}")


# ============================================================
# 5) Scaling
# ============================================================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ============================================================
# 6) Train Main Classifier
# ============================================================

if USE_XGB:
    model = XGBClassifier(
        n_estimators=450,
        max_depth=8,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="mlogloss",
        num_class=len(TARGET_CLASSES),
        tree_method="hist"
    )
else:
    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        n_jobs=-1
    )

print("\nTraining model...")
model.fit(X_train, y_train)


# ============================================================
# 7) Evaluate Final Classifier
# ============================================================

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n================ MAIN MODEL RESULTS (NO LEAKAGE) ================")
print("Accuracy:", round(acc * 100, 2), "%\n")
print(classification_report(y_test, y_pred, target_names=TARGET_CLASSES))

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)


# ============================================================
# 8) High-Dimensional Metrics (NO VISUALIZATION)
# ============================================================

print("\n====================================================")
print("          HIGH-DIMENSIONAL SEPARABILITY METRICS")
print("====================================================")

# ------------------------------------------------------------
# A) Silhouette Score (how well clusters separate in N-D)
# ------------------------------------------------------------
sil = silhouette_score(X_train, y_train)
print(f"\nSilhouette Score (N-D space): {sil:.4f}  (range: -1 to +1)")

# ------------------------------------------------------------
# B) Pairwise Class Centroid Distances
# ------------------------------------------------------------
print("\nPairwise Class Distances (centroid Euclidean distance):")

centroids = []
for cls in range(len(TARGET_CLASSES)):
    centroids.append(X_train[y_train == cls].mean(axis=0))
centroids = np.array(centroids)

for i in range(len(TARGET_CLASSES)):
    for j in range(i + 1, len(TARGET_CLASSES)):
        dist = np.linalg.norm(centroids[i] - centroids[j])
        print(f"  {TARGET_CLASSES[i]}  <->  {TARGET_CLASSES[j]} :  {dist:.2f}")



# ------------------------------------------------------------
# D) PCA Explained Variance
# ------------------------------------------------------------
print("\nPCA Explained Variance (first 10 components):")

pca = PCA(n_components=10)
pca.fit(X_train)
exp = pca.explained_variance_ratio_

for i, v in enumerate(exp):
    print(f"  PC{i+1}: {v:.4f}")

print("\nTOTAL variance explained by first 10 components:", exp.sum())


print("\n==================== DONE ====================")
print("Metrics computed successfully. No visualizations included.")

SAVE_DIR = "saved_model"
os.makedirs(SAVE_DIR, exist_ok=True)

# ------------------------------
# 1. Save Model
# ------------------------------
model_path = os.path.join(SAVE_DIR, "classifier.pkl")
joblib.dump(model, model_path)
print(f"Model saved to {model_path}")

# ------------------------------
# 2. Save Scaler
# ------------------------------
scaler_path = os.path.join(SAVE_DIR, "scaler.pkl")
joblib.dump(scaler, scaler_path)
print(f"Scaler saved to {scaler_path}")

# ------------------------------
# 3. Save Metadata
# ------------------------------
metadata = {
    "target_classes": TARGET_CLASSES,
    "segment_duration": SEGMENT_DURATION,
    "sample_rate": SR,
    "n_mels": N_MELS,
    "hop_length": HOP,
    "model_type": "XGBClassifier" if USE_XGB else "RandomForest"
}

metadata_path = os.path.join(SAVE_DIR, "metadata.json")
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=4)

print(f"Metadata saved to {metadata_path}")

print("\nAll model files saved successfully!")