import os
import json
import librosa
import numpy as np
import joblib
from collections import defaultdict
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import pandas as pd
from tqdm import tqdm

# ======================================================================
# CONFIG
# ======================================================================
TEST_DIR = r"D:\dpiitstart\2025_09_12_PS_12"
MODEL_DIR = r"D:\acoustic_classifier_output_v1"
GT_JSON  = r"D:\dpiitstart\gt_annotations.json"

# -----------------------------
# Load metadata
# -----------------------------
with open(os.path.join(MODEL_DIR, "metadata.json"), "r") as f:
    metadata = json.load(f)

TARGET_CLASSES = metadata["target_classes"]
SEG_DUR       = metadata["segment_duration"]
SR            = metadata["sample_rate"]
N_MELS        = metadata["n_mels"]
HOP           = metadata["hop_length"]

SEG_SAMPLES = int(SEG_DUR * SR)

# ======================================================================
# LOAD MODEL + SCALER
# ======================================================================
model  = joblib.load(os.path.join(MODEL_DIR, "classifier.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))

print("Model Loaded:", type(model).__name__)
print("Using PCA: False (training did not use PCA)")

# ======================================================================
# MATCH TRAINING mel extraction
# ======================================================================

def extract_mel_segments_test(file_path):
    """ EXACT MATCH with training extract_mel_segments() """
    try:
        y, _ = librosa.load(file_path, sr=SR, mono=True)
        samples = int(SEG_DUR * SR)

        segments = []
        for start in range(0, len(y), samples):
            end = start + samples
            if end > len(y):
                break

            seg = y[start:end]

            mel = librosa.feature.melspectrogram(
                y=seg, sr=SR, n_mels=N_MELS, hop_length=HOP, fmax=SR//2
            )
            mel_db = librosa.power_to_db(mel, ref=np.max)

            segments.append(mel_db.flatten())

        return np.array(segments)

    except Exception as e:
        print("Error:", file_path, e)
        return np.array([])

# ======================================================================
# OPTIONAL: Simple Majority Vote
# ======================================================================

def majority_vote(preds):
    """Simple majority vote across segments"""
    vals, counts = np.unique(preds, return_counts=True)
    return vals[np.argmax(counts)]

# ======================================================================
# LOAD GROUND TRUTH JSON
# ======================================================================

with open(GT_JSON, "r") as f:
    gt_data = json.load(f)

id_to_file = {a["id"]: a["file_name"] + ".wav" for a in gt_data["audios"]}

file_to_cat_ids = defaultdict(list)
for ann in gt_data["annotations"]:
    fname = id_to_file.get(ann["audio_id"])
    if fname:
        file_to_cat_ids[fname].append(ann["category_id"])

GT_MAP = {
    1: "Vessels",
    2: "Marine Animals",
    3: "Natural Sounds",
    4: "Anthropogenic"
}

GT_LABELS = {}
for fname, cat_ids in file_to_cat_ids.items():
    most = max(set(cat_ids), key=cat_ids.count)
    GT_LABELS[fname] = GT_MAP[most]

# ======================================================================
# PROCESS TEST FOLDER
# ======================================================================

results = []
y_true, y_pred = [], []

test_files = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith(".wav")])

for fname in tqdm(test_files):
    path = os.path.join(TEST_DIR, fname)

    segments = extract_mel_segments_test(path)  # MATCH training

    if len(segments) == 0:
        continue

    # scale
    X = scaler.transform(segments)

    # predict
    seg_preds = model.predict(X)
    final_idx = majority_vote(seg_preds)
    final_class = TARGET_CLASSES[final_idx]

    gt = GT_LABELS.get(fname)

    results.append({
        "file": fname,
        "predicted": final_class,
        "gt": gt,
        "segments": len(X)
    })

    if gt is not None:
        y_true.append(gt)
        y_pred.append(final_class)

# ======================================================================
# METRICS
# ======================================================================

print("\n=== FINAL METRICS ===")

if len(y_true):
    print("\nAccuracy:", accuracy_score(y_true, y_pred)*100)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
    print("\nConfusion Matrix:")
    print(pd.DataFrame(
        confusion_matrix(y_true, y_pred),
        index=sorted(set(y_true)),
        columns=sorted(set(y_pred))
    ))

# ======================================================================
# SAVE CSV
# ======================================================================

pd.DataFrame(results).to_csv("lgbm_folder_inference_results.csv", index=False)
print("\nSaved: lgbm_folder_inference_results.csv")
