import os
import json
import librosa
import numpy as np
from tqdm import tqdm
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ============================================================
# CONFIG (MATCH TRAINING)
# ============================================================

TEST_DIR = r"D:\dpiitstart\2025_09_12_PS_12"
GT_JSON  = r"D:\dpiitstart\gt_annotations.json"

MODEL_DIR    = "saved_model"
MODEL_PATH   = os.path.join(MODEL_DIR, "classifier.pkl")
SCALER_PATH  = os.path.join(MODEL_DIR, "scaler.pkl")
META_PATH    = os.path.join(MODEL_DIR, "metadata.json")

# ============================================================
# LOAD MODEL + METADATA
# ============================================================

print("Loading model, scaler and metadata...\n")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(META_PATH, "r") as f:
    meta = json.load(f)

TARGET_CLASSES    = meta["target_classes"]
SEGMENT_DURATION  = meta["segment_duration"]
SR                = meta["sample_rate"]
N_MELS            = meta["n_mels"]
HOP               = meta["hop_length"]

SEG_SAMPLES = int(SEGMENT_DURATION * SR)

print("Classes:", TARGET_CLASSES)


# ============================================================
# MEL FEATURE EXTRACTOR
# ============================================================

def mel_from_clip(clip):
    mel = librosa.feature.melspectrogram(
        y=clip,
        sr=SR,
        n_mels=N_MELS,
        hop_length=HOP,
        fmax=SR // 2
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.flatten()


# ============================================================
# LOAD JSON ANNOTATIONS
# ============================================================

print("\nLoading JSON annotations...")

with open(GT_JSON, "r") as f:
    gt_data = json.load(f)

audioid_to_name = {
    a["id"]: a["file_name"] + ".wav"
    for a in gt_data["audios"]
}

# file → list of segments
annotations = {}

for ann in gt_data["annotations"]:
    fname = audioid_to_name.get(ann["audio_id"])
    if not fname:
        continue

    if fname not in annotations:
        annotations[fname] = []

    annotations[fname].append({
        "start":    ann["start_time"],
        "end":      ann["end_time"],
        "category": ann["category_id"] - 1   # convert to 0-based index
    })

print("Found labeled segments for", len(annotations), "files.")


# ============================================================
# PROCESS TEST FILES (CENTER-CROP TO EXACT 5 SECONDS)
# ============================================================

y_true = []
y_pred = []

print("\nProcessing test files...\n")

for fname, segs in tqdm(annotations.items()):

    full_path = os.path.join(TEST_DIR, fname)
    if not os.path.exists(full_path):
        print("Missing file:", full_path)
        continue

    audio, _ = librosa.load(full_path, sr=SR, mono=True)

    for seg in segs:

        start_samp = int(seg["start"] * SR)
        end_samp   = int(seg["end"]   * SR)

        if end_samp > len(audio):
            end_samp = len(audio)

        region = audio[start_samp:end_samp]

        # Skip too short (<5s)
        if len(region) < SEG_SAMPLES:
            continue

        # Center-crop to EXACT 5 seconds
        mid = len(region) // 2
        half = SEG_SAMPLES // 2
        start_c = max(0, mid - half)
        end_c   = start_c + SEG_SAMPLES

        clip = region[start_c:end_c]

        # Extract MEL
        mel_flat = mel_from_clip(clip)

        # Scale using training stats
        mel_scaled = scaler.transform([mel_flat])[0]

        # Predict
        pred = model.predict([mel_scaled])[0]

        y_true.append(seg["category"])
        y_pred.append(pred)


# ============================================================
# EVALUATION METRICS
# ============================================================

print("\n===================================================")
print("               FINAL TEST RESULTS (5s SEGMENTS)")
print("===================================================\n")

acc = accuracy_score(y_true, y_pred)
print(f"Segment-Level Accuracy: {acc * 100:.2f}%\n")

print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=TARGET_CLASSES))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nDone.")
