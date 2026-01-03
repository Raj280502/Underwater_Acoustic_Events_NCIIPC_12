import os
import json
import librosa
import numpy as np
from tqdm import tqdm
import joblib
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd

# ============================================================
# CONFIG (MATCH TRAINING EXACTLY)
# ============================================================

TEST_DIR = r"D:\dpiitstart\2025_09_12_PS_12"
GT_JSON  = r"D:\dpiitstart\gt_annotations.json"

MODEL_DIR   = "saved_1dcnn_model"
MODEL_PATH  = os.path.join(MODEL_DIR, "1dcnn_model.h5")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
META_PATH   = os.path.join(MODEL_DIR, "metadata.json")

print("\nLoading model + scaler + metadata...")

model  = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(META_PATH, "r") as f:
    meta = json.load(f)

TARGET_CLASSES   = meta["target_classes"]
SR               = meta["sample_rate"]
SEGMENT_DURATION = meta["segment_duration"]
N_MELS           = meta["n_mels"]
HOP              = meta["hop_length"]

SEG_SAMPLES = int(SEGMENT_DURATION * SR)

print("\nLoaded 1D CNN with classes:", TARGET_CLASSES)


# ============================================================
# MEL EXTRACTOR (same as training)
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
    return mel_db   # shape = (128, T)


# ============================================================
# LOAD COCO JSON ANNOTATIONS
# ============================================================

print("\nLoading JSON annotations...")

with open(GT_JSON, "r") as f:
    gt_data = json.load(f)

audioid_to_name = {
    a["id"]: a["file_name"] + ".wav"
    for a in gt_data["audios"]
}

annotations = {}

for ann in gt_data["annotations"]:
    fname = audioid_to_name.get(ann["audio_id"])
    if not fname:
        continue

    if fname not in annotations:
        annotations[fname] = []

    annotations[fname].append({
        "start": ann["start_time"],
        "end": ann["end_time"],
        "category": ann["category_id"] - 1   # convert to 0-based class ID
    })

print("Labeled files:", len(annotations))


# ============================================================
# PROCESS TEST FILES
# ============================================================

y_true, y_pred = [], []
rows = []

print("\nProcessing audio files...\n")

for fname, segs in tqdm(annotations.items()):

    full_path = os.path.join(TEST_DIR, fname)
    if not os.path.exists(full_path):
        print("Missing:", full_path)
        continue

    audio, _ = librosa.load(full_path, sr=SR, mono=True)

    for seg in segs:

        # Extract region
        start_samp = int(seg["start"] * SR)
        end_samp   = int(seg["end"]   * SR)

        if end_samp > len(audio):
            end_samp = len(audio)

        region = audio[start_samp:end_samp]

        # Skip if too short
        if len(region) < SEG_SAMPLES:
            continue

        # Center crop 5 seconds
        mid = len(region) // 2
        half = SEG_SAMPLES // 2

        start_c = max(0, mid - half)
        end_c   = start_c + SEG_SAMPLES

        clip = region[start_c:end_c]

        # MEL extraction
        mel = mel_from_clip(clip)
        mel_t = mel.T   # shape = (T, 128) for 1D CNN

        # Scale
        mel_flat = mel_t.reshape(-1, mel_t.shape[1])
        mel_scaled = scaler.transform(mel_flat).reshape(mel_t.shape)

        # Predict
        mel_input = np.expand_dims(mel_scaled, axis=0)  # add batch
        pred = np.argmax(model.predict(mel_input, verbose=0), axis=1)[0]

        gt = seg["category"]

        y_true.append(gt)
        y_pred.append(pred)

        rows.append({
            "file": fname,
            "start": seg["start"],
            "end": seg["end"],
            "gt": TARGET_CLASSES[gt],
            "predicted": TARGET_CLASSES[pred]
        })


# ============================================================
# METRICS OUTPUT
# ============================================================

print("\n===================================================")
print("                SEGMENT-LEVEL RESULTS")
print("===================================================\n")

accuracy = accuracy_score(y_true, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%\n")

print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=TARGET_CLASSES))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_true, y_pred)
print(pd.DataFrame(cm, index=TARGET_CLASSES, columns=TARGET_CLASSES))


# ============================================================
# SAVE CSV RESULTS
# ============================================================

df = pd.DataFrame(rows)
df.to_csv("1dcnn_test_results.csv", index=False)

print("\nSaved: 1dcnn_test_results.csv")
print("\nDone!")
