import os
import numpy as np
import librosa
from pathlib import Path
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models

# ============================================================
# CONFIG
# ============================================================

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

EPOCHS = 35
BATCH_SIZE = 32
RANDOM_SEED = 42

SAVE_DIR = "saved_1dcnn_model"
os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================
# MEL SEGMENT EXTRACTION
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

            segments.append(mel_db)

        return segments

    except Exception as e:
        print("Error:", file_path, e)
        return []


# ============================================================
# COLLECT FILES & SPLIT BY FILE
# ============================================================

all_files, all_labels = [], []

print("\nCollecting dataset...")

for idx, cname in enumerate(TARGET_CLASSES):
    class_path = Path(DATA_DIR) / cname
    files = list(class_path.rglob("*.wav"))
    print(f"{cname}: {len(files)} files")

    all_files.extend(files)
    all_labels.extend([idx] * len(files))

all_files = np.array(all_files)
all_labels = np.array(all_labels)

train_files, test_files, train_labels, test_labels = train_test_split(
    all_files, all_labels,
    test_size=0.25,
    random_state=RANDOM_SEED,
    stratify=all_labels
)

print(f"\nTrain files: {len(train_files)}")
print(f"Test  files: {len(test_files)}")


# ============================================================
# EXTRACT MEL SEGMENTS
# ============================================================

def extract_dataset(file_list, label_list):
    X, y = [], []
    for fp, label in zip(file_list, label_list):
        segs = extract_mel_segments(str(fp))
        for m in segs:
            X.append(m)
            y.append(label)
    return np.array(X), np.array(y)


print("\nExtracting training segments...")
X_train_mel, y_train = extract_dataset(train_files, train_labels)
print("Train segments:", len(X_train_mel))

print("\nExtracting test segments...")
X_test_mel, y_test = extract_dataset(test_files, test_labels)
print("Test segments:", len(X_test_mel))


# ============================================================
# RESHAPE FOR 1D CNN
# mel shape: (128, T_frames)
# we treat frequency as channels ⇒ (T_frames, 128)
# ============================================================

def reshape_for_cnn(X):
    reshaped = []
    for mel in X:
        mel_t = mel.T   # shape: (time, freq)
        reshaped.append(mel_t)
    return np.array(reshaped)


X_train = reshape_for_cnn(X_train_mel)
X_test  = reshape_for_cnn(X_test_mel)

timesteps = X_train.shape[1]
features  = X_train.shape[2]

print("1D CNN input shape:", (timesteps, features))


# ============================================================
# SCALING (fit only on train)
# ============================================================

scaler = StandardScaler()

# scale per-feature across full dataset
X_train_flat = X_train.reshape((-1, features))
X_test_flat  = X_test.reshape((-1, features))

scaler.fit(X_train_flat)

X_train_scaled = scaler.transform(X_train_flat).reshape(X_train.shape)
X_test_scaled  = scaler.transform(X_test_flat).reshape(X_test.shape)


# ============================================================
# 1D CNN MODEL
# ============================================================

model = models.Sequential([
    layers.Input(shape=(timesteps, features)),

    layers.Conv1D(256, kernel_size=7, activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPool1D(pool_size=2),

    layers.Conv1D(128, kernel_size=5, activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPool1D(pool_size=2),

    layers.Conv1D(64, kernel_size=3, activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPool1D(pool_size=2),

    layers.Flatten(),

    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),

    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),

    layers.Dense(len(TARGET_CLASSES), activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.0005),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()


# ============================================================
# TRAIN MODEL
# ============================================================

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        patience=7, restore_best_weights=True, monitor='val_loss'
    ),
    tf.keras.callbacks.ModelCheckpoint(
        os.path.join(SAVE_DIR, "best_1dcnn.h5"),
        save_best_only=True,
        monitor='val_accuracy'
    )
]

history = model.fit(
    X_train_scaled, y_train,
    validation_split=0.15,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)


# ============================================================
# EVALUATE
# ============================================================

y_pred = np.argmax(model.predict(X_test_scaled), axis=1)

print("\n=========== 1D CNN RESULTS ===========")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=TARGET_CLASSES))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ============================================================
# SAVE EVERYTHING
# ============================================================

tf.keras.models.save_model(model, os.path.join(SAVE_DIR, "1dcnn_model.h5"))
joblib.dump(scaler, os.path.join(SAVE_DIR, "scaler.pkl"))

metadata = {
    "target_classes": TARGET_CLASSES,
    "sample_rate": SR,
    "segment_duration": SEGMENT_DURATION,
    "n_mels": N_MELS,
    "hop_length": HOP
}

with open(os.path.join(SAVE_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=4)

print("\nModel + scaler + metadata saved successfully!")
