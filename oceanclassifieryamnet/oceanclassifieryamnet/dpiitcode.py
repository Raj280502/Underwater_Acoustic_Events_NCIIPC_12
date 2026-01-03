import os
import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
import random

# -----------------------
# IMPROVED SETTINGS
# -----------------------
DATA_DIR = r"D:\12thdataset\raw_data"
YAMNET_HUB = "https://tfhub.dev/google/yamnet/1"
OUT_MODEL = "oceanclassifier_improved.h5"
OUT_CLASSES = "oceanclassifier_improved.txt"
EPOCHS = 30
BATCH_SIZE = 32
RANDOM_SEED = 42

# Segmentation settings
SEGMENT_DURATION = 5.0
OVERLAP_DURATION = 2.5  # 2.5 seconds overlap
UNSEEN_TEST_RATIO = 0.12
DATA_AUGMENTATION = True

# AGGRESSIVE BALANCING: Make all classes equal in training
USE_STRICT_BALANCE = True  # Force exact same number of samples per class

# Enhanced augmentation for minority classes
AUGMENTATION_TYPES = ['noise', 'pitch', 'time_stretch', 'speed']

# -----------------------

print("Loading YAMNet model...")
yamnet_model = hub.load(YAMNET_HUB)

def add_noise_to_audio(audio, noise_factor=0.005):
    """Add gaussian noise to audio signal."""
    noise = np.random.normal(0, noise_factor, audio.shape)
    return audio + noise

def pitch_shift_audio(audio, sr=16000, n_steps=None):
    """Pitch shift audio by random semitones."""
    if n_steps is None:
        n_steps = np.random.uniform(-2, 2)  # Random pitch shift between -2 and +2 semitones
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)

def time_stretch_audio(audio, rate=None):
    """Time stretch audio."""
    if rate is None:
        rate = np.random.uniform(0.9, 1.1)  # Random rate between 0.9x and 1.1x
    return librosa.effects.time_stretch(audio, rate=rate)

def change_speed_audio(audio, speed_factor=None):
    """Change speed of audio."""
    if speed_factor is None:
        speed_factor = np.random.uniform(0.95, 1.05)
    indices = np.round(np.arange(0, len(audio), speed_factor)).astype(int)
    indices = indices[indices < len(audio)]
    return audio[indices]

def augment_audio(audio, aug_type='noise', sr=16000):
    """Apply various augmentation techniques to audio."""
    if aug_type == 'noise':
        return add_noise_to_audio(audio, noise_factor=0.005)
    elif aug_type == 'pitch':
        return pitch_shift_audio(audio, sr=sr, n_steps=np.random.uniform(-1.5, 1.5))
    elif aug_type == 'time_stretch':
        return time_stretch_audio(audio, rate=np.random.uniform(0.92, 1.08))
    elif aug_type == 'speed':
        return change_speed_audio(audio, speed_factor=np.random.uniform(0.95, 1.05))
    else:
        return audio

def extract_overlapping_segments(file_path, segment_duration=5.0, overlap_duration=2.5, sr=16000):
    """Extract overlapping segments from audio file."""
    try:
        audio, _ = librosa.load(file_path, sr=sr, mono=True)
        if audio.size == 0:
            return []
        
        segment_samples = int(segment_duration * sr)
        hop_samples = int((segment_duration - overlap_duration) * sr)  # Hop size for overlapping
        
        segments = []
        
        # Extract overlapping segments
        for start in range(0, len(audio) - segment_samples + 1, hop_samples):
            segment = audio[start:start + segment_samples]
            
            # Normalize audio
            if np.max(np.abs(segment)) > 0:
                segment = segment / np.max(np.abs(segment))
            
            segments.append(segment)
        
        return segments
    except Exception as e:
        print(f"⚠️ Error processing {file_path}: {e}")
        return []

def audio_to_embedding(audio_segment, sr=16000):
    """Convert audio segment to YAMNet embedding."""
    try:
        waveform = tf.convert_to_tensor(audio_segment, dtype=tf.float32)
        scores, embeddings, spectrogram = yamnet_model(waveform)
        mean_emb = tf.reduce_mean(embeddings, axis=0).numpy()
        
        # Validate embedding
        if np.isfinite(mean_emb).all():
            return mean_emb
        else:
            return None
    except Exception as e:
        print(f"⚠️ Error creating embedding: {e}")
        return None

def collect_all_files_by_category(data_dir):
    """Collect all .wav files for each category."""
    categories = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    categories.sort()
    
    files_by_category = {}
    
    print(f"Found classes: {categories}\n")
    for category in categories:
        category_path = os.path.join(data_dir, category)
        
        wav_files = []
        for root, _, files in os.walk(category_path):
            for fname in files:
                if fname.lower().endswith(".wav"):
                    wav_files.append(os.path.join(root, fname))
        
        random.seed(RANDOM_SEED)
        random.shuffle(wav_files)
        
        files_by_category[category] = wav_files
        print(f"📂 {category}: {len(wav_files)} files found")
    
    return files_by_category, categories

def split_files_train_unseen(files, unseen_ratio=0.12):
    """Split files into training and unseen test sets."""
    n_unseen = max(1, int(len(files) * unseen_ratio))
    unseen_files = files[:n_unseen]
    train_files = files[n_unseen:]
    return train_files, unseen_files

def build_strictly_balanced_dataset(data_dir, segment_duration=5.0, overlap_duration=2.5, unseen_ratio=0.12):
    """
    Build a STRICTLY BALANCED dataset with overlapping segments and audio augmentation.
    """
    files_by_category, class_names = collect_all_files_by_category(data_dir)
    
    # Step 1: Split files
    print("\n" + "="*70)
    print("STEP 1: Splitting files into TRAIN and UNSEEN TEST sets")
    print("="*70)
    
    train_files_by_category = {}
    unseen_files_by_category = {}
    
    for category, files in files_by_category.items():
        train_files, unseen_files = split_files_train_unseen(files, unseen_ratio)
        train_files_by_category[category] = train_files
        unseen_files_by_category[category] = unseen_files
        print(f"{category}: {len(train_files)} train files, {len(unseen_files)} test files")
    
    # Step 2: Extract overlapping segments from training files
    print("\n" + "="*70)
    print(f"STEP 2: Extracting OVERLAPPING segments (overlap={overlap_duration}s)")
    print("="*70)
    
    train_audio_segments_by_category = {}
    
    for category, files in train_files_by_category.items():
        print(f"\n📂 Processing {category} training files...")
        all_audio_segments = []
        
        for i, file_path in enumerate(files):
            audio_segments = extract_overlapping_segments(
                file_path, 
                segment_duration=segment_duration, 
                overlap_duration=overlap_duration
            )
            all_audio_segments.extend(audio_segments)
            
            if (i + 1) % 50 == 0:
                print(f"  Processed {i+1}/{len(files)} files, {len(all_audio_segments)} segments")
        
        train_audio_segments_by_category[category] = all_audio_segments
        print(f"✅ {category}: {len(all_audio_segments)} total audio segments")
    
    # Step 3: STRICT BALANCING with AUDIO augmentation
    print("\n" + "="*70)
    print("STEP 3: STRICT CLASS BALANCING with AUDIO AUGMENTATION")
    print("="*70)
    
    segment_counts = {cat: len(segs) for cat, segs in train_audio_segments_by_category.items()}
    print(f"\nOriginal segment counts:")
    for cat, count in segment_counts.items():
        print(f"  {cat}: {count} segments")
    
    # Find the maximum segments
    max_segments = max(segment_counts.values())
    target_segments_per_class = max_segments
    
    print(f"\n🎯 Target segments per class: {target_segments_per_class}")
    print(f"Strategy: Balance all classes to {target_segments_per_class} segments\n")
    
    X_train_list = []
    y_train_list = []
    
    for label, category in enumerate(class_names):
        audio_segments = train_audio_segments_by_category[category]
        available = len(audio_segments)
        
        print(f"Processing {category}:")
        print(f"  Available: {available} segments")
        print(f"  Target: {target_segments_per_class} segments")
        
        if available >= target_segments_per_class:
            # Sample down if too many
            random.seed(RANDOM_SEED + label)
            selected_audio = random.sample(audio_segments, target_segments_per_class)
            print(f"  ✓ Sampled down to {len(selected_audio)}")
        else:
            # Augment up if too few - AUGMENT AUDIO, NOT EMBEDDINGS
            selected_audio = list(audio_segments)  # Start with originals
            needed = target_segments_per_class - available
            
            print(f"  ⚠️ Need {needed} more segments - using AUDIO augmentation")
            
            random.seed(RANDOM_SEED + label)
            for i in range(needed):
                # Randomly select an audio segment to augment
                base_audio = random.choice(audio_segments)
                aug_type = random.choice(AUGMENTATION_TYPES)
                
                # AUGMENT THE AUDIO ITSELF
                augmented_audio = augment_audio(base_audio.copy(), aug_type, sr=16000)
                
                # Ensure proper length
                if len(augmented_audio) > len(base_audio):
                    augmented_audio = augmented_audio[:len(base_audio)]
                elif len(augmented_audio) < len(base_audio):
                    augmented_audio = np.pad(augmented_audio, (0, len(base_audio) - len(augmented_audio)))
                
                selected_audio.append(augmented_audio)
            
            print(f"  ✓ Augmented to {len(selected_audio)} audio segments")
        
        # Now convert all audio segments to embeddings
        print(f"  🔄 Converting {len(selected_audio)} audio segments to embeddings...")
        embeddings = []
        for audio_seg in selected_audio:
            emb = audio_to_embedding(audio_seg)
            if emb is not None:
                embeddings.append(emb)
        
        X_train_list.extend(embeddings)
        y_train_list.extend([label] * len(embeddings))
        print(f"  ✅ Final: {len(embeddings)} embeddings created\n")
    
    # Step 4: Extract unseen test segments (NO OVERLAP, NO AUGMENTATION)
    print("="*70)
    print("STEP 4: Extracting UNSEEN TEST segments (NO OVERLAP)")
    print("="*70)
    
    X_unseen_list = []
    y_unseen_list = []
    
    for label, category in enumerate(class_names):
        print(f"\n📂 Processing {category} test files...")
        all_embeddings = []
        
        for file_path in unseen_files_by_category[category]:
            # Use non-overlapping segments for test
            audio_segments = extract_overlapping_segments(
                file_path, 
                segment_duration=segment_duration,
                overlap_duration=0  # NO OVERLAP for test data
            )
            
            # Convert to embeddings
            for audio_seg in audio_segments:
                emb = audio_to_embedding(audio_seg)
                if emb is not None:
                    all_embeddings.append(emb)
        
        X_unseen_list.extend(all_embeddings)
        y_unseen_list.extend([label] * len(all_embeddings))
        print(f"✅ {category}: {len(all_embeddings)} test embeddings")
    
    # Convert to arrays
    X_train = np.array(X_train_list)
    y_train = np.array(y_train_list)
    X_unseen = np.array(X_unseen_list)
    y_unseen = np.array(y_unseen_list)
    
    # Shuffle training data
    indices = np.arange(len(X_train))
    np.random.seed(RANDOM_SEED)
    np.random.shuffle(indices)
    X_train = X_train[indices]
    y_train = y_train[indices]
    
    # Print final summary
    print("\n" + "="*70)
    print("FINAL DATASET SUMMARY")
    print("="*70)
    print(f"Training segments: {len(X_train)}")
    for label, category in enumerate(class_names):
        count = np.sum(y_train == label)
        percentage = (count / len(y_train)) * 100
        print(f"  {category}: {count} segments ({percentage:.1f}%)")
    
    print(f"\nUnseen test segments: {len(X_unseen)}")
    for label, category in enumerate(class_names):
        count = np.sum(y_unseen == label)
        percentage = (count / len(y_unseen)) * 100 if len(y_unseen) > 0 else 0
        print(f"  {category}: {count} segments ({percentage:.1f}%)")
    
    return X_train, y_train, X_unseen, y_unseen, class_names

def build_improved_model(X_train, y_train, X_unseen, y_unseen, class_names):
    """
    Build and train improved model.
    """
    if len(X_train) < 2:
        raise SystemExit("Not enough training segments.")
    
    # Split training data
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=RANDOM_SEED, stratify=y_train
    )
    
    print("\n" + "="*70)
    print("MODEL TRAINING - IMPROVED ARCHITECTURE")
    print("="*70)
    print(f"Training set: {len(X_tr)} segments")
    print(f"Validation set: {len(X_val)} segments")
    print(f"Test set: {len(X_unseen)} segments\n")
    
    # Build model with regularization
    model = models.Sequential([
        layers.Input(shape=(1024,)),
        
        # First block
        layers.Dense(512, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        # Second block
        layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        
        # Third block
        layers.Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Fourth block
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        
        # Output
        layers.Dense(len(class_names), activation="softmax")
    ])
    
    print("Using BALANCED class weights (all equal due to strict balancing)\n")
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=10, 
            restore_best_weights=True,
            monitor='val_loss'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            factor=0.5, 
            patience=5, 
            min_lr=1e-7,
            monitor='val_loss'
        ),
        tf.keras.callbacks.ModelCheckpoint(
            'best_model_checkpoint.h5',
            save_best_only=True,
            monitor='val_accuracy'
        )
    ]
    
    print("🚀 Starting training...\n")
    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on validation
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n📊 Validation Accuracy: {val_acc*100:.2f}%")
    
    # Evaluate on unseen test
    print("\n" + "="*70)
    print("EVALUATING ON COMPLETELY UNSEEN DATA")
    print("="*70)
    
    unseen_loss, unseen_acc = model.evaluate(X_unseen, y_unseen, verbose=0)
    print(f"🎯 UNSEEN TEST ACCURACY: {unseen_acc*100:.2f}%\n")
    
    # Per-class accuracy
    y_pred = np.argmax(model.predict(X_unseen, verbose=0), axis=1)
    
    print("📈 Per-class accuracy on unseen data:")
    print("-" * 70)
    for i, class_name in enumerate(class_names):
        mask = y_unseen == i
        if np.sum(mask) > 0:
            class_acc = np.mean(y_pred[mask] == y_unseen[mask])
            total = np.sum(mask)
            correct = np.sum(y_pred[mask] == y_unseen[mask])
            print(f"  {class_name:20} : {class_acc*100:5.1f}% ({correct}/{total} correct)")
    
    # Confusion matrix analysis
    print("\n🔍 Confusion Matrix Analysis:")
    print("-" * 70)
    confusion = np.zeros((len(class_names), len(class_names)), dtype=int)
    for true_label, pred_label in zip(y_unseen, y_pred):
        confusion[true_label][pred_label] += 1
    
    print("\n" + " " * 20 + "PREDICTED")
    print(" " * 20 + "  ".join([f"{cn[:6]:>6}" for cn in class_names]))
    print("ACTUAL")
    for i, class_name in enumerate(class_names):
        row = "  ".join([f"{confusion[i][j]:>6}" for j in range(len(class_names))])
        print(f"{class_name[:18]:18} {row}")
    
    # Save model
    model.save(OUT_MODEL)
    with open(OUT_CLASSES, "w", encoding="utf-8") as f:
        for c in class_names:
            f.write(c + "\n")
    
    print(f"\n✅ Model saved to: {OUT_MODEL}")
    print(f"✅ Class names saved to: {OUT_CLASSES}")
    
    return model, history, y_pred

if __name__ == "__main__":
    print("="*70)
    print("OCEAN SOUND CLASSIFIER - OVERLAPPING + AUDIO AUGMENTATION")
    print("="*70)
    
    # Build strictly balanced dataset with overlapping
    X_train, y_train, X_unseen, y_unseen, class_names = build_strictly_balanced_dataset(
        DATA_DIR, 
        segment_duration=SEGMENT_DURATION,
        overlap_duration=OVERLAP_DURATION,
        unseen_ratio=UNSEEN_TEST_RATIO
    )
    
    if len(X_train) == 0 or len(X_unseen) == 0:
        raise SystemExit("No valid segments created. Check audio files.")
    
    # Train improved model
    model, history, y_pred = build_improved_model(X_train, y_train, X_unseen, y_unseen, class_names)
    
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETE!")
    print("="*70)

# ============================================================
# PLOTTING TRAINING GRAPHS & CONFUSION MATRIX
# ============================================================
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

# -------------------------
# 1. Training & Validation Accuracy
# -------------------------
plt.figure(figsize=(10,6))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("Training & Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("accuracy_curve.png", dpi=300)
plt.show()

# -------------------------
# 2. Training & Validation Loss
# -------------------------
plt.figure(figsize=(10,6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("Training & Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("loss_curve.png", dpi=300)
plt.show()

# -------------------------
# 3. Learning Rate Curve
# -------------------------
if "lr" in history.history:
    plt.figure(figsize=(10,6))
    plt.plot(history.history['lr'])
    plt.title("Learning Rate Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.grid(True)
    plt.savefig("lr_curve.png", dpi=300)
    plt.show()

# -------------------------
# 4. Confusion Matrix Heatmap
# -------------------------
cm = confusion_matrix(y_unseen, y_pred)

plt.figure(figsize=(12,8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()