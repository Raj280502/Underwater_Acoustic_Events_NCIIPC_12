# ============================================================
# SOUND EVENT DETECTION (SED) - INFERENCE
# Outputs: start_time, end_time, category for each detected event
# Format: COCO-style JSON like gt_annotations.json
# ============================================================

import os
import sys
import numpy as np
import librosa
import scipy.signal as signal
from pathlib import Path
from tqdm import tqdm
import joblib
import json
import argparse
import warnings
from scipy.ndimage import median_filter
warnings.filterwarnings('ignore')


# ============================================================
# NOISE REDUCTION
# ============================================================

def estimate_noise_profile(y, sr, noise_duration=1.0, n_fft=2048, hop=512):
    """Estimate noise from the first second"""
    noise_samples = int(noise_duration * sr)
    noise_segment = y[:min(noise_samples, len(y))]
    
    D_noise = librosa.stft(noise_segment, n_fft=n_fft, hop_length=hop)
    noise_profile = np.mean(np.abs(D_noise), axis=1, keepdims=True)
    
    return noise_profile


def adaptive_spectral_subtraction(y, sr, alpha=2.0, beta=0.1, n_fft=2048, hop=512):
    """Advanced spectral subtraction"""
    noise_profile = estimate_noise_profile(y, sr, n_fft=n_fft, hop=hop)
    
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop)
    magnitude = np.abs(D)
    phase = np.angle(D)
    
    magnitude_cleaned = magnitude - alpha * noise_profile
    magnitude_cleaned = np.maximum(magnitude_cleaned, beta * magnitude)
    
    D_cleaned = magnitude_cleaned * np.exp(1j * phase)
    y_cleaned = librosa.istft(D_cleaned, hop_length=hop)
    
    return y_cleaned


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_spectral_features(y, sr, hop=512):
    """Extract robust spectral features"""
    features = []
    
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    features.extend([np.mean(centroid), np.std(centroid)])
    
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=hop, n_bands=6)
    features.extend(np.mean(contrast, axis=1))
    features.extend(np.std(contrast, axis=1))
    
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=hop)[0]
    features.extend([np.mean(rolloff), np.std(rolloff)])
    
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop)[0]
    features.extend([np.mean(zcr), np.std(zcr)])
    
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=hop)[0]
    features.extend([np.mean(bandwidth), np.std(bandwidth)])
    
    return np.array(features)


def extract_mfcc_features(y, sr, n_mfcc=20, hop=512):
    """Extract MFCC features"""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop)
    mfcc_delta = librosa.feature.delta(mfcc)
    
    features = []
    for feat in [mfcc, mfcc_delta]:
        features.extend(np.mean(feat, axis=1))
        features.extend(np.std(feat, axis=1))
    
    return np.array(features)


def extract_mel_features(y, sr, n_mels=128, hop=512, n_fft=2048):
    """Extract mel spectrogram features"""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, hop_length=hop, fmax=sr//2, n_fft=n_fft
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    features = []
    features.extend(np.mean(mel_db, axis=1))
    features.extend(np.std(mel_db, axis=1))
    
    return np.array(features)


def extract_energy_features(y):
    """Extract energy features"""
    rms = np.sqrt(np.mean(y ** 2))
    peak = np.max(np.abs(y))
    energy = np.sum(y ** 2)
    
    return np.array([rms, peak, energy])


def extract_window_features(y, sr, n_mels=128, hop=512, n_fft=2048):
    """Extract all features from window"""
    features = []
    
    features.extend(extract_spectral_features(y, sr, hop=hop))
    features.extend(extract_mfcc_features(y, sr, n_mfcc=20, hop=hop))
    features.extend(extract_mel_features(y, sr, n_mels=n_mels, hop=hop, n_fft=n_fft))
    features.extend(extract_energy_features(y))
    
    return np.array(features)


# ============================================================
# EVENT DETECTION & MERGING
# ============================================================

def smooth_predictions(predictions, filter_size=3):
    """
    Smooth predictions using median filter to remove spurious detections
    """
    return median_filter(predictions, size=filter_size)


def merge_adjacent_events(events, min_gap=1.0, min_duration=0.5):
    """
    Merge adjacent events of the same class
    
    Args:
        events: List of (start, end, category_id, confidence)
        min_gap: Minimum gap between events (seconds)
        min_duration: Minimum event duration (seconds)
    
    Returns:
        Merged events
    """
    if len(events) == 0:
        return []
    
    # Sort by start time
    events = sorted(events, key=lambda x: x[0])
    
    merged = []
    current = list(events[0])  # [start, end, category_id, confidence]
    
    for i in range(1, len(events)):
        next_event = events[i]
        
        # Same category and close enough?
        if (next_event[2] == current[2] and 
            next_event[0] - current[1] <= min_gap):
            # Merge: extend end time, average confidence
            current[1] = next_event[1]
            current[3] = (current[3] + next_event[3]) / 2
        else:
            # Different category or too far apart
            if current[1] - current[0] >= min_duration:
                merged.append(tuple(current))
            current = list(next_event)
    
    # Add last event
    if current[1] - current[0] >= min_duration:
        merged.append(tuple(current))
    
    return merged


def detect_events_in_file(file_path, model, scaler, metadata, 
                          confidence_threshold=0.7, use_smoothing=True):
    """
    Detect sound events with temporal localization
    
    Returns:
        List of events: [(start_time, end_time, category_id, confidence), ...]
    """
    try:
        # Load parameters
        sr = metadata.get('sample_rate', 22050)
        window_size = metadata.get('window_size', 2.0)
        hop_size = metadata.get('hop_size', 0.5)
        n_mels = metadata.get('n_mels', 128)
        hop_length = metadata.get('hop_length', 512)
        n_fft = metadata.get('n_fft', 2048)
        target_classes = metadata['target_classes']
        class_to_id = metadata['class_to_id']
        
        # Load audio
        y, _ = librosa.load(file_path, sr=sr, mono=True)
        duration = len(y) / sr
        
        # Denoise
        y_clean = adaptive_spectral_subtraction(y, sr, alpha=2.0, beta=0.1, 
                                                n_fft=n_fft, hop=hop_length)
        
        # Sliding window analysis
        window_samples = int(window_size * sr)
        hop_samples = int(hop_size * sr)
        
        window_predictions = []
        window_confidences = []
        window_times = []
        
        for start in range(0, len(y_clean) - window_samples + 1, hop_samples):
            end = start + window_samples
            window = y_clean[start:end]
            
            # Extract features
            features = extract_window_features(window, sr, n_mels=n_mels, 
                                              hop=hop_length, n_fft=n_fft)
            features_scaled = scaler.transform([features])
            
            # Predict
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(features_scaled)[0]
                pred_class = np.argmax(probs)
                confidence = probs[pred_class]
            else:
                pred_class = model.predict(features_scaled)[0]
                confidence = 1.0
            
            # Store
            window_times.append(start / sr)
            window_predictions.append(pred_class)
            window_confidences.append(confidence)
        
        # Convert to numpy arrays
        window_predictions = np.array(window_predictions)
        window_confidences = np.array(window_confidences)
        window_times = np.array(window_times)
        
        # Smooth predictions (reduces jitter)
        if use_smoothing:
            window_predictions = smooth_predictions(window_predictions, filter_size=3)
        
        # Extract events from predictions
        events = []
        current_class = None
        current_start = None
        current_confidences = []
        
        for i, (time, pred_class, confidence) in enumerate(zip(window_times, 
                                                                window_predictions, 
                                                                window_confidences)):
            # Check if confident enough
            if confidence >= confidence_threshold:
                if pred_class == current_class:
                    # Continue current event
                    current_confidences.append(confidence)
                else:
                    # New event starts
                    if current_class is not None:
                        # Save previous event
                        end_time = time
                        avg_confidence = np.mean(current_confidences)
                        class_name = target_classes[current_class]
                        category_id = class_to_id[class_name]
                        events.append((current_start, end_time, category_id, avg_confidence))
                    
                    # Start new event
                    current_class = pred_class
                    current_start = time
                    current_confidences = [confidence]
            else:
                # Low confidence, end current event if any
                if current_class is not None:
                    end_time = time
                    avg_confidence = np.mean(current_confidences)
                    class_name = target_classes[current_class]
                    category_id = class_to_id[class_name]
                    events.append((current_start, end_time, category_id, avg_confidence))
                    
                    current_class = None
                    current_start = None
                    current_confidences = []
        
        # Close last event if open
        if current_class is not None:
            end_time = duration
            avg_confidence = np.mean(current_confidences)
            class_name = target_classes[current_class]
            category_id = class_to_id[class_name]
            events.append((current_start, end_time, category_id, avg_confidence))
        
        # Merge adjacent events
        events = merge_adjacent_events(events, min_gap=1.0, min_duration=1.0)
        
        return events, duration
    
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return [], 0.0


# ============================================================
# BATCH INFERENCE
# ============================================================

def batch_predict(input_dir, model_dir, output_json, confidence_threshold=0.7):
    """
    Predict events for all test files and output COCO-style JSON
    """
    print("="*60)
    print("SOUND EVENT DETECTION - INFERENCE")
    print("="*60)
    
    # Load model
    print("\n[1/4] Loading model...")
    model_path = os.path.join(model_dir, "sed_classifier.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    metadata_path = os.path.join(model_dir, "metadata.json")
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    print(f"  Model: {metadata.get('model_type', 'Unknown')}")
    print(f"  Classes: {metadata['target_classes']}")
    print(f"  Confidence threshold: {confidence_threshold}")
    
    # Collect files
    print("\n[2/4] Collecting audio files...")
    input_path = Path(input_dir)
    audio_files = sorted(list(input_path.glob("*.wav")) + list(input_path.glob("*.WAV")))
    print(f"  Found {len(audio_files)} audio files")
    
    # Process files
    print("\n[3/4] Detecting events...")
    
    audios = []
    annotations = []
    annotation_id = 1
    
    for audio_id, file_path in enumerate(tqdm(audio_files, desc="Processing"), start=1):
        # Detect events
        events, duration = detect_events_in_file(
            file_path, model, scaler, metadata,
            confidence_threshold=confidence_threshold
        )
        
        # Add audio entry
        file_name = file_path.stem  # Without extension
        audios.append({
            "id": audio_id,
            "file_name": file_name,
            "duration": float(duration)
        })
        
        # Add annotations
        for start_time, end_time, category_id, confidence in events:
            annotations.append({
                "id": annotation_id,
                "audio_id": audio_id,
                "category_id": int(category_id),
                "start_time": float(start_time),
                "end_time": float(end_time),
                "duration": float(end_time - start_time),
                "confidence": float(confidence)
            })
            annotation_id += 1
    
    # Create output JSON
    print("\n[4/4] Saving results...")
    
    output_data = {
        "info": {
            "description": "Audio Annotations in COCO-style format",
            "version": "1.0",
            "year": 2025
        },
        "audios": audios,
        "categories": [
            {"id": 1, "name": "vessel"},
            {"id": 2, "name": "marine_animal"},
            {"id": 3, "name": "natural_sound"},
            {"id": 4, "name": "other_anthropogenic"}
        ],
        "annotations": annotations
    }
    
    with open(output_json, 'w') as f:
        json.dump(output_data, f, indent=4)
    
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_json}")
    print(f"{'='*60}")
    
    # Summary
    print(f"\nProcessed files: {len(audios)}")
    print(f"Total events detected: {len(annotations)}")
    
    if annotations:
        from collections import Counter
        category_counts = Counter([ann['category_id'] for ann in annotations])
        print("\nEvents by category:")
        category_names = {1: "vessel", 2: "marine_animal", 3: "natural_sound", 4: "other_anthropogenic"}
        for cat_id, count in sorted(category_counts.items()):
            print(f"  {category_names[cat_id]}: {count}")
        
        avg_duration = np.mean([ann['duration'] for ann in annotations])
        avg_confidence = np.mean([ann['confidence'] for ann in annotations])
        print(f"\nAverage event duration: {avg_duration:.2f} seconds")
        print(f"Average confidence: {avg_confidence*100:.2f}%")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Sound Event Detection Inference")
    parser.add_argument('--input', type=str, required=True, 
                       help='Input directory with test audio files')
    parser.add_argument('--model_dir', type=str, default='saved_model_sed', 
                       help='Model directory')
    parser.add_argument('--output', type=str, default='predictions.json', 
                       help='Output JSON file (COCO format)')
    parser.add_argument('--confidence', type=float, default=0.7, 
                       help='Confidence threshold (0-1)')
    
    args = parser.parse_args()
    
    batch_predict(
        args.input,
        args.model_dir,
        args.output,
        confidence_threshold=args.confidence
    )


if __name__ == "__main__":
    main()
