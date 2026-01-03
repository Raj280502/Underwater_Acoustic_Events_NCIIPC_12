# ============================================================
# ADVANCED INFERENCE WITH TEST-TIME AUGMENTATION
# - Applies same preprocessing as training
# - Uses TTA for robust predictions
# - Handles noisy real-world data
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
warnings.filterwarnings('ignore')


# ============================================================
# NOISE REDUCTION (same as training)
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


def denoise_audio(y, sr, method='spectral', n_fft=2048, hop=512):
    """Apply noise reduction"""
    if method == 'spectral':
        return adaptive_spectral_subtraction(y, sr, alpha=2.0, beta=0.1, n_fft=n_fft, hop=hop)
    else:
        return y


# ============================================================
# FEATURE EXTRACTION (same as training)
# ============================================================

def extract_spectral_features(y, sr, hop=512):
    """Extract robust spectral features"""
    features = []
    
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    features.extend([np.mean(centroid), np.std(centroid), np.median(centroid)])
    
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
    """Extract MFCC with delta and delta-delta"""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    
    features = []
    for feat in [mfcc, mfcc_delta, mfcc_delta2]:
        features.extend(np.mean(feat, axis=1))
        features.extend(np.std(feat, axis=1))
        features.extend(np.max(feat, axis=1))
        features.extend(np.min(feat, axis=1))
    
    return np.array(features)


def extract_mel_features(y, sr, n_mels=128, hop=512, n_fft=2048):
    """Extract mel spectrogram features with statistics"""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, hop_length=hop, fmax=sr//2, n_fft=n_fft
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    features = []
    features.extend(np.mean(mel_db, axis=1))
    features.extend(np.std(mel_db, axis=1))
    features.extend(np.median(mel_db, axis=1))
    features.extend(np.max(mel_db, axis=1))
    features.extend(np.min(mel_db, axis=1))
    features.extend(np.mean(mel_db, axis=0)[:50])
    
    return np.array(features)


def extract_chroma_features(y, sr, hop=512, n_fft=2048):
    """Extract chromagram"""
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop, n_fft=n_fft)
    
    features = []
    features.extend(np.mean(chroma, axis=1))
    features.extend(np.std(chroma, axis=1))
    features.extend(np.max(chroma, axis=1))
    
    return np.array(features)


def extract_tonnetz_features(y, sr):
    """Extract tonal centroid features"""
    try:
        tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
        features = []
        features.extend(np.mean(tonnetz, axis=1))
        features.extend(np.std(tonnetz, axis=1))
        return np.array(features)
    except:
        return np.zeros(12)


def extract_frequency_band_features(y, sr):
    """Extract features from different frequency bands"""
    features = []
    
    bands = [
        (0, 500),
        (500, 2000),
        (2000, 5000),
        (5000, 11000)
    ]
    
    for low, high in bands:
        sos = signal.butter(4, [low, high], btype='band', fs=sr, output='sos')
        y_band = signal.sosfilt(sos, y)
        
        energy = np.sum(y_band ** 2)
        features.append(energy)
        
        rms = np.sqrt(np.mean(y_band ** 2))
        features.append(rms)
    
    return np.array(features)


def extract_all_features(y, sr, n_mels=128, hop=512, n_fft=2048):
    """Combine all robust features"""
    features = []
    
    features.extend(extract_spectral_features(y, sr, hop=hop))
    features.extend(extract_mfcc_features(y, sr, n_mfcc=20, hop=hop))
    features.extend(extract_mel_features(y, sr, n_mels=n_mels, hop=hop, n_fft=n_fft))
    features.extend(extract_chroma_features(y, sr, hop=hop, n_fft=n_fft))
    features.extend(extract_tonnetz_features(y, sr))
    features.extend(extract_frequency_band_features(y, sr))
    
    return np.array(features)


# ============================================================
# TEST-TIME AUGMENTATION
# ============================================================

def add_noise_tta(y, noise_level_db):
    """Add noise for TTA"""
    noise = np.random.randn(len(y))
    
    from scipy.signal import butter, lfilter
    b, a = butter(1, 0.1)
    noise = lfilter(b, a, noise)
    
    signal_power = np.mean(y ** 2)
    noise_power = np.mean(noise ** 2)
    
    snr_linear = 10 ** (noise_level_db / 10)
    noise_scale = np.sqrt(signal_power / (noise_power * snr_linear))
    
    return y + noise_scale * noise


def time_stretch_tta(y, rate):
    """Time stretching for TTA"""
    try:
        return librosa.effects.time_stretch(y, rate=rate)
    except:
        return y


def predict_with_tta(y, sr, model, scaler, metadata, n_augmentations=5):
    """
    Predict with Test-Time Augmentation
    Returns averaged probabilities across augmentations
    """
    # Extract parameters from metadata
    duration = metadata.get('segment_duration', 5.0)
    overlap = metadata.get('overlap', 0.5)
    n_mels = metadata.get('n_mels', 128)
    hop = metadata.get('hop_length', 512)
    n_fft = metadata.get('n_fft', 2048)
    
    # Denoise
    y_clean = denoise_audio(y, sr, n_fft=n_fft, hop=hop)
    
    # Extract segments
    samples = int(duration * sr)
    step = int(samples * (1 - overlap))
    
    all_predictions = []
    
    # Process each segment
    for start in range(0, len(y_clean) - samples + 1, step):
        end = start + samples
        seg = y_clean[start:end]
        
        segment_predictions = []
        
        # Original segment
        features = extract_all_features(seg, sr, n_mels=n_mels, hop=hop, n_fft=n_fft)
        features_scaled = scaler.transform([features])
        
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(features_scaled)[0]
        else:
            pred = model.predict(features_scaled)[0]
            probs = np.zeros(len(metadata['target_classes']))
            probs[pred] = 1.0
        
        segment_predictions.append(probs)
        
        # Augmented versions
        for _ in range(n_augmentations - 1):
            # Random augmentation
            aug_choice = np.random.choice(['noise', 'stretch', 'none'])
            
            if aug_choice == 'noise':
                seg_aug = add_noise_tta(seg, np.random.choice([10, 15, 20]))
            elif aug_choice == 'stretch':
                rate = np.random.uniform(0.95, 1.05)
                seg_aug = time_stretch_tta(seg, rate)
                # Ensure same length
                if len(seg_aug) > len(seg):
                    seg_aug = seg_aug[:len(seg)]
                elif len(seg_aug) < len(seg):
                    seg_aug = np.pad(seg_aug, (0, len(seg) - len(seg_aug)))
            else:
                seg_aug = seg
            
            try:
                features_aug = extract_all_features(seg_aug, sr, n_mels=n_mels, hop=hop, n_fft=n_fft)
                features_aug_scaled = scaler.transform([features_aug])
                
                if hasattr(model, 'predict_proba'):
                    probs_aug = model.predict_proba(features_aug_scaled)[0]
                else:
                    pred_aug = model.predict(features_aug_scaled)[0]
                    probs_aug = np.zeros(len(metadata['target_classes']))
                    probs_aug[pred_aug] = 1.0
                
                segment_predictions.append(probs_aug)
            except:
                continue
        
        # Average predictions for this segment
        avg_probs = np.mean(segment_predictions, axis=0)
        all_predictions.append(avg_probs)
    
    if len(all_predictions) == 0:
        # Fallback: process entire audio as one segment
        features = extract_all_features(y_clean, sr, n_mels=n_mels, hop=hop, n_fft=n_fft)
        features_scaled = scaler.transform([features])
        
        if hasattr(model, 'predict_proba'):
            return model.predict_proba(features_scaled)[0]
        else:
            pred = model.predict(features_scaled)[0]
            probs = np.zeros(len(metadata['target_classes']))
            probs[pred] = 1.0
            return probs
    
    # Average across all segments
    final_probs = np.mean(all_predictions, axis=0)
    
    return final_probs


# ============================================================
# INFERENCE PIPELINE
# ============================================================

def load_model(model_dir):
    """Load trained model, scaler, and metadata"""
    model_path = os.path.join(model_dir, "ensemble_classifier.pkl")
    scaler_path = os.path.join(model_dir, "scaler.pkl")
    metadata_path = os.path.join(model_dir, "metadata.json")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    return model, scaler, metadata


def predict_file(file_path, model, scaler, metadata, use_tta=True, n_augmentations=5):
    """Predict class for a single audio file"""
    try:
        sr = metadata.get('sample_rate', 22050)
        
        # Load audio
        y, _ = librosa.load(file_path, sr=sr, mono=True)
        
        if use_tta:
            # Use TTA for robust prediction
            probs = predict_with_tta(y, sr, model, scaler, metadata, n_augmentations=n_augmentations)
        else:
            # Simple prediction without TTA
            y_clean = denoise_audio(y, sr)
            features = extract_all_features(y_clean, sr)
            features_scaled = scaler.transform([features])
            
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(features_scaled)[0]
            else:
                pred = model.predict(features_scaled)[0]
                probs = np.zeros(len(metadata['target_classes']))
                probs[pred] = 1.0
        
        predicted_class = np.argmax(probs)
        predicted_name = metadata['target_classes'][predicted_class]
        confidence = probs[predicted_class]
        
        return {
            'file': str(file_path),
            'predicted_class': predicted_name,
            'predicted_index': int(predicted_class),
            'confidence': float(confidence),
            'probabilities': {
                metadata['target_classes'][i]: float(probs[i]) 
                for i in range(len(probs))
            }
        }
    
    except Exception as e:
        return {
            'file': str(file_path),
            'error': str(e)
        }


def batch_predict(input_dir, model_dir, output_json, use_tta=True, n_augmentations=5):
    """Predict classes for all audio files in a directory"""
    
    print("="*60)
    print("ADVANCED INFERENCE WITH TEST-TIME AUGMENTATION")
    print("="*60)
    
    # Load model
    print("\n[1/3] Loading model...")
    model, scaler, metadata = load_model(model_dir)
    print(f"  Model: {metadata.get('model_type', 'Unknown')}")
    print(f"  Classes: {metadata['target_classes']}")
    print(f"  TTA: {'Enabled' if use_tta else 'Disabled'}")
    if use_tta:
        print(f"  Augmentations per segment: {n_augmentations}")
    
    # Collect files
    print("\n[2/3] Collecting audio files...")
    input_path = Path(input_dir)
    audio_files = list(input_path.rglob("*.wav")) + list(input_path.rglob("*.WAV"))
    print(f"  Found {len(audio_files)} audio files")
    
    # Predict
    print("\n[3/3] Running inference...")
    results = []
    
    for file_path in tqdm(audio_files, desc="Processing"):
        result = predict_file(
            file_path, model, scaler, metadata,
            use_tta=use_tta, n_augmentations=n_augmentations
        )
        results.append(result)
    
    # Save results
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_json}")
    print(f"{'='*60}")
    
    # Summary
    predictions = [r for r in results if 'predicted_class' in r]
    errors = [r for r in results if 'error' in r]
    
    print(f"\nSuccessful predictions: {len(predictions)}")
    print(f"Errors: {len(errors)}")
    
    if predictions:
        print("\nPrediction distribution:")
        from collections import Counter
        pred_counts = Counter([r['predicted_class'] for r in predictions])
        for class_name, count in pred_counts.most_common():
            print(f"  {class_name}: {count}")
        
        avg_confidence = np.mean([r['confidence'] for r in predictions])
        print(f"\nAverage confidence: {avg_confidence*100:.2f}%")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Advanced Inference with TTA")
    parser.add_argument('--input', type=str, required=True, help='Input directory with audio files')
    parser.add_argument('--model_dir', type=str, default='saved_model_advanced', help='Model directory')
    parser.add_argument('--output', type=str, default='predictions.json', help='Output JSON file')
    parser.add_argument('--no_tta', action='store_true', help='Disable TTA')
    parser.add_argument('--n_aug', type=int, default=5, help='Number of augmentations for TTA')
    
    args = parser.parse_args()
    
    batch_predict(
        args.input,
        args.model_dir,
        args.output,
        use_tta=not args.no_tta,
        n_augmentations=args.n_aug
    )


if __name__ == "__main__":
    main()
