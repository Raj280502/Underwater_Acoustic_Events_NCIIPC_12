"""
Ensemble Model Inference for Underwater Acoustic Classification
Supports: Ensemble, CNN, LightGBM, XGBoost, and YAMNet Ocean Classifier

Submission Requirements:
- Automatically detects GPU/CPU environment
- Falls back to CPU if GPU fails
- Compatible with virtual machine deployments
"""

import os
import sys
import json
import argparse
import numpy as np
import librosa
import joblib
import warnings
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore")

# ======================================================================================
# ENVIRONMENT DETECTION AND GPU/CPU CONFIGURATION
# ======================================================================================

def setup_compute_environment():
    """
    Detect and configure the compute environment (GPU/CPU).
    Automatically falls back to CPU if GPU is unavailable or fails.
    """
    # Suppress TensorFlow warnings
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # Try to import TensorFlow
    import tensorflow as tf
    
    # Detect available devices
    gpu_devices = tf.config.list_physical_devices('GPU')
    cpu_devices = tf.config.list_physical_devices('CPU')
    
    device_info = {
        'gpu_available': len(gpu_devices) > 0,
        'gpu_count': len(gpu_devices),
        'cpu_count': len(cpu_devices),
        'using_gpu': False,
        'device_name': 'CPU'
    }
    
    if gpu_devices:
        try:
            # Try to configure GPU with memory growth
            for gpu in gpu_devices:
                tf.config.experimental.set_memory_growth(gpu, True)
            
            # Test GPU by running a simple operation
            with tf.device('/GPU:0'):
                test_tensor = tf.constant([1.0, 2.0, 3.0])
                _ = tf.reduce_sum(test_tensor)
            
            device_info['using_gpu'] = True
            device_info['device_name'] = gpu_devices[0].name
            logger.info(f"✓ GPU detected and configured: {gpu_devices[0].name}")
            logger.info(f"  Total GPUs available: {len(gpu_devices)}")
            
        except Exception as e:
            logger.warning(f"⚠ GPU detected but failed to initialize: {e}")
            logger.info("  Falling back to CPU...")
            device_info['using_gpu'] = False
            device_info['device_name'] = 'CPU'
            
            # Force CPU usage
            os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
            tf.config.set_visible_devices([], 'GPU')
    else:
        logger.info("ℹ No GPU detected. Using CPU for inference.")
        device_info['using_gpu'] = False
        device_info['device_name'] = 'CPU'
    
    return device_info

# Initialize compute environment
print("\n" + "="*60)
print("  UNDERWATER ACOUSTIC CLASSIFICATION - ENVIRONMENT SETUP")
print("="*60)

DEVICE_INFO = setup_compute_environment()

print(f"\n📊 Compute Environment:")
print(f"   Device: {DEVICE_INFO['device_name']}")
print(f"   GPU Available: {DEVICE_INFO['gpu_available']}")
print(f"   Using GPU: {DEVICE_INFO['using_gpu']}")
print("="*60 + "\n")

# Now import TensorFlow (after environment setup)
import tensorflow as tf

# ======================================================================================
# MODEL PATHS
# ======================================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# CNN Model Paths
CNN_MODEL_DIR = os.path.join(BASE_DIR, "cnn", "cnn", "saved_1dcnn_model")
CNN_MODEL_PATH = os.path.join(CNN_MODEL_DIR, "1dcnn_model.h5")
CNN_SCALER_PATH = os.path.join(CNN_MODEL_DIR, "scaler.pkl")
CNN_META_PATH = os.path.join(CNN_MODEL_DIR, "metadata.json")

# LightGBM Model Paths
LGBM_MODEL_DIR = os.path.join(BASE_DIR, "lightgbm", "lightgbm", "acoustic_classifier_output_v1")
LGBM_MODEL_PATH = os.path.join(LGBM_MODEL_DIR, "classifier.pkl")
LGBM_SCALER_PATH = os.path.join(LGBM_MODEL_DIR, "scaler.pkl")
LGBM_META_PATH = os.path.join(LGBM_MODEL_DIR, "metadata.json")

# XGBoost Model Paths
XGB_MODEL_DIR = os.path.join(BASE_DIR, "xgboost", "xgboost", "saved_model")
XGB_MODEL_PATH = os.path.join(XGB_MODEL_DIR, "classifier.pkl")
XGB_SCALER_PATH = os.path.join(XGB_MODEL_DIR, "scaler.pkl")
XGB_META_PATH = os.path.join(XGB_MODEL_DIR, "metadata.json")

# YAMNet Ocean Classifier Paths
YAMNET_MODEL_DIR = os.path.join(BASE_DIR, "oceanclassifieryamnet", "oceanclassifieryamnet")
YAMNET_MODEL_PATH = os.path.join(YAMNET_MODEL_DIR, "oceanclassifier_improved.h5")
YAMNET_CLASSES_PATH = os.path.join(YAMNET_MODEL_DIR, "oceanclassifier_improved.txt")

# ======================================================================================
# GLOBAL VARIABLES FOR LOADED MODELS (lazy loading)
# ======================================================================================

cnn_model = None
cnn_scaler = None
cnn_meta = None

lgbm_model = None
lgbm_scaler = None
lgbm_meta = None

xgb_model = None
xgb_scaler = None
xgb_meta = None

yamnet_hub_model = None
yamnet_classifier = None
yamnet_classes = None

# ======================================================================================
# MODEL LOADING FUNCTIONS (with GPU/CPU fallback)
# ======================================================================================

def load_cnn_model():
    """Load CNN model and scaler with GPU/CPU fallback"""
    global cnn_model, cnn_scaler, cnn_meta
    if cnn_model is None:
        print("  Loading CNN Model...")
        try:
            # Try loading with default device (GPU if available)
            cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
        except Exception as e:
            logger.warning(f"  ⚠ Error loading CNN model: {e}")
            logger.info("  Attempting to load on CPU...")
            with tf.device('/CPU:0'):
                cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
        
        cnn_scaler = joblib.load(CNN_SCALER_PATH)
        with open(CNN_META_PATH, "r") as f:
            cnn_meta = json.load(f)
        print("  ✓ CNN Model loaded")
    return cnn_model, cnn_scaler, cnn_meta


def load_lgbm_model():
    """Load LightGBM model and scaler (CPU-based, no GPU required)"""
    global lgbm_model, lgbm_scaler, lgbm_meta
    if lgbm_model is None:
        print("  Loading LightGBM Model...")
        lgbm_model = joblib.load(LGBM_MODEL_PATH)
        lgbm_scaler = joblib.load(LGBM_SCALER_PATH)
        with open(LGBM_META_PATH, "r") as f:
            lgbm_meta = json.load(f)
        print("  ✓ LightGBM Model loaded")
    return lgbm_model, lgbm_scaler, lgbm_meta


def load_xgb_model():
    """Load XGBoost model and scaler (CPU-based, no GPU required)"""
    global xgb_model, xgb_scaler, xgb_meta
    if xgb_model is None:
        print("  Loading XGBoost Model...")
        xgb_model = joblib.load(XGB_MODEL_PATH)
        xgb_scaler = joblib.load(XGB_SCALER_PATH)
        with open(XGB_META_PATH, "r") as f:
            xgb_meta = json.load(f)
        print("  ✓ XGBoost Model loaded")
    return xgb_model, xgb_scaler, xgb_meta


def load_yamnet_model():
    """Load YAMNet-based ocean classifier with GPU/CPU fallback"""
    global yamnet_hub_model, yamnet_classifier, yamnet_classes
    if yamnet_classifier is None:
        print("  Loading YAMNet Ocean Classifier...")
        import tensorflow_hub as hub
        
        try:
            yamnet_hub_model = hub.load("https://tfhub.dev/google/yamnet/1")
            yamnet_classifier = tf.keras.models.load_model(YAMNET_MODEL_PATH)
        except Exception as e:
            logger.warning(f"  ⚠ Error loading YAMNet: {e}")
            logger.info("  Attempting to load on CPU...")
            with tf.device('/CPU:0'):
                yamnet_hub_model = hub.load("https://tfhub.dev/google/yamnet/1")
                yamnet_classifier = tf.keras.models.load_model(YAMNET_MODEL_PATH)
        
        with open(YAMNET_CLASSES_PATH, "r") as f:
            yamnet_classes = [line.strip() for line in f.readlines()]
        print("  ✓ YAMNet Ocean Classifier loaded")
    return yamnet_hub_model, yamnet_classifier, yamnet_classes


# ======================================================================================
# COMMON CONFIGURATION
# ======================================================================================

# Default configuration (shared by CNN, LightGBM, XGBoost)
SR = 16000
SEGMENT_DURATION = 5.0
N_MELS = 128
HOP = 512
TARGET_CLASSES = ["Natural Sounds", "Anthropogenic", "Vessels", "Marine Animals"]

SEG_SAMPLES = int(SEGMENT_DURATION * SR)

# Category mapping for output
NAME_TO_ID = {
    "Vessels": 1,
    "Marine Animals": 2,
    "Natural Sounds": 3,
    "Anthropogenic": 4
}

# Ensemble weights (can be tuned based on validation performance)
ENSEMBLE_WEIGHTS = {
    "cnn": 0.4,      # CNN typically captures temporal patterns well
    "lgbm": 0.3,     # LightGBM good for feature-based classification
    "xgb": 0.3       # XGBoost robust general classifier
}

# Confidence threshold for valid detection
CONF_THRESHOLD = 0.50

# ======================================================================================
# FEATURE EXTRACTION
# ======================================================================================

def extract_mel_features(y_segment):
    """Extract mel spectrogram features from audio segment"""
    mel = librosa.feature.melspectrogram(
        y=y_segment, sr=SR, n_mels=N_MELS, hop_length=HOP, fmax=SR // 2
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db


def get_cnn_features(mel_db):
    """Prepare features for CNN model (expects transposed mel)"""
    mel_t = mel_db.T  # Shape: (time_steps, n_mels)
    mel_flat = mel_t.reshape(-1, mel_t.shape[1])
    mel_scaled = cnn_scaler.transform(mel_flat).reshape(mel_t.shape)
    return np.expand_dims(mel_scaled, axis=0)  # Add batch dimension


def get_lgbm_features(mel_db):
    """Prepare features for LightGBM model (flattened mel)"""
    mel_flat = mel_db.flatten().reshape(1, -1)
    return lgbm_scaler.transform(mel_flat)


def get_xgb_features(mel_db):
    """Prepare features for XGBoost model (flattened mel)"""
    mel_flat = mel_db.flatten().reshape(1, -1)
    return xgb_scaler.transform(mel_flat)


def get_yamnet_embedding(y_segment):
    """Extract YAMNet embedding from audio segment"""
    waveform = tf.convert_to_tensor(y_segment, dtype=tf.float32)
    scores, embeddings, spectrogram = yamnet_hub_model(waveform)
    mean_emb = tf.reduce_mean(embeddings, axis=0).numpy()
    return mean_emb.reshape(1, -1)


# ======================================================================================
# MODEL PREDICTIONS
# ======================================================================================

def get_cnn_probabilities(features):
    """Get class probabilities from CNN model"""
    try:
        pred = cnn_model.predict(features, verbose=0)
        return pred[0]  # Return probabilities for single segment
    except Exception as e:
        print(f"CNN prediction error: {e}")
        return np.ones(len(TARGET_CLASSES)) / len(TARGET_CLASSES)


def get_lgbm_probabilities(features):
    """Get class probabilities from LightGBM model"""
    try:
        if hasattr(lgbm_model, 'predict_proba'):
            probs = lgbm_model.predict_proba(features)
            return probs[0]
        else:
            # If model doesn't support predict_proba, use one-hot encoding
            pred = lgbm_model.predict(features)[0]
            probs = np.zeros(len(TARGET_CLASSES))
            probs[pred] = 1.0
            return probs
    except Exception as e:
        print(f"LightGBM prediction error: {e}")
        return np.ones(len(TARGET_CLASSES)) / len(TARGET_CLASSES)


def get_xgb_probabilities(features):
    """Get class probabilities from XGBoost model"""
    try:
        if hasattr(xgb_model, 'predict_proba'):
            probs = xgb_model.predict_proba(features)
            return probs[0]
        else:
            # If model doesn't support predict_proba, use one-hot encoding
            pred = xgb_model.predict(features)[0]
            probs = np.zeros(len(TARGET_CLASSES))
            probs[pred] = 1.0
            return probs
    except Exception as e:
        print(f"XGBoost prediction error: {e}")
        return np.ones(len(TARGET_CLASSES)) / len(TARGET_CLASSES)


def get_yamnet_probabilities(features):
    """Get class probabilities from YAMNet classifier"""
    try:
        probs = yamnet_classifier.predict(features, verbose=0)
        return probs[0]
    except Exception as e:
        print(f"YAMNet prediction error: {e}")
        return np.ones(len(yamnet_classes)) / len(yamnet_classes)


# ======================================================================================
# PREDICTION FUNCTIONS FOR EACH MODEL
# ======================================================================================

def predict_cnn(y_segment):
    """Predict using CNN model only"""
    mel_db = extract_mel_features(y_segment)
    features = get_cnn_features(mel_db)
    probs = get_cnn_probabilities(features)
    pred_idx = np.argmax(probs)
    confidence = probs[pred_idx]
    return pred_idx, confidence, probs


def predict_lgbm(y_segment):
    """Predict using LightGBM model only"""
    mel_db = extract_mel_features(y_segment)
    features = get_lgbm_features(mel_db)
    probs = get_lgbm_probabilities(features)
    pred_idx = np.argmax(probs)
    confidence = probs[pred_idx]
    return pred_idx, confidence, probs


def predict_xgb(y_segment):
    """Predict using XGBoost model only"""
    mel_db = extract_mel_features(y_segment)
    features = get_xgb_features(mel_db)
    probs = get_xgb_probabilities(features)
    pred_idx = np.argmax(probs)
    confidence = probs[pred_idx]
    return pred_idx, confidence, probs


def predict_yamnet(y_segment):
    """Predict using YAMNet ocean classifier"""
    features = get_yamnet_embedding(y_segment)
    probs = get_yamnet_probabilities(features)
    pred_idx = np.argmax(probs)
    confidence = probs[pred_idx]
    return pred_idx, confidence, probs


def predict_ensemble(y_segment):
    """
    Combine predictions from all three models using weighted averaging.
    Returns: (predicted_class_index, confidence_score, all_probabilities)
    """
    # Extract mel features once
    mel_db = extract_mel_features(y_segment)
    
    # Get features for each model
    cnn_feats = get_cnn_features(mel_db)
    lgbm_feats = get_lgbm_features(mel_db)
    xgb_feats = get_xgb_features(mel_db)
    
    # Get probabilities from each model
    cnn_probs = get_cnn_probabilities(cnn_feats)
    lgbm_probs = get_lgbm_probabilities(lgbm_feats)
    xgb_probs = get_xgb_probabilities(xgb_feats)
    
    # Weighted ensemble
    ensemble_probs = (
        ENSEMBLE_WEIGHTS["cnn"] * cnn_probs +
        ENSEMBLE_WEIGHTS["lgbm"] * lgbm_probs +
        ENSEMBLE_WEIGHTS["xgb"] * xgb_probs
    )
    
    # Get final prediction
    pred_idx = np.argmax(ensemble_probs)
    confidence = ensemble_probs[pred_idx]
    
    return pred_idx, confidence, ensemble_probs


# ======================================================================================
# SEGMENT PREDICTION WITH TIMESTAMPS
# ======================================================================================

def predict_segments(file_path, model_type="ensemble"):
    """Process audio file and predict class for each segment"""
    y, _ = librosa.load(file_path, sr=SR, mono=True)
    file_duration = librosa.get_duration(y=y, sr=SR)
    
    # Select prediction function and classes based on model type
    if model_type == "yamnet":
        predict_fn = predict_yamnet
        classes = yamnet_classes
        class_to_id = {c: i + 1 for i, c in enumerate(classes)}
    else:
        if model_type == "cnn":
            predict_fn = predict_cnn
        elif model_type == "lgbm":
            predict_fn = predict_lgbm
        elif model_type == "xgb":
            predict_fn = predict_xgb
        else:  # ensemble
            predict_fn = predict_ensemble
        classes = TARGET_CLASSES
        class_to_id = NAME_TO_ID
    
    segments = []
    start = 0
    
    while start + SEG_SAMPLES <= len(y):
        seg = y[start:start + SEG_SAMPLES]
        
        start_time = start / SR
        end_time = (start + SEG_SAMPLES) / SR
        
        # Get prediction
        pred_idx, score, _ = predict_fn(seg)
        
        if score >= CONF_THRESHOLD:
            class_name = classes[pred_idx]
            
            # Map class name to ID
            if model_type == "yamnet":
                class_id = class_to_id.get(class_name, pred_idx + 1)
            else:
                class_id = class_to_id.get(class_name, pred_idx + 1)
            
            # Round times to nearest second as per submission rules
            segments.append({
                "class_name": class_name,
                "class_id": class_id,
                "start_time": round(start_time),
                "end_time": round(end_time),
                "score": round(score, 3)  # Store confidence score
            })
        
        start += SEG_SAMPLES
    
    # Round file duration to nearest second
    return segments, round(file_duration)


# ======================================================================================
# MERGE CONSECUTIVE SEGMENTS WITH SAME CLASS
# ======================================================================================

def merge_segments(events):
    """
    Merge consecutive segments with the same class.
    As per submission rules: combine multiple detections of same class that are contiguous.
    """
    if not events:
        return []
    
    merged = []
    current = events[0].copy()
    scores = [current.get("score", 0.5)]  # Track scores for averaging
    
    for e in events[1:]:
        # Check if same class AND contiguous (end_time of current == start_time of next)
        if e["class_id"] == current["class_id"] and e["start_time"] <= current["end_time"]:
            current["end_time"] = e["end_time"]
            scores.append(e.get("score", 0.5))
        else:
            # Average the scores for merged segments
            current["score"] = round(sum(scores) / len(scores), 3)
            merged.append(current)
            current = e.copy()
            scores = [current.get("score", 0.5)]
    
    # Don't forget the last segment
    current["score"] = round(sum(scores) / len(scores), 3)
    merged.append(current)
    return merged


# ======================================================================================
# PROCESS INPUT
# ======================================================================================

def get_categories_for_model(model_type):
    """Get category list based on model type"""
    return [
        {"id": 1, "name": "vessel"},
        {"id": 2, "name": "marine_animal"},
        {"id": 3, "name": "natural_sound"},
        {"id": 4, "name": "other_anthropogenic"}
    ]


def process_input(input_path, output_file="submission_results.json", model_type="ensemble"):
    """Process input file or directory and generate submission JSON"""
    global CONF_THRESHOLD
    
    # Load required models
    print(f"\n🔧 Loading Models for '{model_type}' inference...")
    
    if model_type == "ensemble":
        load_cnn_model()
        load_lgbm_model()
        load_xgb_model()
    elif model_type == "cnn":
        load_cnn_model()
    elif model_type == "lgbm":
        load_lgbm_model()
    elif model_type == "xgb":
        load_xgb_model()
    elif model_type == "yamnet":
        load_yamnet_model()
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    print(f"\n📊 Configuration:")
    print(f"   Model: {model_type.upper()}")
    print(f"   Sample Rate: {SR} Hz")
    print(f"   Segment Duration: {SEGMENT_DURATION}s")
    print(f"   Confidence Threshold: {CONF_THRESHOLD}")
    
    if model_type == "ensemble":
        print(f"   Ensemble Weights: CNN={ENSEMBLE_WEIGHTS['cnn']}, LGBM={ENSEMBLE_WEIGHTS['lgbm']}, XGB={ENSEMBLE_WEIGHTS['xgb']}")
    
    # Supported audio formats
    SUPPORTED_FORMATS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
    
    # Get input files - handles single file, folder, or nested folders
    files = []
    
    if os.path.isfile(input_path):
        # Single file input
        if input_path.lower().endswith(SUPPORTED_FORMATS):
            files = [input_path]
            print(f"\n📁 Input: Single file - {os.path.basename(input_path)}")
        else:
            raise ValueError(f"Unsupported audio format. Supported: {SUPPORTED_FORMATS}")
    elif os.path.isdir(input_path):
        # Directory input - recursively find all audio files
        for root, dirs, filenames in os.walk(input_path):
            for fname in filenames:
                if fname.lower().endswith(SUPPORTED_FORMATS):
                    files.append(os.path.join(root, fname))
        files.sort()
        print(f"\n📁 Input: Directory with {len(files)} audio file(s)")
    else:
        raise ValueError(f"Input path does not exist: {input_path}")
    
    if not files:
        print("⚠️ No .wav files found in the input path!")
        return
    
    print(f"   Files to process: {len(files)}")
    
    # Build result in sample submission format
    result = {
        "info": {
            "description": "Grand Challenge UDA",
            "version": "1.0",
            "year": 2025
        },
        "audios": [],
        "categories": get_categories_for_model(model_type),
        "annotations": []
    }
    
    ann_id = 1
    
    for idx, fpath in enumerate(files):
        fname = os.path.basename(fpath)
        print(f"\n🔍 Processing {fname}")
        
        raw_events, duration = predict_segments(fpath, model_type)
        clean_events = merge_segments(raw_events)
        
        audio_id = idx + 1
        result["audios"].append({
            "id": audio_id,
            "file_name": fname,
            "file_path": fpath,  # Include file path as per sample format
            "duration": float(duration)  # Duration as float
        })
        
        for e in clean_events:
            start_t = float(e["start_time"])
            end_t = float(e["end_time"])
            duration_t = end_t - start_t
            
            # Skip annotations with 0 duration
            if duration_t <= 0:
                continue
                
            result["annotations"].append({
                "id": ann_id,
                "audio_id": audio_id,
                "category_id": e["class_id"],
                "start_time": start_t,
                "end_time": end_t,
                "duration": duration_t,
                "score": e.get("score", 0.5)  # Include confidence score
            })
            ann_id += 1
        
        print(f"✔ Found {len(clean_events)} merged events.")
    
    with open(output_file, "w") as f:
        json.dump(result, f, indent=4)
    
    print(f"\n🎉 Saved final results to {output_file}")


# ======================================================================================
# MAIN
# ======================================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Underwater Acoustic Classification - Ensemble & Individual Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python inference.py --input audio.wav --model ensemble
  python inference.py --input ./test_audio/ --model cnn --output cnn_results.json
  python inference.py --input ./data/ --model yamnet --output yamnet_results.json

Available Models:
  ensemble  - Weighted combination of CNN, LightGBM, and XGBoost (default)
  cnn       - 1D Convolutional Neural Network
  lgbm      - LightGBM Gradient Boosting
  xgb       - XGBoost Classifier
  yamnet    - YAMNet-based Ocean Classifier (standalone, not in ensemble)
        """
    )
    parser.add_argument("--input", required=True, help="Input audio file or directory")
    parser.add_argument("--output", default="submission_results.json", help="Output JSON file")
    parser.add_argument(
        "--model", 
        default="ensemble", 
        choices=["ensemble", "cnn", "lgbm", "xgb", "yamnet"],
        help="Model to use for inference (default: ensemble)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Confidence threshold for detection (default: 0.50)"
    )
    
    args = parser.parse_args()
    
    # Update confidence threshold if provided
    CONF_THRESHOLD = args.threshold
    
    process_input(args.input, args.output, args.model)
