# ============================================================
# VALIDATION SCRIPT
# Test if everything is set up correctly before full training
# ============================================================

import sys
import os

print("="*60)
print("SETUP VALIDATION")
print("="*60)

# Check Python version
print(f"\n[1/8] Checking Python version...")
print(f"  Python: {sys.version}")
if sys.version_info < (3, 8):
    print("  ⚠️  WARNING: Python 3.8+ recommended")
else:
    print("  ✓ Version OK")

# Check required packages
print(f"\n[2/8] Checking required packages...")
required_packages = [
    'numpy',
    'scipy', 
    'librosa',
    'sklearn',
    'joblib',
    'tqdm',
    'xgboost',
    'imblearn'
]

missing = []
for package in required_packages:
    try:
        if package == 'sklearn':
            __import__('sklearn')
        elif package == 'imblearn':
            __import__('imblearn')
        else:
            __import__(package)
        print(f"  ✓ {package}")
    except ImportError:
        print(f"  ✗ {package} - NOT INSTALLED")
        missing.append(package)

if missing:
    print(f"\n  ⚠️  Install missing packages:")
    if 'imblearn' in missing:
        print(f"     pip install imbalanced-learn")
    if 'sklearn' in missing:
        print(f"     pip install scikit-learn")
    for pkg in missing:
        if pkg not in ['sklearn', 'imblearn']:
            print(f"     pip install {pkg}")
else:
    print("  ✓ All packages installed")

# Check data directory
print(f"\n[3/8] Checking data directory...")
data_dir = r"D:\12thdataset\raw_data"

if os.path.exists(data_dir):
    print(f"  ✓ Data directory exists: {data_dir}")
    
    # Check for classes
    from pathlib import Path
    target_classes = ["Natural Sounds", "Anthropogenic", "Vessels", "Marine Animals"]
    
    for cls in target_classes:
        cls_path = Path(data_dir) / cls
        if cls_path.exists():
            wav_files = list(cls_path.rglob("*.wav")) + list(cls_path.rglob("*.WAV"))
            print(f"  ✓ {cls}: {len(wav_files)} files")
        else:
            print(f"  ✗ {cls}: Directory not found")
else:
    print(f"  ⚠️  Data directory not found: {data_dir}")
    print(f"     Update DATA_DIR in advanced_training.py")

# Test librosa loading
print(f"\n[4/8] Testing audio loading...")
try:
    import librosa
    import numpy as np
    
    # Create a test signal
    sr = 22050
    duration = 2
    t = np.linspace(0, duration, int(sr * duration))
    y = np.sin(2 * np.pi * 440 * t)  # 440 Hz tone
    
    # Test feature extraction
    mel = librosa.feature.melspectrogram(y=y, sr=sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    
    print(f"  ✓ Librosa working")
    print(f"    Mel shape: {mel.shape}")
    print(f"    MFCC shape: {mfcc.shape}")
except Exception as e:
    print(f"  ✗ Error: {e}")

# Test XGBoost
print(f"\n[5/8] Testing XGBoost...")
try:
    from xgboost import XGBClassifier
    import numpy as np
    
    X = np.random.randn(100, 10)
    y = np.random.randint(0, 4, 100)
    
    model = XGBClassifier(n_estimators=10, max_depth=3, verbosity=0)
    model.fit(X, y)
    pred = model.predict(X)
    
    print(f"  ✓ XGBoost working")
except Exception as e:
    print(f"  ✗ Error: {e}")

# Test SMOTE
print(f"\n[6/8] Testing SMOTE...")
try:
    from imblearn.over_sampling import SMOTE
    import numpy as np
    
    X = np.random.randn(100, 10)
    y = np.array([0]*10 + [1]*40 + [2]*30 + [3]*20)
    
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_res, y_res = smote.fit_resample(X, y)
    
    print(f"  ✓ SMOTE working")
    print(f"    Before: {len(y)}, After: {len(y_res)}")
except Exception as e:
    print(f"  ✗ Error: {e}")

# Test noise reduction
print(f"\n[7/8] Testing noise reduction...")
try:
    import librosa
    import numpy as np
    
    sr = 22050
    duration = 2
    t = np.linspace(0, duration, int(sr * duration))
    y = np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(len(t))
    
    # Spectral subtraction
    D = librosa.stft(y, n_fft=2048, hop_length=512)
    noise_profile = np.mean(np.abs(D[:, :20]), axis=1, keepdims=True)
    magnitude = np.abs(D)
    phase = np.angle(D)
    magnitude_cleaned = np.maximum(magnitude - 2.0 * noise_profile, 0.1 * magnitude)
    D_cleaned = magnitude_cleaned * np.exp(1j * phase)
    y_cleaned = librosa.istft(D_cleaned, hop_length=512)
    
    print(f"  ✓ Noise reduction working")
    print(f"    Original SNR: {10*np.log10(np.var(y)/np.var(0.1*np.random.randn(100))):.2f} dB")
except Exception as e:
    print(f"  ✗ Error: {e}")

# Test memory availability
print(f"\n[8/8] Checking system resources...")
try:
    import psutil
    
    mem = psutil.virtual_memory()
    print(f"  Total RAM: {mem.total / (1024**3):.1f} GB")
    print(f"  Available RAM: {mem.available / (1024**3):.1f} GB")
    
    if mem.available / (1024**3) < 8:
        print(f"  ⚠️  Low memory. Consider reducing augmentation factor.")
    else:
        print(f"  ✓ Sufficient memory")
    
    cpu_count = psutil.cpu_count()
    print(f"  CPU cores: {cpu_count}")
except ImportError:
    print(f"  ⚠️  psutil not installed (optional)")
    print(f"     pip install psutil")

# Summary
print("\n" + "="*60)
print("VALIDATION SUMMARY")
print("="*60)

if missing:
    print("\n❌ SETUP INCOMPLETE")
    print(f"   Install missing packages: {', '.join(missing)}")
else:
    print("\n✅ SETUP COMPLETE")
    print("\nYou can now:")
    print("  1. Review QUICKSTART.py for workflow")
    print("  2. Run diagnostic_tool.py (if you have test data)")
    print("  3. Run advanced_training.py to train")
    print("  4. Run advanced_inference.py for predictions")

print("\n" + "="*60)
