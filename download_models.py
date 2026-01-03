"""
Model Downloader for Underwater Acoustic Classifier
Downloads pre-trained model files from GitHub Releases
"""

import os
import sys
import hashlib
import urllib.request
from pathlib import Path

# ============================================
# CONFIGURATION - Update these URLs after uploading to GitHub Releases
# ============================================

GITHUB_REPO = "YOUR_USERNAME/YOUR_REPO_NAME"  # TODO: Update with your repo
RELEASE_TAG = "v3.0"  # TODO: Update with your release tag

# Model files to download (path: expected_sha256)
MODEL_FILES = {
    "cnn/cnn/saved_1dcnn_model/1dcnn_model.h5": {
        "url": f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/1dcnn_model.h5",
        "sha256": None  # TODO: Add SHA256 hash after uploading
    },
    "cnn/cnn/saved_1dcnn_model/best_1dcnn.h5": {
        "url": f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/best_1dcnn.h5",
        "sha256": None
    },
    "cnn/cnn/saved_1dcnn_model/scaler.pkl": {
        "url": f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/cnn_scaler.pkl",
        "sha256": None
    },
    "lightgbm/lightgbm/acoustic_classifier_output_v1/classifier.pkl": {
        "url": f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/lgbm_classifier.pkl",
        "sha256": None
    },
    "lightgbm/lightgbm/acoustic_classifier_output_v1/scaler.pkl": {
        "url": f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/lgbm_scaler.pkl",
        "sha256": None
    },
    "xgboost/xgboost/saved_model/classifier.pkl": {
        "url": f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/xgb_classifier.pkl",
        "sha256": None
    },
    "xgboost/xgboost/saved_model/scaler.pkl": {
        "url": f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/xgb_scaler.pkl",
        "sha256": None
    },
    "xgboost/xgboost/saved_model/pca.pkl": {
        "url": f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/xgb_pca.pkl",
        "sha256": None
    },
    "oceanclassifieryamnet/oceanclassifieryamnet/oceanclassifier_improved.h5": {
        "url": f"https://github.com/{GITHUB_REPO}/releases/download/{RELEASE_TAG}/oceanclassifier_improved.h5",
        "sha256": None
    },
}


def get_file_sha256(filepath):
    """Calculate SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def download_file(url, destination, expected_sha256=None):
    """Download a file with progress indication."""
    dest_path = Path(destination)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"  Downloading: {dest_path.name}")
    print(f"  From: {url}")
    
    try:
        # Download with progress
        def progress_hook(block_num, block_size, total_size):
            if total_size > 0:
                percent = min(100, block_num * block_size * 100 / total_size)
                sys.stdout.write(f"\r  Progress: {percent:.1f}%")
                sys.stdout.flush()
        
        urllib.request.urlretrieve(url, destination, progress_hook)
        print()  # New line after progress
        
        # Verify SHA256 if provided
        if expected_sha256:
            actual_sha256 = get_file_sha256(destination)
            if actual_sha256 != expected_sha256:
                print(f"  ⚠ SHA256 mismatch!")
                print(f"    Expected: {expected_sha256}")
                print(f"    Got:      {actual_sha256}")
                return False
            else:
                print(f"  ✓ SHA256 verified")
        
        print(f"  ✓ Saved to: {destination}")
        return True
        
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def check_existing_models(base_dir):
    """Check which models already exist."""
    existing = []
    missing = []
    
    for filepath in MODEL_FILES.keys():
        full_path = base_dir / filepath
        if full_path.exists():
            existing.append(filepath)
        else:
            missing.append(filepath)
    
    return existing, missing


def main():
    print("=" * 60)
    print("  Underwater Acoustic Classifier - Model Downloader")
    print("=" * 60)
    
    # Determine base directory
    base_dir = Path(__file__).parent.resolve()
    print(f"\nBase directory: {base_dir}")
    
    # Check existing models
    existing, missing = check_existing_models(base_dir)
    
    print(f"\nModel status:")
    print(f"  ✓ Already downloaded: {len(existing)}")
    print(f"  ✗ Missing: {len(missing)}")
    
    if not missing:
        print("\n✓ All models already downloaded!")
        return
    
    print(f"\nMissing models:")
    for filepath in missing:
        print(f"  - {filepath}")
    
    # Ask user to confirm download
    print(f"\nThis will download {len(missing)} model file(s).")
    response = input("Continue? [y/N]: ").strip().lower()
    
    if response != 'y':
        print("Download cancelled.")
        return
    
    # Download missing models
    print("\n" + "-" * 60)
    success_count = 0
    fail_count = 0
    
    for filepath in missing:
        print(f"\n[{success_count + fail_count + 1}/{len(missing)}] {filepath}")
        
        model_info = MODEL_FILES[filepath]
        destination = base_dir / filepath
        
        if download_file(model_info["url"], destination, model_info.get("sha256")):
            success_count += 1
        else:
            fail_count += 1
    
    # Summary
    print("\n" + "=" * 60)
    print("  Download Summary")
    print("=" * 60)
    print(f"  ✓ Successful: {success_count}")
    print(f"  ✗ Failed: {fail_count}")
    
    if fail_count > 0:
        print("\n⚠ Some downloads failed. Please check the URLs and try again.")
        print("  Make sure you have uploaded models to GitHub Releases.")
    else:
        print("\n✓ All models downloaded successfully!")
        print("  You can now run: python inference.py --help")


def generate_sha256_for_models():
    """Utility function to generate SHA256 hashes for existing models."""
    base_dir = Path(__file__).parent.resolve()
    
    print("Generating SHA256 hashes for existing models...\n")
    
    for filepath in MODEL_FILES.keys():
        full_path = base_dir / filepath
        if full_path.exists():
            sha256 = get_file_sha256(full_path)
            print(f'"{filepath}": "{sha256}",')
        else:
            print(f'# Missing: {filepath}')


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--generate-hashes":
        generate_sha256_for_models()
    else:
        main()
