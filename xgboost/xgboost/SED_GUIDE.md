# ============================================================
# SOUND EVENT DETECTION (SED) GUIDE
# Temporal Localization: When sounds occur, not just what
# ============================================================

## 🎯 What's Different?

### Previous Approach (File-level Classification):
- Input: `test_file.wav`
- Output: `"Marine Animals"` (entire file)
- Problem: No temporal information ❌

### **New Approach (Sound Event Detection):**
- Input: `test_file.wav`
- Output:
  ```json
  {
    "audio_id": 1,
    "file_name": "Test_001",
    "duration": 370.0,
    "events": [
      {
        "start_time": 160.0,
        "end_time": 359.0,
        "category_id": 1,  // vessel
        "duration": 199.0,
        "confidence": 0.85
      }
    ]
  }
  ```
- ✅ Detects WHEN each sound occurs!

---

## 📋 Output Format (COCO-style JSON)

Your output will match `gt_annotations.json` format exactly:

```json
{
    "info": {
        "description": "Audio Annotations in COCO-style format",
        "version": "1.0",
        "year": 2025
    },
    "audios": [
        {
            "id": 1,
            "file_name": "Test_001",
            "duration": 370.0
        },
        ...
    ],
    "categories": [
        {"id": 1, "name": "vessel"},
        {"id": 2, "name": "marine_animal"},
        {"id": 3, "name": "natural_sound"},
        {"id": 4, "name": "other_anthropogenic"}
    ],
    "annotations": [
        {
            "id": 1,
            "audio_id": 1,
            "category_id": 1,
            "start_time": 160.0,
            "end_time": 359.0,
            "duration": 199.0,
            "confidence": 0.85
        },
        ...
    ]
}
```

### Key Points:
- ✅ Multiple events per file (e.g., Test_007 has both vessel and anthropogenic)
- ✅ Precise start/end times
- ✅ No "0 to end-of-file" predictions
- ✅ Events can overlap or be sequential

---

## 🚀 How It Works

### 1. **Sliding Window Analysis**

```
Audio file (300 seconds)
|================================|

Sliding windows (2 seconds, 0.5s hop):
[win1]
  [win2]
    [win3]
      [win4]  ...
      
Each window → Features → Prediction
```

- **Window size:** 2.0 seconds
- **Hop size:** 0.5 seconds (75% overlap)
- **Result:** Prediction every 0.5 seconds

### 2. **Per-Window Classification**

Each 2-second window is classified:
- Features extracted (same robust features as before)
- Model predicts: `(class, confidence)`
- Only predictions with `confidence > 0.7` are kept

### 3. **Event Merging**

```
Raw predictions:
[vessel, 0.85] [vessel, 0.90] [vessel, 0.88] ... [vessel, 0.82]
  0-2s           2-4s           4-6s         ...   198-200s

Merged event:
start_time: 0.0, end_time: 200.0, category_id: 1, confidence: 0.86
```

Adjacent windows of same class → merged into single event

---

## 📁 Files Created

### 1. `sound_event_detection_training.py`
**Purpose:** Train the SED model

**Key Features:**
- Window-based training (2-second windows)
- Same robust features as before
- Handles nested subfolders in dataset
- Class-balanced training

**Usage:**
```powershell
python sound_event_detection_training.py
```

**Output:** `saved_model_sed/` folder

---

### 2. `sound_event_detection_inference.py`
**Purpose:** Detect events in test files

**Key Features:**
- Sliding window analysis
- Confidence thresholding
- Event merging (removes spurious detections)
- Outputs COCO-format JSON

**Usage:**
```powershell
python sound_event_detection_inference.py \
    --input "path\to\test\files" \
    --output predictions.json \
    --confidence 0.7
```

**Parameters:**
- `--input`: Directory with test WAV files
- `--output`: Output JSON file (default: `predictions.json`)
- `--confidence`: Detection threshold (default: 0.7)
  - Higher = fewer but more confident detections
  - Lower = more detections but potentially more false positives

---

## ⚙️ Configuration Parameters

### In Training Script:

```python
# Window parameters (temporal resolution)
WINDOW_SIZE = 2.0       # 2-second windows
HOP_SIZE = 0.5          # 0.5-second hop (prediction every 0.5s)

# Detection threshold (used during inference)
ACTIVITY_THRESHOLD = 0.7  # Confidence threshold

# Augmentation (lighter for temporal detection)
AUGMENTATION_FACTOR = {
    "Natural Sounds": 10,
    "Anthropogenic": 10,
    "Vessels": 1,
    "Marine Animals": 4
}
```

### Tuning Guidelines:

**For better temporal resolution:**
```python
HOP_SIZE = 0.25  # Prediction every 0.25s (4x per second)
```

**For more detections (recall):**
```python
ACTIVITY_THRESHOLD = 0.6  # Lower threshold
```
```powershell
--confidence 0.6  # During inference
```

**For fewer false positives (precision):**
```python
ACTIVITY_THRESHOLD = 0.8  # Higher threshold
```

---

## 🎯 Complete Workflow

### Step 1: Train SED Model
```powershell
cd "C:\Users\patle\Desktop\Chapirshild\xgboost\xgboost"
python sound_event_detection_training.py
```

**Expected:**
- Time: 1-2 hours
- Output: `saved_model_sed/` with model, scaler, metadata
- Accuracy: >85% on window-level classification

---

### Step 2: Run Inference on Test Files
```powershell
python sound_event_detection_inference.py \
    --input "path\to\hackathon\test\files" \
    --output hackathon_predictions.json \
    --confidence 0.7
```

**Expected:**
- Time: ~5-10 minutes for 60 files
- Output: `hackathon_predictions.json` in COCO format

---

### Step 3: Validate Output Format

Check that your JSON matches ground truth format:

```powershell
python -c "import json; data=json.load(open('hackathon_predictions.json')); print(f'Files: {len(data[\"audios\"])}, Events: {len(data[\"annotations\"])}')"
```

Should output:
```
Files: 60, Events: XX
```

---

## 📊 Expected Results

### Ground Truth Analysis:

Looking at `gt_annotations.json`:
- **60 files total**
- **80 events total**
- **Average:** 1.33 events per file
- **Some files have 2-3 events** (e.g., Test_007, Test_012)

### Your Model Should:
- ✅ Detect 50-70 events (depending on confidence threshold)
- ✅ Capture major events (long-duration sounds)
- ✅ Have accurate start/end times (±2-3 seconds)
- ✅ Identify correct category

### Performance Metrics:

**Temporal IoU (Intersection over Union):**
```
IoU = (Overlap duration) / (Union duration)
```

For a "correct" detection:
- IoU > 0.5 with ground truth
- Correct category

**Expected:**
- **Recall:** 60-80% (finds most events)
- **Precision:** 70-85% (few false positives)
- **F1-Score:** 65-80%

---

## 🔧 Troubleshooting

### Issue 1: Too many short events (< 5 seconds)

**Problem:** Model detecting lots of brief, spurious events

**Solution 1:** Increase confidence threshold
```powershell
--confidence 0.8
```

**Solution 2:** Increase minimum event duration in `sound_event_detection_inference.py`:
```python
# Line ~250
events = merge_adjacent_events(events, min_gap=1.0, min_duration=5.0)  # 5 seconds minimum
```

---

### Issue 2: Missing events (low recall)

**Problem:** Model not detecting many ground truth events

**Solution 1:** Lower confidence threshold
```powershell
--confidence 0.6
```

**Solution 2:** Reduce minimum event duration
```python
events = merge_adjacent_events(events, min_gap=1.0, min_duration=0.5)
```

**Solution 3:** Increase temporal resolution
```python
HOP_SIZE = 0.25  # More frequent predictions
```

---

### Issue 3: Start/end times way off

**Problem:** Detected events don't align with ground truth

**Solution 1:** Use smaller windows for better temporal resolution
```python
WINDOW_SIZE = 1.0  # 1-second windows
HOP_SIZE = 0.25    # 0.25-second hop
```

**Solution 2:** Disable smoothing (if it's over-smoothing)
```python
# In inference script, line ~320
if use_smoothing:
    # window_predictions = smooth_predictions(window_predictions, filter_size=3)  # Comment out
    pass
```

---

### Issue 4: Events extend to end of file

**Problem:** Events detected as "0 to duration"

**Cause:** Low energy silence not being detected

**Solution:** Add silence detection
```python
# In extract_window_features, add:
energy = np.sum(y ** 2)
if energy < 0.001:  # Very low energy = silence
    return None  # Skip this window
```

---

## 📈 Improving Performance

### 1. **Two-Stage Detection**

Train separate models:
- **Stage 1:** Binary "sound vs silence" detector
- **Stage 2:** Multi-class classifier (only on sound windows)

This prevents classifying silent regions.

### 2. **Post-Processing Rules**

```python
# Remove very short events
events = [e for e in events if e[1] - e[0] >= 3.0]  # Min 3 seconds

# Remove low-energy events
# (add energy check during detection)
```

### 3. **Ensemble Temporal Predictions**

Run inference with different window sizes:
- 1.0s windows
- 2.0s windows
- 3.0s windows

Merge predictions using voting.

### 4. **Activity Detection First**

Use energy-based activity detection to find "active" regions, then classify only those regions.

---

## 🎓 Understanding the Parameters

### Window Size vs Temporal Resolution

| Window Size | Temporal Resolution | Use Case |
|-------------|-------------------|----------|
| 0.5s | Very high | Short transient sounds (clicks) |
| 1.0s | High | General purpose |
| 2.0s | Medium | Default (good balance) |
| 5.0s | Low | Long continuous sounds |

### Hop Size vs Computation

| Hop Size | Overlap | Predictions/sec | Computation |
|----------|---------|-----------------|-------------|
| 0.25s | 87.5% | 4 | High |
| 0.5s | 75% | 2 | Medium ✅ |
| 1.0s | 50% | 1 | Low |

### Confidence Threshold vs Precision/Recall

| Threshold | Recall | Precision | Use When |
|-----------|--------|-----------|----------|
| 0.5 | High | Low | Need to find everything |
| 0.7 | Medium ✅ | Medium ✅ | Balanced (default) |
| 0.9 | Low | High | Need very confident predictions |

---

## 📊 Evaluation (After Hackathon Feedback)

If you get ground truth results back, evaluate with:

```python
def calculate_temporal_metrics(pred_events, gt_events):
    """
    Calculate temporal detection metrics
    
    Args:
        pred_events: [(start, end, category_id), ...]
        gt_events: [(start, end, category_id), ...]
    
    Returns:
        recall, precision, f1
    """
    matched_gt = 0
    total_gt = len(gt_events)
    total_pred = len(pred_events)
    
    for gt_start, gt_end, gt_cat in gt_events:
        for pred_start, pred_end, pred_cat in pred_events:
            # Same category?
            if pred_cat == gt_cat:
                # Calculate IoU
                overlap_start = max(gt_start, pred_start)
                overlap_end = min(gt_end, pred_end)
                overlap = max(0, overlap_end - overlap_start)
                
                union_start = min(gt_start, pred_start)
                union_end = max(gt_end, pred_end)
                union = union_end - union_start
                
                iou = overlap / union if union > 0 else 0
                
                # Match if IoU > 0.5
                if iou > 0.5:
                    matched_gt += 1
                    break
    
    recall = matched_gt / total_gt if total_gt > 0 else 0
    precision = matched_gt / total_pred if total_pred > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return recall, precision, f1
```

---

## 🏆 Success Criteria

Your submission is good if:

✅ **Format:** JSON matches COCO format exactly
✅ **Coverage:** Events detected in most files (50+/60)
✅ **Temporal accuracy:** Start/end times within ±5 seconds of ground truth
✅ **Category accuracy:** >70% correct category
✅ **No full-file detections:** No "0 to end" events
✅ **Multiple events:** Some files have 2+ events where appropriate

---

## 🚀 Quick Start Commands

```powershell
# 1. Train SED model
python sound_event_detection_training.py

# 2. Run inference
python sound_event_detection_inference.py \
    --input "path\to\test\files" \
    --output predictions.json \
    --confidence 0.7

# 3. Check output
python -c "import json; d=json.load(open('predictions.json')); print(f'Events: {len(d[\"annotations\"])}')"
```

---

## 📝 Key Differences from Simple Classification

| Aspect | Simple Classification | Sound Event Detection |
|--------|----------------------|----------------------|
| Input | Entire file | Sliding windows |
| Output | Single label | Time-stamped events |
| Training | File-level labels | Window-level labels |
| Inference | One prediction | Many predictions → merged |
| Format | Class name | COCO JSON |
| Temporal info | ❌ No | ✅ Yes (start/end) |

---

**You now have a complete Sound Event Detection system that outputs temporal localizations in the required format! 🎯**
