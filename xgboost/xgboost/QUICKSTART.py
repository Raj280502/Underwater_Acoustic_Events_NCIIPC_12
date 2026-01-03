# ============================================================
# QUICK START GUIDE
# Step-by-step workflow for AI Grand Challenge
# ============================================================

"""
RECOMMENDED WORKFLOW FOR AI GRAND CHALLENGE - PS9

Step 1: Install Dependencies
-----------------------------
pip install -r requirements_advanced.txt

Step 2: Diagnose Your Data (IMPORTANT!)
----------------------------------------
Before training, understand the difference between your training data
and the hackathon test data:

python diagnostic_tool.py \
    --train_dir "D:\12thdataset\raw_data" \
    --test_dir "path\to\hackathon\test\data" \
    --max_train 200 \
    --plots

This will generate:
- diagnostic_report.txt: Key findings and recommendations
- train_analysis.json: Training data statistics
- test_analysis.json: Test data statistics
- diagnostic_plots/: Visual comparisons

READ THE REPORT! It will tell you:
- Is test data noisier than training data?
- Are frequency distributions different?
- What preprocessing adjustments to make?

Step 3: Adjust Training Parameters (if needed)
-----------------------------------------------
Based on diagnostic report, edit advanced_training.py:

If test data is VERY noisy (SNR < 10 dB):
    - Increase alpha in denoise_audio(): alpha=3.0
    - Add more noise augmentation: NOISE_SNR_RANGE = [0, 5, 10, 15]

If minority classes need more help:
    - Increase AUGMENTATION_FACTOR for those classes
    - Example: "Natural Sounds": 30 instead of 20

If you have computation time:
    - Increase n_estimators to 800
    - Increase OVERLAP to 0.6 (more segments)

Step 4: Train Advanced Model
-----------------------------
python advanced_training.py

Expected time: 2-4 hours
Memory: 8-16 GB RAM

Monitor the output:
- Check class distribution after augmentation (should be balanced)
- Check per-class accuracy (all should be >70%)
- Check balanced accuracy (should be >85%)

The model will be saved to: saved_model_advanced/

Step 5: Test on Hackathon Data
-------------------------------
python advanced_inference.py \
    --input "path\to\hackathon\test\data" \
    --output hackathon_predictions.json \
    --n_aug 10

With TTA (n_aug=10), expect ~15 minutes for 60 files.

This creates: hackathon_predictions.json with predictions and confidence scores

Step 6: Analyze Predictions
----------------------------
Open hackathon_predictions.json and check:
- Are predictions distributed across all 4 classes?
- What's the average confidence?
- Are there any "error" entries?

If confidence is low (<60%):
- The model is uncertain
- Test data might be very different from training
- Try training with even more augmentation

Step 7: Submit and Iterate
---------------------------
Submit predictions to hackathon portal.

If results are poor:
1. Check which classes are performing worst
2. Collect more data for those classes if possible
3. Increase augmentation for weak classes
4. Try ensemble with more models
5. Adjust noise reduction parameters

ADVANCED TIPS:
--------------

1. Cross-Validation:
   Instead of single train/test split, use K-fold to ensure robustness

2. Ensemble Multiple Runs:
   Train 3 times with different random seeds, average predictions

3. Hyperparameter Tuning:
   Use GridSearchCV on XGBoost parameters (but it takes time)

4. Feature Selection:
   If training is too slow, use SelectKBest to reduce feature dimension

5. Custom Preprocessing:
   If diagnostic shows specific issues (e.g., all test data has 60Hz hum),
   add bandstop filter at 60Hz before denoising

TROUBLESHOOTING:
----------------

Problem: "MemoryError during training"
Solution: Reduce augmentation factor for Vessels class to 0.5

Problem: "Training too slow"
Solution: Reduce n_estimators to 300, reduce OVERLAP to 0.3

Problem: "Minority class accuracy = 0%"
Solution: Increase augmentation for that class to 40-50×

Problem: "Test predictions all same class"
Solution: Model is overconfident. Increase regularization:
    - gamma=0.3 in XGBoost
    - min_child_weight=5
    - max_depth=5

Problem: "ImportError: No module named 'imbalanced_learn'"
Solution: pip install imbalanced-learn

PERFORMANCE CHECKLIST:
----------------------

Before submitting, ensure:
✓ Balanced accuracy on validation set > 85%
✓ All 4 classes have recall > 70%
✓ F1-macro score > 0.80
✓ Model saves without errors
✓ Inference runs on test data without errors
✓ Predictions include all 4 classes (not just 1-2)
✓ Average confidence > 60%

GOOD LUCK! 🚀

For questions or issues:
- Check README_ADVANCED.md for detailed documentation
- Review diagnostic_report.txt for data-specific insights
- Analyze confusion matrix to identify problematic class pairs
"""

if __name__ == "__main__":
    print(__doc__)
