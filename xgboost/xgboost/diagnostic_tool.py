# ============================================================
# DIAGNOSTIC TOOL - Analyze Distribution Shift
# Compare training data vs test data characteristics
# ============================================================

import os
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm
import json
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


# ============================================================
# AUDIO ANALYSIS
# ============================================================

def compute_snr(y):
    """
    Estimate Signal-to-Noise Ratio
    Assumes first and last 1 second are noise
    """
    if len(y) < 3 * 16000:
        return None
    
    # Estimate noise from start and end
    noise_segment = np.concatenate([y[:16000], y[-16000:]])
    noise_power = np.mean(noise_segment ** 2)
    
    # Signal from middle
    signal_segment = y[len(y)//4: 3*len(y)//4]
    signal_power = np.mean(signal_segment ** 2)
    
    if noise_power == 0:
        return None
    
    snr = 10 * np.log10(signal_power / noise_power)
    return snr


def analyze_audio_file(file_path, sr=22050):
    """
    Extract diagnostic metrics from audio file
    """
    try:
        y, _ = librosa.load(file_path, sr=sr, mono=True, duration=30)  # Max 30s for speed
        
        # Basic stats
        duration = len(y) / sr
        rms = np.sqrt(np.mean(y ** 2))
        peak = np.max(np.abs(y))
        
        # SNR estimate
        snr = compute_snr(y)
        
        # Spectral characteristics
        D = np.abs(librosa.stft(y))
        freqs = librosa.fft_frequencies(sr=sr)
        
        # Power spectrum
        power_spectrum = np.mean(D ** 2, axis=1)
        
        # Dominant frequency bands
        low_freq_power = np.sum(power_spectrum[freqs < 1000])
        mid_freq_power = np.sum(power_spectrum[(freqs >= 1000) & (freqs < 5000)])
        high_freq_power = np.sum(power_spectrum[freqs >= 5000])
        
        total_power = low_freq_power + mid_freq_power + high_freq_power
        
        if total_power > 0:
            low_ratio = low_freq_power / total_power
            mid_ratio = mid_freq_power / total_power
            high_ratio = high_freq_power / total_power
        else:
            low_ratio = mid_ratio = high_ratio = 0
        
        # Spectral centroid
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        mean_centroid = np.mean(centroid)
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        mean_zcr = np.mean(zcr)
        
        return {
            'file': str(file_path),
            'duration': duration,
            'rms': float(rms),
            'peak': float(peak),
            'snr': float(snr) if snr is not None else None,
            'low_freq_ratio': float(low_ratio),
            'mid_freq_ratio': float(mid_ratio),
            'high_freq_ratio': float(high_ratio),
            'spectral_centroid': float(mean_centroid),
            'zero_crossing_rate': float(mean_zcr),
            'success': True
        }
    
    except Exception as e:
        return {
            'file': str(file_path),
            'error': str(e),
            'success': False
        }


def analyze_directory(directory, max_files=None, sr=22050):
    """
    Analyze all audio files in directory
    """
    audio_files = list(Path(directory).rglob("*.wav")) + list(Path(directory).rglob("*.WAV"))
    
    if max_files:
        audio_files = audio_files[:max_files]
    
    print(f"Analyzing {len(audio_files)} files from {directory}...")
    
    results = []
    for file_path in tqdm(audio_files, desc="Processing"):
        result = analyze_audio_file(file_path, sr=sr)
        results.append(result)
    
    return results


# ============================================================
# STATISTICAL COMPARISON
# ============================================================

def compare_distributions(train_results, test_results):
    """
    Compare statistical distributions between train and test
    """
    # Extract successful results
    train_valid = [r for r in train_results if r.get('success', False)]
    test_valid = [r for r in test_results if r.get('success', False)]
    
    print("\n" + "="*60)
    print("DISTRIBUTION COMPARISON")
    print("="*60)
    
    metrics = ['rms', 'peak', 'snr', 'low_freq_ratio', 'mid_freq_ratio', 
               'high_freq_ratio', 'spectral_centroid', 'zero_crossing_rate']
    
    comparisons = {}
    
    for metric in metrics:
        train_values = [r[metric] for r in train_valid if r.get(metric) is not None]
        test_values = [r[metric] for r in test_valid if r.get(metric) is not None]
        
        if len(train_values) == 0 or len(test_values) == 0:
            continue
        
        train_mean = np.mean(train_values)
        train_std = np.std(train_values)
        test_mean = np.mean(test_values)
        test_std = np.std(test_values)
        
        # Statistical test (Kolmogorov-Smirnov test)
        ks_stat, p_value = stats.ks_2samp(train_values, test_values)
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt((train_std**2 + test_std**2) / 2)
        cohens_d = (test_mean - train_mean) / pooled_std if pooled_std > 0 else 0
        
        comparisons[metric] = {
            'train_mean': train_mean,
            'train_std': train_std,
            'test_mean': test_mean,
            'test_std': test_std,
            'ks_statistic': ks_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'significant': p_value < 0.05
        }
        
        print(f"\n{metric.upper().replace('_', ' ')}:")
        print(f"  Train: {train_mean:.4f} ± {train_std:.4f}")
        print(f"  Test:  {test_mean:.4f} ± {test_std:.4f}")
        print(f"  KS statistic: {ks_stat:.4f}, p-value: {p_value:.4f}")
        print(f"  Cohen's d: {cohens_d:.4f}")
        
        if comparisons[metric]['significant']:
            print(f"  ⚠️  SIGNIFICANT DIFFERENCE (p < 0.05)")
            if abs(cohens_d) > 0.8:
                print(f"  ⚠️  LARGE EFFECT SIZE (|d| > 0.8)")
        else:
            print(f"  ✓  No significant difference")
    
    return comparisons


def generate_diagnostic_report(train_results, test_results, output_file='diagnostic_report.txt'):
    """
    Generate comprehensive diagnostic report
    """
    comparisons = compare_distributions(train_results, test_results)
    
    with open(output_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("DIAGNOSTIC REPORT: TRAIN vs TEST DATA\n")
        f.write("="*60 + "\n\n")
        
        # Summary
        train_valid = [r for r in train_results if r.get('success', False)]
        test_valid = [r for r in test_results if r.get('success', False)]
        
        f.write(f"Training files analyzed: {len(train_valid)}\n")
        f.write(f"Test files analyzed: {len(test_valid)}\n\n")
        
        # Key findings
        f.write("KEY FINDINGS:\n")
        f.write("-"*60 + "\n\n")
        
        significant_diffs = [k for k, v in comparisons.items() if v['significant']]
        
        if significant_diffs:
            f.write(f"⚠️  {len(significant_diffs)} metrics show significant differences:\n\n")
            
            for metric in significant_diffs:
                comp = comparisons[metric]
                f.write(f"{metric.upper().replace('_', ' ')}:\n")
                f.write(f"  Train: {comp['train_mean']:.4f} ± {comp['train_std']:.4f}\n")
                f.write(f"  Test:  {comp['test_mean']:.4f} ± {comp['test_std']:.4f}\n")
                f.write(f"  Difference: {comp['test_mean'] - comp['train_mean']:.4f}\n")
                f.write(f"  Effect size (Cohen's d): {comp['cohens_d']:.4f}\n")
                
                # Interpretation
                if metric == 'snr' and comp['test_mean'] < comp['train_mean']:
                    f.write(f"  → Test data is NOISIER than training data\n")
                elif metric in ['low_freq_ratio', 'mid_freq_ratio', 'high_freq_ratio']:
                    f.write(f"  → Frequency distribution differs between train/test\n")
                elif metric == 'spectral_centroid':
                    if comp['test_mean'] > comp['train_mean']:
                        f.write(f"  → Test data has more high-frequency content\n")
                    else:
                        f.write(f"  → Test data has more low-frequency content\n")
                
                f.write("\n")
        else:
            f.write("✓ No significant differences detected\n\n")
        
        # Recommendations
        f.write("\n" + "="*60 + "\n")
        f.write("RECOMMENDATIONS:\n")
        f.write("="*60 + "\n\n")
        
        if 'snr' in comparisons and comparisons['snr']['test_mean'] < comparisons['snr']['train_mean'] - 5:
            f.write("1. Test data has significantly lower SNR (noisier)\n")
            f.write("   → Increase noise augmentation during training\n")
            f.write("   → Use more aggressive denoising (alpha=3.0)\n")
            f.write("   → Enable TTA during inference\n\n")
        
        if any(metric in significant_diffs for metric in ['low_freq_ratio', 'mid_freq_ratio', 'high_freq_ratio']):
            f.write("2. Frequency distribution differs\n")
            f.write("   → Adjust frequency band features\n")
            f.write("   → Use more frequency-invariant features\n")
            f.write("   → Apply frequency-based augmentation\n\n")
        
        if 'spectral_centroid' in significant_diffs:
            f.write("3. Spectral characteristics differ\n")
            f.write("   → Domain shift detected\n")
            f.write("   → Increase augmentation diversity\n")
            f.write("   → Consider transfer learning\n\n")
        
        f.write("4. General recommendations:\n")
        f.write("   → Use the advanced_training.py script\n")
        f.write("   → Enable TTA during inference (--n_aug 10)\n")
        f.write("   → Monitor per-class performance\n")
    
    print(f"\nDiagnostic report saved to: {output_file}")


# ============================================================
# VISUALIZATIONS
# ============================================================

def plot_comparisons(train_results, test_results, output_dir='diagnostic_plots'):
    """
    Create comparison plots
    """
    os.makedirs(output_dir, exist_ok=True)
    
    train_valid = [r for r in train_results if r.get('success', False)]
    test_valid = [r for r in test_results if r.get('success', False)]
    
    metrics = ['rms', 'snr', 'spectral_centroid', 'low_freq_ratio', 'mid_freq_ratio', 'high_freq_ratio']
    
    for metric in metrics:
        train_values = [r[metric] for r in train_valid if r.get(metric) is not None]
        test_values = [r[metric] for r in test_valid if r.get(metric) is not None]
        
        if len(train_values) == 0 or len(test_values) == 0:
            continue
        
        plt.figure(figsize=(10, 6))
        
        # Histograms
        plt.hist(train_values, bins=30, alpha=0.5, label='Training', density=True, color='blue')
        plt.hist(test_values, bins=30, alpha=0.5, label='Test', density=True, color='red')
        
        plt.xlabel(metric.replace('_', ' ').title())
        plt.ylabel('Density')
        plt.title(f'Distribution Comparison: {metric.replace("_", " ").title()}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        output_path = os.path.join(output_dir, f'{metric}_comparison.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"Plots saved to: {output_dir}/")


# ============================================================
# MAIN
# ============================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Diagnostic tool for train/test distribution comparison")
    parser.add_argument('--train_dir', type=str, required=True, help='Training data directory')
    parser.add_argument('--test_dir', type=str, required=True, help='Test data directory')
    parser.add_argument('--max_train', type=int, default=200, help='Max training files to analyze')
    parser.add_argument('--max_test', type=int, default=None, help='Max test files to analyze')
    parser.add_argument('--output', type=str, default='diagnostic_report.txt', help='Output report file')
    parser.add_argument('--plots', action='store_true', help='Generate comparison plots')
    
    args = parser.parse_args()
    
    print("="*60)
    print("DIAGNOSTIC TOOL - Distribution Analysis")
    print("="*60)
    
    # Analyze training data
    print(f"\n[1/3] Analyzing training data from: {args.train_dir}")
    train_results = analyze_directory(args.train_dir, max_files=args.max_train)
    
    # Analyze test data
    print(f"\n[2/3] Analyzing test data from: {args.test_dir}")
    test_results = analyze_directory(args.test_dir, max_files=args.max_test)
    
    # Generate report
    print(f"\n[3/3] Generating diagnostic report...")
    generate_diagnostic_report(train_results, test_results, output_file=args.output)
    
    # Save raw results
    with open('train_analysis.json', 'w') as f:
        json.dump(train_results, f, indent=4)
    print("Training analysis saved to: train_analysis.json")
    
    with open('test_analysis.json', 'w') as f:
        json.dump(test_results, f, indent=4)
    print("Test analysis saved to: test_analysis.json")
    
    # Generate plots if requested
    if args.plots:
        print("\nGenerating comparison plots...")
        plot_comparisons(train_results, test_results)
    
    print("\n" + "="*60)
    print("DIAGNOSTIC COMPLETE")
    print("="*60)
    print(f"\nNext steps:")
    print(f"1. Review {args.output} for key findings")
    print(f"2. Follow recommendations in the report")
    print(f"3. Adjust training script parameters accordingly")
    print(f"4. Re-train with advanced_training.py")


if __name__ == "__main__":
    main()
