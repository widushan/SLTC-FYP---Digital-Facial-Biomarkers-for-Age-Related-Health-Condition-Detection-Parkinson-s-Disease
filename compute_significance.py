"""
compute_significance.py

Loads the per-fold accuracy JSON files produced by:
  - train_fusion_v3.py   (MODEL_VARIANT=full)       -> results_full_*.json
  - train_fusion_v3.py   (MODEL_VARIANT=cnn_only)   -> results_cnn_only_*.json
  - train_classical_baselines.py                    -> results_logisticregression.json,
                                                         results_xgboost.json

...and computes, for each baseline vs. the full NeuroVista model:
  - paired t-test on per-fold accuracies
  - Cohen's d (paired) effect size -- important given N=5 folds
  - Bonferroni-corrected significance across the 3 comparisons
  - Wilcoxon signed-rank test as a non-parametric cross-check

Before trusting any p-value, this script checks that every baseline's
`fold_sample_ids` exactly matches NeuroVista's fold-by-fold, since a
paired test is only valid if fold i means the same held-out videos
everywhere.
"""

import json
import glob
import numpy as np
from scipy import stats

ALPHA = 0.05


def load_results(path):
    with open(path) as f:
        return json.load(f)


def check_fold_alignment(reference, other, other_name):
    ref_folds = reference["fold_sample_ids"]
    other_folds = other.get("fold_sample_ids")
    if other_folds is None:
        print(f"  WARNING: '{other_name}' has no fold_sample_ids recorded -- "
              f"cannot verify it used the same folds. Proceed with caution.")
        return
    if len(ref_folds) != len(other_folds):
        raise ValueError(f"'{other_name}' has {len(other_folds)} folds, expected {len(ref_folds)}.")
    for i, (rf, of) in enumerate(zip(ref_folds, other_folds), 1):
        if set(rf) != set(of):
            raise ValueError(
                f"Fold {i} mismatch between NeuroVista and '{other_name}': "
                f"these are NOT the same held-out videos, so the paired test "
                f"below would be invalid. Re-run '{other_name}' with the same "
                f"StratifiedGroupKFold(random_state=42) split on the same sample order."
            )
    print(f"  Fold alignment OK for '{other_name}' (all 5 folds match by sample_id).")


def cohens_d_paired(a, b):
    diffs = np.asarray(a) - np.asarray(b)
    sd = np.std(diffs, ddof=1)
    if sd == 0:
        return float("inf") if np.mean(diffs) != 0 else 0.0
    return float(np.mean(diffs) / sd)


def run_comparisons(neurovista_path, baseline_paths, alpha=ALPHA):
    nv = load_results(neurovista_path)
    nv_acc = np.array(nv["per_fold_accuracy"], dtype=float)
    n_comparisons = len(baseline_paths)
    bonferroni_alpha = alpha / n_comparisons

    print("=" * 70)
    print(f"NeuroVista per-fold accuracy: {nv_acc.tolist()}")
    print(f"N folds = {len(nv_acc)}  |  Bonferroni-corrected alpha = {bonferroni_alpha:.4f}")
    print("=" * 70)

    all_results = {}
    for name, path in baseline_paths.items():
        base = load_results(path)
        base_acc = np.array(base["per_fold_accuracy"], dtype=float)

        print(f"\nChecking fold alignment for {name}...")
        check_fold_alignment(nv, base, name)

        if base_acc.shape != nv_acc.shape:
            raise ValueError(f"'{name}' has {len(base_acc)} folds but NeuroVista has {len(nv_acc)}.")

        diff = nv_acc - base_acc
        mean_diff_pp = float(np.mean(diff)) * 100
        t_stat, p_val = stats.ttest_rel(nv_acc, base_acc)
        d = cohens_d_paired(nv_acc, base_acc)
        try:
            w_stat, w_p = stats.wilcoxon(nv_acc, base_acc)
        except ValueError as e:
            w_stat, w_p = float("nan"), float("nan")
            print(f"  (Wilcoxon skipped: {e})")

        sig_uncorrected = p_val < alpha
        sig_bonferroni = p_val < bonferroni_alpha

        all_results[name] = {
            "mean_diff_pp": mean_diff_pp, "t_stat": float(t_stat), "p_value": float(p_val),
            "cohens_d": d,
            "wilcoxon_stat": None if w_stat != w_stat else float(w_stat),
            "wilcoxon_p": None if w_p != w_p else float(w_p),
            "significant_uncorrected": bool(sig_uncorrected),
            "significant_bonferroni": bool(sig_bonferroni),
        }

        print(f"\n{name}  (per-fold: {base_acc.tolist()})")
        print(f"  Mean difference:      {mean_diff_pp:+.1f} pp")
        print(f"  Paired t-test:        t = {t_stat:.2f}, p = {p_val:.4f}")
        print(f"  Cohen's d (paired):   {d:.2f}")
        if w_stat == w_stat:
            print(f"  Wilcoxon signed-rank: W = {w_stat:.2f}, p = {w_p:.4f}")
        print(f"  Significant at alpha=0.05 (uncorrected): {sig_uncorrected}")
        print(f"  Significant at Bonferroni alpha={bonferroni_alpha:.4f}: {sig_bonferroni}")

    return all_results


if __name__ == "__main__":
    # Adjust these paths to match whatever your two scripts actually produced.
    neurovista_path = "results_full_full_full_pd_healthy.json"  # from train_fusion_v3.py, MODEL_VARIANT=full
    baseline_paths = {
        "CNN-only":            "results_cnn_only_cnn_only_full_pd_healthy.json",
        "Logistic Regression": "results_logisticregression.json",
        "XGBoost":             "results_xgboost.json",
    }
    found = {k: v for k, v in baseline_paths.items() if glob.glob(v)}
    missing = set(baseline_paths) - set(found)
    if missing:
        print(f"Skipping (files not found yet): {sorted(missing)}")
    if found:
        run_comparisons(neurovista_path, found)
    else:
        print("No baseline result files found yet -- run train_fusion_v3.py "
              "(MODEL_VARIANT=cnn_only) and train_classical_baselines.py first.")
