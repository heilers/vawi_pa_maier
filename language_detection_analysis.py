"""
Language Detection Analysis Module

Statistical analysis and evaluation of 5 language detection models.
Includes accuracy metrics, confusion matrices, reliability plots, and McNemar tests.
"""

import os
import sys
import math
import json
import numpy as np
import pandas as pd
import platform
import importlib

from sklearn.metrics import confusion_matrix
from itertools import combinations

# Set random seed for reproducible bootstrap sampling and consistent results
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Fixed target labels (only these 6 languages are included in macro metrics)
TARGET_LABELS = ["de", "en", "es", "fr", "it", "tr"]

# Reproducible seeds per model (instead of hash(m))
SEED_MAP = {"lingua": 410, "fasttext": 411, "langdetect": 412, "langid": 413, "cld3": 414}

# Uniform bin edges for calibration (0..1 in 10 bins)
BIN_EDGES = np.linspace(0.0, 1.0, 11)

# Optional: statsmodels for McNemar
try:
    from statsmodels.stats.contingency_tables import mcnemar
except Exception as e:
    mcnemar = None

# Matplotlib
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# scikit-learn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)


# -----------------------------
# Utility & Core Computations
# -----------------------------

# Define the language detection models to be evaluated
MODELS = ["lingua", "fasttext", "langdetect", "langid", "cld3"]


def normalize_lang(s):
    """
    Normalizes language codes to lowercase strings for consistent comparison.
    """
    if pd.isna(s):
        return np.nan
    return str(s).strip().lower()

def compute_metrics(y_true, y_pred):
    """
    Accuracy + Macro-Precision/Recall/F1 exclusively over the fixed target label set.
    Predictions outside {de,en,es,fr,it,tr} count as errors, but are not averaged
    as separate classes.
    """
    mask = (~pd.isna(y_true)) & (~pd.isna(y_pred))
    yt = pd.Series(y_true)[mask].astype(str)
    yp = pd.Series(y_pred)[mask].astype(str)

    if len(yt) == 0:
        return {"accuracy": np.nan, "precision_macro": np.nan, "recall_macro": np.nan, "f1_macro": np.nan, "n": 0}

    return {
        "accuracy": accuracy_score(yt, yp),
        "precision_macro": precision_score(yt, yp, average='macro', labels=TARGET_LABELS, zero_division=0),
        "recall_macro":    recall_score(yt, yp,    average='macro', labels=TARGET_LABELS, zero_division=0),
        "f1_macro":        f1_score(yt, yp,        average='macro', labels=TARGET_LABELS, zero_division=0),
        "n": int(len(yt)),
    }




def wilson_confidence_interval(successes, n, alpha=0.05):
    """
    Calculate Wilson confidence interval for accuracy/proportion.
    
    Args:
        successes (int): Number of successful predictions
        n (int): Total number of predictions
        alpha (float): Significance level (default 0.05 for 95% CI)
    
    Returns:
        tuple: (lower_bound, upper_bound) of the confidence interval
    """
    if n == 0:
        return (np.nan, np.nan)
    
    p = successes / n
    z = 1.96  # 95% confidence level
    
    # Wilson score interval formula
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denominator
    
    lower = max(0, center - margin)
    upper = min(1, center + margin)
    
    return (float(lower), float(upper))


def bootstrap_ci(y_true, y_pred, n_boot=2000, random_state=RANDOM_STATE):
    """
    95% confidence intervals via stratified bootstrap per true class over the fixed target label set.
    """
    yt = pd.Series(y_true)
    yp = pd.Series(y_pred)
    mask = (~yt.isna()) & (~yp.isna())
    yt = yt[mask].astype(str).reset_index(drop=True)
    yp = yp[mask].astype(str).reset_index(drop=True)

    if len(yt) == 0:
        return {k: (np.nan, np.nan) for k in ["accuracy","precision_macro","recall_macro","f1_macro"]}

    rng = np.random.RandomState(random_state)

    # Indices per target class (can be empty if not present in split)
    idx_by_class = {lab: np.where(yt.values == lab)[0] for lab in TARGET_LABELS}
    size_by_class = {lab: len(idx_by_class[lab]) for lab in TARGET_LABELS}

    pres = np.empty(n_boot); recs = np.empty(n_boot); f1s = np.empty(n_boot)

    for i in range(n_boot):
        # Resampling per available class, empty classes are skipped
        boot_parts = [
            rng.choice(idx_by_class[lab], size=size_by_class[lab], replace=True)
            for lab in TARGET_LABELS if size_by_class[lab] > 0
        ]
        boot_idx = np.concatenate(boot_parts)
        yts = yt.iloc[boot_idx].values
        yps = yp.iloc[boot_idx].values

        pres[i] = precision_score(yts, yps, average='macro', labels=TARGET_LABELS, zero_division=0)
        recs[i] = recall_score(yts, yps,    average='macro', labels=TARGET_LABELS, zero_division=0)
        f1s[i]  = f1_score(yts, yps,        average='macro', labels=TARGET_LABELS, zero_division=0)

    def ci(a): return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    
    # Use Wilson confidence interval for accuracy
    n_correct = int(np.sum(yt.values == yp.values))
    n_total = len(yt)
    accuracy_ci = wilson_confidence_interval(n_correct, n_total)
    
    return {"accuracy": accuracy_ci, "precision_macro": ci(pres), "recall_macro": ci(recs), "f1_macro": ci(f1s)}





def ensure_dirs(out_dir):
    plot_dir = os.path.join(out_dir, "plots");
    conf_dir = os.path.join(plot_dir, "confusion")
    rel_dir  = os.path.join(plot_dir, "reliability")
    csv_dir = os.path.join(out_dir, "csv")
    csv_conf_dir = os.path.join(csv_dir, "confusion")
    csv_rel_dir = os.path.join(csv_dir, "reliability")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(conf_dir, exist_ok=True)
    os.makedirs(rel_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(csv_conf_dir, exist_ok=True)
    os.makedirs(csv_rel_dir, exist_ok=True)
    return plot_dir, conf_dir, rel_dir, csv_dir, csv_conf_dir, csv_rel_dir

def plot_confusion(cm, labels, title, outpath):
    plt.figure(figsize=(8, 6))
    ax = plt.gca()
    im = ax.imshow(cm, aspect='auto')
    ax.set_title(title, fontsize=14, pad=15)
    ax.set_xlabel("Vorhergesagt", fontsize=12)
    ax.set_ylabel("Tatsächlich", fontsize=12)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    cbar = plt.colorbar(im)
    cbar.ax.set_ylabel('Anteil', rotation=270, labelpad=15, fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches='tight')
    plt.close()

def plot_confusion_combined(confusion_data, outpath):
    """
    Creates a combined confusion matrix plot with 3x2 layout (2 plots per row).
    Uses double font sizes since the plot is 2x wider than individual plots,
    ensuring consistent appearance when both are scaled to same width in Word documents.
    
    Args:
        confusion_data (list): List of tuples (cm, labels, title) for each model
        outpath (str): Output path for the combined plot
    """
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    
    # Flatten axes for easier indexing
    axes_flat = axes.flatten()
    
    for i, (cm, labels, title) in enumerate(confusion_data):
        if i >= 5:  # Safety check for maximum 5 models
            break
            
        ax = axes_flat[i]
        im = ax.imshow(cm, aspect='auto')
        
        # Set title with double font size (28pt vs 14pt) for proportional scaling
        ax.set_title(title, fontsize=28, pad=30)
        
        # Set axis labels with double font size (24pt vs 12pt) for proportional scaling
        ax.set_xlabel("Vorhergesagt", fontsize=24)
        ax.set_ylabel("Tatsächlich", fontsize=24)
        
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        
        # Set tick labels with double font size (20pt vs 10pt) for proportional scaling
        ax.set_xticklabels(labels, rotation=90, fontsize=20)
        ax.set_yticklabels(labels, fontsize=20)
        
        # Add colorbar for each subplot with double font size (20pt vs 10pt, 18pt vs 9pt)
        cbar = plt.colorbar(im, ax=ax)
        cbar.ax.set_ylabel('Anteil', rotation=270, labelpad=30, fontsize=20)
        cbar.ax.tick_params(labelsize=18)
    
    # Hide the 6th subplot (bottom right) since we only have 5 models
    axes_flat[5].set_visible(False)
    
    # Add more space between plots with manual spacing control
    plt.subplots_adjust(hspace=0.6, wspace=0.3)
    plt.savefig(outpath, dpi=200, bbox_inches='tight')
    plt.close()

def plot_accuracy_bars(merged_df, outpath):
    """
    Creates a bar chart showing accuracy with 95% confidence intervals as error bars.
    This is more appropriate than boxplots for displaying point estimates with uncertainty.
    """
    plt.figure(figsize=(8, 6))
    
    models = merged_df["model"].tolist()
    accuracies = merged_df["accuracy"].tolist()
    
    # Calculate error bar sizes (asymmetric)
    ci_lowers = []
    ci_uppers = []
    
    for _, row in merged_df.iterrows():
        accuracy = row["accuracy"]
        ci_lower, ci_upper = row["accuracy_ci"]
        ci_lowers.append(accuracy - ci_lower)  # Distance below point estimate
        ci_uppers.append(ci_upper - accuracy)  # Distance above point estimate
    
    # Create positions for bars
    positions = range(len(models))
    
    # Create bar chart with error bars
    bars = plt.bar(positions, accuracies, 
                   yerr=[ci_lowers, ci_uppers], 
                   capsize=5,
                   color='lightblue', alpha=0.7, edgecolor='navy', linewidth=1.2,
                   error_kw={'capthick': 2})
    
    plt.xlabel("Modell", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.title("Gesamtgenauigkeit pro Modell (95% KI)", fontsize=14, pad=15)
    plt.xticks(positions, models, fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Set y-axis limits to better show the data range
    y_min = min(min(merged_df["accuracy"]) - max(ci_lowers), 0.5) - 0.02
    y_max = max(max(merged_df["accuracy"]) + max(ci_uppers), 1.0) + 0.02
    plt.ylim(y_min, y_max)
    
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches='tight')
    plt.close()

def plot_accuracy_by_status(status_df, outpath):
    plt.figure(figsize=(8, 6))
    for m in status_df["model"].unique():
        sdf = status_df[status_df["model"]==m]
        plt.plot(sdf["status"], sdf["accuracy"], marker='o', label=m)
    plt.xlabel("Konsensstufe", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.title("Genauigkeit nach Konsensstufe", fontsize=14, pad=15)
    plt.legend(fontsize=10)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches='tight')
    plt.close()

def plot_reliability(bin_centers, empirical_acc, title, outpath):
    plt.figure(figsize=(8, 6))
    plt.plot([0,1],[0,1], linestyle='--', label='ideale Kalibrierung')
    plt.scatter(bin_centers, empirical_acc, label='empirisch (binweise)')
    plt.xlabel("Vorhergesagte Wahrscheinlichkeit", fontsize=12)
    plt.ylabel("Empirische Trefferquote", fontsize=12)
    plt.title(title, fontsize=14, pad=15)
    plt.legend(fontsize=10)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlim(0,1)
    plt.ylim(0,1)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200, bbox_inches='tight')
    plt.close()

def plot_reliability_combined(reliability_data, outpath):
    """
    Creates a combined reliability plot with 3x2 layout (2 plots per row).
    Uses double font sizes since the plot is 2x wider than individual plots,
    ensuring consistent appearance when both are scaled to same width in Word documents.
    
    Args:
        reliability_data (list): List of tuples (bin_centers, empirical_acc, title) for each model
        outpath (str): Output path for the combined plot
    """
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    
    # Flatten axes for easier indexing
    axes_flat = axes.flatten()
    
    for i, (bin_centers, empirical_acc, title) in enumerate(reliability_data):
        if i >= 5:  # Safety check for maximum 5 models
            break
            
        ax = axes_flat[i]
        
        # Plot ideal calibration line (diagonal) with double thickness
        ax.plot([0,1],[0,1], linestyle='--', label='ideale Kalibrierung', linewidth=2)
        
        # Plot empirical reliability points with larger markers
        ax.scatter(bin_centers, empirical_acc, label='empirisch (binweise)', s=100)
        
        # Set title with double font size (28pt vs 14pt) for proportional scaling
        ax.set_title(title, fontsize=28, pad=30)
        
        # Set axis labels with double font size (24pt vs 12pt) for proportional scaling
        ax.set_xlabel("Vorhergesagte Wahrscheinlichkeit", fontsize=24)
        ax.set_ylabel("Empirische Trefferquote", fontsize=24)
        
        # Set tick labels with double font size (20pt vs 10pt) for proportional scaling
        ax.tick_params(axis='both', which='major', labelsize=20)
        
        # Set axis limits
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        # Add legend with double font size (20pt vs 10pt) for proportional scaling
        ax.legend(fontsize=20)
    
    # Hide the 6th subplot (bottom right) since we only have 5 models
    axes_flat[5].set_visible(False)
    
    # Add more space between plots with manual spacing control
    plt.subplots_adjust(hspace=0.6, wspace=0.3)
    plt.savefig(outpath, dpi=200, bbox_inches='tight')
    plt.close()

def compute_calibration_metrics(bin_centers, empirical_acc, counts=None, weighted=True):
    """
    ECE according to standard: Σ (n_i/N) * |acc_i - conf_i|, where conf_i = bin_center.
    Additionally: (un)weighted proportions of over-/underconfident bins and total count.
    """
    import numpy as np

    bin_centers = np.asarray(bin_centers, dtype=float)
    empirical_acc = np.asarray(empirical_acc, dtype=float)
    if counts is None:
        counts = np.ones_like(bin_centers, dtype=float)
    else:
        counts = np.asarray(counts, dtype=float)

    # Expected Calibration Error
    weights = counts / counts.sum() if (weighted and counts.sum() > 0) else np.ones_like(counts) / len(counts)
    average_deviation = float(np.sum(weights * np.abs(empirical_acc - bin_centers)))

    # Over-/underconfidence (as bin proportion, unweighted - as before)
    overconfident_bins = int(np.sum(bin_centers > empirical_acc))
    underconfident_bins = int(np.sum(bin_centers < empirical_acc))
    total_bins = int(len(bin_centers))

    proportion_overconfident = float(overconfident_bins / total_bins) if total_bins > 0 else 0.0
    proportion_underconfident = float(underconfident_bins / total_bins) if total_bins > 0 else 0.0

    return {
        "average_deviation": average_deviation,
        "overconfident_bins": overconfident_bins,
        "underconfident_bins": underconfident_bins,
        "proportion_overconfident": proportion_overconfident,
        "proportion_underconfident": proportion_underconfident,
        "total_bins": total_bins
    }



def main():
    # Hardcoded variables (previously parsed from command line arguments)
    csv_path = "data/vawi_pa_maier_dataset.csv"
    out_dir = "results"
    n_boot = 2000

    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "sklearn": importlib.import_module("sklearn").__version__,
        "statsmodels": (importlib.import_module("statsmodels").__version__
                        if mcnemar is not None else None),
        "RANDOM_STATE": RANDOM_STATE,
        "BIN_EDGES": BIN_EDGES.tolist(),
        "MODELS": MODELS,
    }
    with open(os.path.join(out_dir, "software_versions.json"), "w", encoding="utf-8") as f:
        json.dump(versions, f, ensure_ascii=False, indent=2)


    plot_dir, conf_dir, rel_dir, csv_dir, csv_conf_dir, csv_rel_dir = ensure_dirs(out_dir)

    df = pd.read_csv(csv_path)

    # Normalize and coerce types
    df['final_language'] = df['final_language'].apply(normalize_lang)
    for m in MODELS:
        pred_col = f"{m}_language"
        prob_col = f"{m}_language_probability"
        if pred_col in df.columns:
            df[pred_col] = df[pred_col].apply(normalize_lang)
        if prob_col in df.columns:
            df[prob_col] = pd.to_numeric(df[prob_col], errors='coerce')

    # Filter valid gold
    df_valid = df.dropna(subset=['final_language']).copy()

    # Status as int
    if 'final_language_status' in df_valid.columns:
        df_valid['final_language_status'] = pd.to_numeric(df_valid['final_language_status'], errors='coerce').astype('Int64')

    # Labels
    labels = sorted(df_valid['final_language'].dropna().unique().tolist())

    # -------- Overall metrics + CIs
    overall_rows = []
    overall_ci_rows = []
    for m in MODELS:
        pred_col = f"{m}_language"
        y_true = df_valid['final_language']
        y_pred = df_valid[pred_col]
        
        # Apply the same filtering for both point estimates and confidence intervals
        mask = (~pd.isna(y_true)) & (~pd.isna(y_pred))
        y_true_filtered = y_true[mask]
        y_pred_filtered = y_pred[mask]
        
        # Compute metrics on filtered data
        metrics = compute_metrics(y_true_filtered, y_pred_filtered)
        overall_rows.append({"model": m, **metrics})
        
        # Compute confidence intervals on the same filtered data
        cis = bootstrap_ci(y_true_filtered, y_pred_filtered, n_boot=n_boot, random_state=SEED_MAP[m])
        overall_ci_rows.append({"model": m, **{f"{k}_ci": v for k, v in cis.items()}})

    overall_df = pd.DataFrame(overall_rows)
    overall_ci_df = pd.DataFrame(overall_ci_rows)

    def fmt_ci(point, ci_tup):
        if (isinstance(point, float) and math.isnan(point)) or ci_tup is None:
            return ""
        lo, hi = ci_tup
        return f"{point:.4f} [{lo:.4f}, {hi:.4f}]"

    pretty_rows = []
    merged = overall_df.merge(overall_ci_df, on="model", how="left")
    for _, r in merged.iterrows():
        pretty_rows.append({
            "Model": r["model"],
            "Accuracy (95% CI)": fmt_ci(r["accuracy"], r["accuracy_ci"]),
            "Precision Macro": f"{r['precision_macro']:.4f}",
            "Recall Macro": f"{r['recall_macro']:.4f}",
            "F1 Macro (95% CI)": fmt_ci(r["f1_macro"], r["f1_macro_ci"]),
            "n": int(r["n"]),
        })
    summary_pretty = pd.DataFrame(pretty_rows).sort_values("Model")
    summary_pretty.to_csv(os.path.join(csv_dir, "summary_overall_pretty.csv"), index=False)
    overall_df.to_csv(os.path.join(csv_dir, "overall_metrics_raw.csv"), index=False)

    # Plot: overall accuracy
    plot_accuracy_bars(merged, os.path.join(plot_dir, "accuracy_overall.png"))

    # -------- By status
    status_rows = []
    if 'final_language_status' in df_valid.columns:
        for s in sorted(df_valid['final_language_status'].dropna().unique().tolist()):
            dfs = df_valid[df_valid['final_language_status']==s]
            for m in MODELS:
                pred_col = f"{m}_language"
                mtr = compute_metrics(dfs['final_language'], dfs[pred_col])
                status_rows.append({"status": int(s), "model": m, **mtr, "n_status": int(len(dfs))})
    status_df = pd.DataFrame(status_rows)
    status_df.to_csv(os.path.join(csv_dir, "metrics_by_status.csv"), index=False)
    if not status_df.empty:
        plot_accuracy_by_status(status_df, os.path.join(plot_dir, "accuracy_by_status.png"))

    # -------- McNemar pairwise
    mcnemar_rows = []
    if mcnemar is None:
        print("[WARN] statsmodels not available: McNemar test will be skipped.", file=sys.stderr)
    else:
        common_mask = (~df_valid['final_language'].isna())
        for m in MODELS:
            common_mask &= ~df_valid[f"{m}_language"].isna()
        yt = df_valid.loc[common_mask, 'final_language']
        for m1, m2 in combinations(MODELS, 2):
            a = (df_valid.loc[common_mask, f"{m1}_language"] == yt).astype(int).values
            b = (df_valid.loc[common_mask, f"{m2}_language"] == yt).astype(int).values
            both_correct = int(np.sum((a==1) & (b==1)))
            a_correct_b_wrong = int(np.sum((a==1) & (b==0)))
            a_wrong_b_correct = int(np.sum((a==0) & (b==1)))
            both_wrong = int(np.sum((a==0) & (b==0)))
            table = [[both_correct, a_correct_b_wrong],[a_wrong_b_correct, both_wrong]]
            res = mcnemar(table, exact=False, correction=True)
            mcnemar_rows.append({
                "model_a": m1, "model_b": m2,
                "both_correct": both_correct,
                "a_correct_b_wrong": a_correct_b_wrong,
                "a_wrong_b_correct": a_wrong_b_correct,
                "both_wrong": both_wrong,
                "chi2": float(res.statistic),
                "p_value": float(res.pvalue)
            })
    mcnemar_df = pd.DataFrame(mcnemar_rows)
    if not mcnemar_df.empty:
        # Apply Holm-Bonferroni correction
        m = len(mcnemar_df)
        order = np.argsort(mcnemar_df["p_value"].values)
        p_sorted = mcnemar_df["p_value"].values[order]
        # Holm: sort ascending, (m-i)*p_i, then make monotonically non-decreasing
        factors = (m - np.arange(m))
        p_adj_sorted = np.minimum(1.0, p_sorted * factors)
        p_adj_sorted = np.maximum.accumulate(p_adj_sorted)
        p_holm = np.empty_like(p_adj_sorted)
        p_holm[order] = p_adj_sorted
        mcnemar_df["p_holm"] = p_holm
        mcnemar_df.to_csv(os.path.join(csv_dir, "mcnemar_pairwise.csv"), index=False)

    # -------- Confusion matrices per model (row-normalized)

    # -------- Confusion matrices (with 'other')
    # Matrix with explicit 'other' column that captures ALL predictions
    # outside the 6 target languages; row-normalized including 'other'.
    # -> Diagonal corresponds to per-class recall here.

    confusion_data = []

    for m in MODELS:
        y_true = df_valid['final_language']
        y_pred = df_valid[f"{m}_language"]
        mask = (~pd.isna(y_true)) & (~pd.isna(y_pred))
        yt = y_true[mask].astype(str)
        yp = y_pred[mask].astype(str)
        if len(yt) == 0:
            continue

        # --- Confusion matrix with 'other' column ---
        labels_true = sorted(yt.unique().tolist())
        # Map all predictions that do NOT belong to the 6 target languages to 'other'
        yp_aug = yp.where(yp.isin(labels_true), 'other')
        labels_aug = labels_true + ['other']

        # Count absolute frequencies (crosstab) and arrange index/columns cleanly
        counts = (
            pd.crosstab(yt, yp_aug, dropna=False)
            .reindex(index=labels_true, columns=labels_aug, fill_value=0)
        )

        # Row normalization (including 'other'): row sums are class sizes
        cm = counts.div(counts.sum(axis=1), axis=0).values

        # Save CSV & optional plot
        pd.DataFrame(cm, index=labels_true, columns=labels_aug) \
            .to_csv(os.path.join(csv_conf_dir, f"confusion_{m}.csv"))

        confusion_data.append(
            (cm, labels_aug, f"Konfusionsmatrix – {m}")
        )
        plot_confusion(cm, labels_aug, f"Konfusionsmatrix – {m}",
                       os.path.join(conf_dir, f"confusion_{m}.png"))

    # Create combined confusion matrix plot
    if confusion_data:
        plot_confusion_combined(
            confusion_data,
            os.path.join(conf_dir, "confusion_combined.png")
        )
        plot_confusion_combined(confusion_data, os.path.join(os.path.join(out_dir, "plots", "confusion"), "confusion_combined.png"))

    # -------- Reliability plots and calibration analysis
    calibration_rows = []
    reliability_data = []
    for m in MODELS:
        prob_col = f"{m}_language_probability"
        pred_col = f"{m}_language"
        if prob_col not in df_valid.columns:
            continue
        y_true = df_valid['final_language']
        y_pred = df_valid[pred_col]
        y_prob = df_valid[prob_col]
        mask = (~pd.isna(y_true)) & (~pd.isna(y_pred)) & (~pd.isna(y_prob))
        yt = y_true[mask]
        yp = y_pred[mask]
        pr = y_prob[mask]
        if len(yt)==0:
            continue
        correct = (yt.values == yp.values).astype(int)
        bins = np.linspace(0.0, 1.0, 11)
        bin_ids = np.clip(np.digitize(pr.values, BIN_EDGES, right=True) - 1, 0, len(BIN_EDGES)-2)
        bin_centers, emp_acc, counts = [], [], []
        for b in range(10):
            sel = (bin_ids==b)
            if np.sum(sel)==0:
                continue
            bin_centers.append(float(np.mean(pr.values[sel])))
            emp_acc.append(float(np.mean(correct[sel])))
            counts.append(int(np.sum(sel)))
        # Save curve
        rel_csv = pd.DataFrame({"bin_center": bin_centers, "empirical_acc": emp_acc, "count": counts})
        rel_csv.to_csv(os.path.join(csv_rel_dir, f"reliability_{m}.csv"), index=False)
        
        # Store data for combined plot
        reliability_data.append((bin_centers, emp_acc, f"Reliability-Plot – {m}"))
        
        # Plot individual reliability
        plot_reliability(bin_centers, emp_acc, f"Reliability-Plot – {m}", os.path.join(os.path.join(out_dir, "plots", "reliability"), f"reliability_{m}.png"))
        
        # Compute calibration metrics
        cal_metrics = compute_calibration_metrics(bin_centers, emp_acc, counts)
        calibration_rows.append({
            "Model": m,
            **cal_metrics
        })
    
    # Create combined reliability plot
    if reliability_data:
        plot_reliability_combined(reliability_data, os.path.join(os.path.join(out_dir, "plots", "reliability"), "reliability_combined.png"))
    
    # Save quantitative calibration analysis
    if calibration_rows:
        calibration_df = pd.DataFrame(calibration_rows)
        # Format the output to match the requested table structure
        calibration_formatted = calibration_df.rename(columns={
            "average_deviation": "Average deviation (|y–x|)",
            "overconfident_bins": "Overconfident bins",
            "underconfident_bins": "Underconfident bins", 
            "proportion_overconfident": "Proportion overconfident",
            "proportion_underconfident": "Proportion underconfident",
            "total_bins": "Total number of bins"
        })
        calibration_formatted.to_csv(os.path.join(csv_dir, "calibration_analysis.csv"), index=False)
        
        # Create ECE-specific CSV with requested format: Model, ECE (weighted by bin count), bins, N
        ece_rows = []
        for m in MODELS:
            prob_col = f"{m}_language_probability"
            if prob_col not in df_valid.columns:
                continue
            y_true = df_valid['final_language']
            y_pred = df_valid[f"{m}_language"]
            y_prob = df_valid[prob_col]
            mask = (~pd.isna(y_true)) & (~pd.isna(y_pred)) & (~pd.isna(y_prob))
            n_total = int(np.sum(mask))  # Total number of samples with valid predictions and probabilities
            
            # Find the corresponding calibration metrics for this model
            cal_row = next((row for row in calibration_rows if row["Model"] == m), None)
            if cal_row:
                ece_rows.append({
                    "Model": m,
                    "ECE (weighted by bin count)": cal_row["average_deviation"],
                    "bins": cal_row["total_bins"],
                    "N": n_total
                })
        
        if ece_rows:
            ece_df = pd.DataFrame(ece_rows)
            ece_df.to_csv(os.path.join(csv_dir, "calibration_analysis_ECE.csv"), index=False)

    # -------- Per-language metrics (accuracy + support)
    per_lang_rows = []
    labels_all = sorted(df_valid['final_language'].dropna().unique().tolist())
    for m in MODELS:
        y_true = df_valid['final_language']
        y_pred = df_valid[f"{m}_language"]
        mask = (~pd.isna(y_true)) & (~pd.isna(y_pred))
        yt = y_true[mask]
        yp = y_pred[mask]
        for lang in labels_all:
            idx = (yt==lang)
            n_lang = int(np.sum(idx))
            acc_lang = float(np.mean(yp[idx]==lang)) if n_lang>0 else float("nan")
            per_lang_rows.append({"model": m, "language": lang, "support": n_lang, "accuracy": acc_lang})
    per_lang_df = pd.DataFrame(per_lang_rows)
    per_lang_df.to_csv(os.path.join(csv_dir, "metrics_per_language.csv"), index=False)

    # -------- Summary for quick inspection
    summary = {
        "outputs": {
            "summary_overall_pretty": os.path.join(csv_dir, "summary_overall_pretty.csv"),
            "overall_metrics_raw": os.path.join(csv_dir, "overall_metrics_raw.csv"),
            "metrics_by_status": os.path.join(csv_dir, "metrics_by_status.csv"),
            "mcnemar_pairwise": os.path.join(csv_dir, "mcnemar_pairwise.csv") if not mcnemar_df.empty else None,
            "metrics_per_language": os.path.join(csv_dir, "metrics_per_language.csv"),
            "calibration_analysis": os.path.join(csv_dir, "calibration_analysis.csv") if calibration_rows else None,
            "plots": {
                "accuracy_overall": os.path.join(out_dir, "plots", "accuracy_overall.png"),
                "accuracy_by_status": os.path.join(out_dir, "plots", "accuracy_by_status.png") if not status_df.empty else None,
                "confusion_dir": os.path.join(out_dir, "plots", "confusion"),
                "confusion_combined": os.path.join(out_dir, "plots", "confusion", "confusion_combined.png") if confusion_data else None,
                "reliability_dir": os.path.join(out_dir, "plots", "reliability"),
                "reliability_combined": os.path.join(out_dir, "plots", "reliability", "reliability_combined.png") if reliability_data else None,
            }
        }
    }
    with open(os.path.join(out_dir, "analysis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
