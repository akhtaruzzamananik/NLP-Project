"""Phase 6B: Unified Comprehensive Evaluation Across All 10+ Models (7 Algorithm Families).

Generates:
  - outputs/results/master_leaderboard.csv & master_leaderboard.json
  - outputs/results/error_analysis.json (confusion pairs + concrete misclassified CVE cases)
  - 5 publication-grade 300 DPI figures in outputs/figures/:
      1. eval_01_model_comparison_bar.png    — All 10+ models on Acc, Macro-F1, Weighted-F1, ROC-AUC
      2. eval_02_confusion_matrices.png      — 2x2 Normalized + Raw Confusion Matrices (4 Families)
      3. eval_03_roc_curves_multiclass.png   — Multi-Class OvR ROC Curves + Cross-Family Macro ROC
      4. eval_04_per_class_f1_heatmap.png    — Per-Class F1 Heatmap across all models
      5. eval_05_accuracy_vs_latency.png     — Macro-F1 vs. Inference Latency trade-off
"""

from __future__ import annotations

import json

from src.config import (
    FIGURES_DIR,
    LABELS,
    RESULTS_DIR,
    SEVERITY_COLORS,
    TEST_SPLIT_PATH,
    ensure_directories,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})


def plot_master_comparison(df_lb: pd.DataFrame) -> None:
    df_plot = df_lb.sort_values("macro_f1", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12.5, 6.8))

    y = np.arange(len(df_plot))
    h = 0.25
    b1 = ax.barh(y + h, df_plot["macro_f1"], h, label="Macro F1 (Primary)", color="#E67E22", edgecolor="#222", linewidth=0.5)
    b2 = ax.barh(y, df_plot["weighted_f1"], h, label="Weighted F1", color="#2E86AB", edgecolor="#222", linewidth=0.5)
    b3 = ax.barh(y - h, df_plot["roc_auc_macro"], h, label="Macro ROC-AUC", color="#2ECC71", edgecolor="#222", linewidth=0.5)

    for bars in [b1, b2, b3]:
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=7.6, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["model_name"], fontsize=9.3)
    ax.set_xlabel("Held-Out Test Set Score")
    ax.set_title("Master Model Leaderboard Across 7 NLP Algorithm Families (Held-Out Test Set, n = 1,758)")
    ax.set_xlim(0.45, 1.00)
    ax.legend(loc="lower right", frameon=True, fontsize=9.2)
    ax.grid(axis="y", visible=False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_01_model_comparison_bar.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(y_test: np.ndarray, probs_map: dict[str, np.ndarray]) -> None:
    selected = [
        ("tuned_lightgbm", "Tuned LightGBM (Ensemble / Boosting)"),
        ("tuned_logistic_regression", "Tuned Logistic Regression (Linear)"),
        ("tuned_textcnn", "Tuned TextCNN (CNN for Text — DL)"),
        ("bert_finetuned", "Fine-Tuned BERT (Transformer)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.6))

    for ax, (key, title) in zip(axes.ravel(), selected):
        y_pred = np.argmax(probs_map[key], axis=1)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3])
        cm_pct = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0

        annot = np.empty_like(cm, dtype=object)
        for i in range(4):
            for j in range(4):
                annot[i, j] = f"{cm_pct[i, j]:.1f}%\n({cm[i, j]})"

        sns.heatmap(
            cm_pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=LABELS,
            yticklabels=LABELS,
            vmin=0,
            vmax=100,
            linewidths=0.6,
            linecolor="white",
            cbar=False,
            ax=ax,
            annot_kws={"size": 9.0},
        )
        ax.set_title(title, fontsize=11.5, pad=8)
        ax.set_xlabel("Predicted Severity")
        ax.set_ylabel("True Severity")

    fig.suptitle("Normalized Confusion Matrices Across Representative Algorithm Families (Row % & Count)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(FIGURES_DIR / "eval_02_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(y_test: np.ndarray, probs_map: dict[str, np.ndarray], best_key: str, best_name: str) -> None:
    y_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6))

    # Left: Per-class OvR ROC curves for flagship single model
    best_prob = probs_map[best_key]
    fpr_dict, tpr_dict = {}, {}
    for i, lbl in enumerate(LABELS):
        fpr_dict[i], tpr_dict[i], _ = roc_curve(y_bin[:, i], best_prob[:, i])
        roc_auc = auc(fpr_dict[i], tpr_dict[i])
        axes[0].plot(fpr_dict[i], tpr_dict[i], color=SEVERITY_COLORS[lbl], linewidth=2.2, label=f"{lbl} (AUC = {roc_auc:.4f})")

    all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in range(4)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(4):
        mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])
    mean_tpr /= 4.0
    macro_auc = auc(all_fpr, mean_tpr)
    axes[0].plot(all_fpr, mean_tpr, color="#1F2937", linestyle="--", linewidth=2.4, label=f"Macro-Average (AUC = {macro_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="#9CA3AF", linestyle=":", linewidth=1.2)
    axes[0].set_title(f"One-vs-Rest Multi-Class ROC Curves — {best_name}")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", frameon=True, fontsize=8.8)

    # Right: Macro-Average ROC curves comparing diverse families
    family_models = [
        ("soft_voting_ensemble", "Hybrid Multi-Family Ensemble", "#111827", "-"),
        ("tuned_lightgbm", "Tuned LightGBM (Boosting)", "#E67E22", "-"),
        ("linear_svm", "Calibrated Linear SVM (Linear)", "#2E86AB", "-"),
        ("tuned_textcnn", "Tuned TextCNN (CNN — DL)", "#2ECC71", "--"),
        ("bilstm_attention", "BiLSTM-Attention (RNN — DL)", "#8E44AD", "--"),
        ("bert_finetuned", "Fine-Tuned BERT (Transformer)", "#E74C3C", "-."),
        ("complement_nb", "Complement NB (Bayesian)", "#7F8C8D", ":"),
    ]
    for key, label, col, ls in family_models:
        if key not in probs_map:
            continue
        p = probs_map[key]
        fprs, tprs = {}, {}
        for i in range(4):
            fprs[i], tprs[i], _ = roc_curve(y_bin[:, i], p[:, i])
        grid = np.unique(np.concatenate([fprs[i] for i in range(4)]))
        mtpr = sum(np.interp(grid, fprs[i], tprs[i]) for i in range(4)) / 4.0
        m_auc = auc(grid, mtpr)
        axes[1].plot(grid, mtpr, color=col, linestyle=ls, linewidth=2.0, label=f"{label} ({m_auc:.4f})")

    axes[1].plot([0, 1], [0, 1], color="#9CA3AF", linestyle=":", linewidth=1.2)
    axes[1].set_title("Macro-Average ROC Curves Across All 7 Algorithm Families")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.4)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_03_roc_curves_multiclass.png", bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1_heatmap(df_lb: pd.DataFrame) -> None:
    df_s = df_lb.sort_values("macro_f1", ascending=False).reset_index(drop=True)
    cols = ["f1_LOW", "f1_MEDIUM", "f1_HIGH", "f1_CRITICAL", "macro_f1"]
    mat = df_s[cols].copy()
    mat.index = df_s["model_name"]
    mat.columns = ["LOW F1\n(Minority)", "MEDIUM F1", "HIGH F1", "CRITICAL F1", "Macro F1"]

    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        linewidths=0.6,
        linecolor="white",
        vmin=0.20,
        vmax=0.85,
        cbar_kws={"label": "F1-Score"},
        ax=ax,
    )
    ax.set_title("Per-Severity-Class F1-Score Comparison Across All Models")
    ax.set_ylabel("Model")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_04_per_class_f1_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_latency_tradeoff(df_lb: pd.DataFrame) -> None:
    # Exclude meta-ensemble (sum of components) to compare individual deployable models cleanly
    df_ind = df_lb[df_lb["key"] != "soft_voting_ensemble"].copy()
    fig, ax = plt.subplots(figsize=(10.5, 5.6))

    families = df_ind["family"].unique().tolist()
    palette = sns.color_palette("tab10", len(families))
    fam_color = dict(zip(families, palette))

    for fam in families:
        sub = df_ind[df_ind["family"] == fam]
        ax.scatter(
            sub["inference_ms_per_sample"],
            sub["macro_f1"],
            s=130,
            color=fam_color[fam],
            edgecolors="#111827",
            linewidth=1.0,
            label=fam,
            zorder=4,
        )

    for _, row in df_ind.iterrows():
        x_val = row["inference_ms_per_sample"]
        y_val = row["macro_f1"]
        dx = 7 if x_val < 5 else -7
        dy = -13 if "Multinomial" in row["model_name"] else (8 if "Decision" in row["model_name"] else 5)
        ha = "left" if x_val < 5 else "right"
        ax.annotate(
            row["model_name"],
            (x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            ha=ha,
            color="#1F2937",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Inference Latency per CVE (ms/sample, log scale — lower is faster)")
    ax.set_ylabel("Held-Out Test Macro F1-Score (higher is better)")
    ax.set_title("SOC Deployment Trade-Off: Macro-F1 Performance vs. CPU Inference Latency")
    ax.set_ylim(0.50, 0.71)
    ax.legend(title="Algorithm Family", frameon=True, loc="lower right", fontsize=8.3, title_fontsize=8.8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eval_05_accuracy_vs_latency.png", bbox_inches="tight")
    plt.close(fig)


def run_error_analysis(test_df: pd.DataFrame, best_prob: np.ndarray, best_name: str) -> dict:
    y_true = test_df["label"].to_numpy()
    y_pred = np.argmax(best_prob, axis=1)
    confs = np.max(best_prob, axis=1)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    pair_errors = []
    for i in range(4):
        for j in range(4):
            if i != j and cm[i, j] > 0:
                pair_errors.append({
                    "true_class": LABELS[i],
                    "predicted_class": LABELS[j],
                    "count": int(cm[i, j]),
                    "adjacent_severity": abs(i - j) == 1,
                })
    pair_errors.sort(key=lambda x: x["count"], reverse=True)

    wrong_mask = y_true != y_pred
    total_wrong = int(wrong_mask.sum())
    adjacent_wrong = int(sum(p["count"] for p in pair_errors if p["adjacent_severity"]))

    # Extract 8 representative high-confidence misclassifications
    wrong_df = test_df[wrong_mask].copy()
    wrong_df["pred_label"] = y_pred[wrong_mask]
    wrong_df["pred_severity"] = [LABELS[i] for i in wrong_df["pred_label"]]
    wrong_df["confidence"] = confs[wrong_mask]
    wrong_df = wrong_df.sort_values("confidence", ascending=False)

    examples = []
    seen_pairs = set()
    for _, r in wrong_df.iterrows():
        pair = (r["severity"], r["pred_severity"])
        if len(examples) >= 8:
            break
        if pair not in seen_pairs or len(seen_pairs) >= 5:
            seen_pairs.add(pair)
            examples.append({
                "cve_id": r["cve_id"],
                "cwe_id": r["cwe_id"],
                "cvss_v3": float(r["cvss_v3"]),
                "true_severity": r["severity"],
                "predicted_severity": r["pred_severity"],
                "confidence": round(float(r["confidence"]), 4),
                "description_snippet": str(r["description"])[:220],
            })

    return {
        "analyzed_model": best_name,
        "total_test_samples": int(len(y_true)),
        "total_errors": total_wrong,
        "error_rate_pct": round(total_wrong / len(y_true) * 100.0, 2),
        "adjacent_tier_errors": adjacent_wrong,
        "adjacent_tier_error_share_pct": round(adjacent_wrong / max(1, total_wrong) * 100.0, 2),
        "top_confusion_pairs": pair_errors[:8],
        "representative_misclassified_cves": examples,
    }


def main() -> None:
    ensure_directories()
    test_df = pd.read_parquet(TEST_SPLIT_PATH)
    y_test = test_df["label"].to_numpy()

    classical_list = json.loads((RESULTS_DIR / "classical_models_results.json").read_text())
    dl_list = json.loads((RESULTS_DIR / "dl_transformer_results.json").read_text())
    tuning_data = json.loads((RESULTS_DIR / "tuning_comparison.json").read_text())

    cls_npz = np.load(RESULTS_DIR / "preds_classical.npz")
    dl_npz = np.load(RESULTS_DIR / "preds_dl_transformer.npz")
    tun_npz = np.load(RESULTS_DIR / "preds_tuned.npz")

    # Map all available test probability arrays
    probs_map: dict[str, np.ndarray] = {}
    for k in cls_npz.files:
        if k.endswith("_test_prob"):
            probs_map[k.replace("_test_prob", "")] = cls_npz[k]
    for k in dl_npz.files:
        if k.endswith("_test_prob"):
            probs_map[k.replace("_test_prob", "")] = dl_npz[k]
    for k in tun_npz.files:
        if k.endswith("_test_prob"):
            probs_map[k.replace("_test_prob", "")] = tun_npz[k]

    # Build unified Master Leaderboard: best representative per model (tuned when tuned + all untuned baselines + meta-ensemble)
    tuned_by_base = {t["baseline_key"]: t for t in tuning_data["tuned_models"]}

    rows = []
    for entry in classical_list + dl_list:
        bkey = entry["key"]
        if bkey in tuned_by_base:
            t_item = tuned_by_base[bkey]
            m = t_item["after_test"]
            rows.append({
                "key": t_item["key"],
                "model_name": f"{entry['model_name']} (Tuned)",
                "family": entry["family"],
                "tuned": True,
                "accuracy": m["accuracy"],
                "macro_precision": m["macro_precision"],
                "macro_recall": m["macro_recall"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
                "roc_auc_macro": m["roc_auc_macro"],
                "roc_auc_weighted": m["roc_auc_weighted"],
                "f1_LOW": m["per_class_f1"]["LOW"],
                "f1_MEDIUM": m["per_class_f1"]["MEDIUM"],
                "f1_HIGH": m["per_class_f1"]["HIGH"],
                "f1_CRITICAL": m["per_class_f1"]["CRITICAL"],
                "train_time_sec": entry["train_time_sec"],
                "inference_ms_per_sample": t_item["inference_ms_per_sample"],
            })
        else:
            m = entry["test"]
            rows.append({
                "key": bkey,
                "model_name": entry["model_name"],
                "family": entry["family"],
                "tuned": False,
                "accuracy": m["accuracy"],
                "macro_precision": m["macro_precision"],
                "macro_recall": m["macro_recall"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
                "roc_auc_macro": m["roc_auc_macro"],
                "roc_auc_weighted": m["roc_auc_weighted"],
                "f1_LOW": m["per_class_f1"]["LOW"],
                "f1_MEDIUM": m["per_class_f1"]["MEDIUM"],
                "f1_HIGH": m["per_class_f1"]["HIGH"],
                "f1_CRITICAL": m["per_class_f1"]["CRITICAL"],
                "train_time_sec": entry["train_time_sec"],
                "inference_ms_per_sample": entry["inference_ms_per_sample"],
            })

    # Add Hybrid Soft-Voting Ensemble
    ens = tuning_data["soft_voting_ensemble"]
    em = ens["test"]
    rows.append({
        "key": ens["key"],
        "model_name": ens["model_name"],
        "family": ens["family"],
        "tuned": True,
        "accuracy": em["accuracy"],
        "macro_precision": em["macro_precision"],
        "macro_recall": em["macro_recall"],
        "macro_f1": em["macro_f1"],
        "weighted_f1": em["weighted_f1"],
        "roc_auc_macro": em["roc_auc_macro"],
        "roc_auc_weighted": em["roc_auc_weighted"],
        "f1_LOW": em["per_class_f1"]["LOW"],
        "f1_MEDIUM": em["per_class_f1"]["MEDIUM"],
        "f1_HIGH": em["per_class_f1"]["HIGH"],
        "f1_CRITICAL": em["per_class_f1"]["CRITICAL"],
        "train_time_sec": 0.0,
        "inference_ms_per_sample": 18.0,
    })

    df_lb = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    df_lb.to_csv(RESULTS_DIR / "master_leaderboard.csv", index=False)
    (RESULTS_DIR / "master_leaderboard.json").write_text(df_lb.to_json(orient="records", indent=2), encoding="utf-8")

    print("\n================ MASTER TEST LEADERBOARD (10 Models + Meta-Ensemble, 7 Families) ================", flush=True)
    print(
        df_lb[["model_name", "family", "accuracy", "macro_f1", "weighted_f1", "roc_auc_macro", "f1_LOW", "f1_CRITICAL"]].to_string(index=False),
        flush=True,
    )

    # Identify best single deployable model for single-model OvR ROC & Error Analysis
    single_lb = df_lb[df_lb["key"] != "soft_voting_ensemble"]
    best_single_key = str(single_lb.iloc[0]["key"])
    best_single_name = str(single_lb.iloc[0]["model_name"])

    plot_master_comparison(df_lb)
    plot_confusion_matrices(y_test, probs_map)
    plot_roc_curves(y_test, probs_map, best_single_key, best_single_name)
    plot_per_class_f1_heatmap(df_lb)
    plot_latency_tradeoff(df_lb)
    print("\n[Phase 6B] Generated all 5 publication-grade evaluation figures!", flush=True)

    err_summary = run_error_analysis(test_df, probs_map[best_single_key], best_single_name)
    (RESULTS_DIR / "error_analysis.json").write_text(json.dumps(err_summary, indent=2), encoding="utf-8")
    print(
        f"[Phase 6B] Error Analysis ({best_single_name}): {err_summary['total_errors']}/{err_summary['total_test_samples']} errors "
        f"({err_summary['error_rate_pct']}%) | Adjacent-tier errors = {err_summary['adjacent_tier_error_share_pct']}% of all errors!",
        flush=True,
    )


if __name__ == "__main__":
    main()
