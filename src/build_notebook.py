"""Phase 9A: Build and execute a comprehensive, reproducible Jupyter Notebook for CSE432.

Outputs:
    notebooks/CSE432_CVE_Severity_NLP_Pipeline.ipynb (with all cells executed & outputs embedded)
"""

from __future__ import annotations

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from src.config import NOTEBOOKS_DIR, ensure_directories


def build_notebook() -> None:
    ensure_directories()
    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.14"}

    cells = [
        new_markdown_cell(
            """# VulnGuard NLP: Automated Multi-Class CVE Vulnerability Severity Classification with Explainable AI

**University:** Daffodil International University (DIU)  
**Department:** Department of Computer Science and Engineering  
**Course:** CSE432 — Natural Language Processing (Fall 2026)  
**Course Teacher / Supervisor:** Ms. Samia Nawshin, Assistant Professor, Dept. of CSE, DIU  
**Repository:** [https://github.com/akhtaruzzamananik/NLP-Project](https://github.com/akhtaruzzamananik/NLP-Project)  
**Dataset Source:** [NIST NVD CVE & CWE Corpus (1999–2025) on Hugging Face](https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025)

### Group Members

| # | Name | Student ID | Core Role |
|---:|---|---|---|
| 1 | **Akhtaruzzaman Anik** | `232-15-252` | Architecture, EDA, Modeling, Tuning & App Engineering |
| 2 | **Al-Javin Nishu** | `232-15-226` | Dataset Pipeline, Feature Engineering, Deep Learning & XAI |
| 3 | **Rayan Ahmed** | `232-15-847` | Explainability (LIME/SHAP/Attention) & Error Auditing |
| 4 | **Alzubair Ahmed** | `232-15-591` | Hyperparameter Optimization & Benchmark Verification |
| 5 | **Nafis Sadiq** | `232-15-895` | Technical Documentation, Visualization & Presentation |

---

### Notebook Roadmap (Aligned with All 10 CSE432 Project Requirements)
1. **Problem Definition & Setup** — 4-class CVSS v3.x severity triage (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`)
2. **Dataset Collection & Provenance Audit** — 280,694 raw NVD records -> 12,137 complete 2025 CVSS v3.x records -> 11,720 deduplicated CVEs
3. **Exploratory Data Analysis (EDA)** — Class imbalance, text lengths, word clouds, n-grams, stopwords, word co-occurrence network, CWE heatmap
4. **Data Preprocessing & Class Imbalance Handling** — Security-aware cleaning, Stemming vs. Lemmatization, zero-leakage 70/15/15 split, Class Weights vs. SMOTE
5. **Feature Engineering & 7-Way Ablation** — BoW, TF-IDF (1–2g), 20 Cybersecurity Domain Features, 100-d SGNS Word2Vec, 384-d MiniLM-BERT embeddings
6. **Model Development (10 Models across 7 Algorithm Families)** — Linear, Bayesian, Tree, Ensemble/Boosting, 1D-CNN, BiLSTM-Attention, Fine-Tuned BERT
7. **Hyperparameter Tuning (4 Models, 4 Strategies)** — GridSearchCV, RandomizedSearchCV, Optuna Bayesian Optimization, DL Validation Search
8. **Unified Test Set Evaluation & Error Analysis** — Master Leaderboard, Confusion Matrices, Multi-Class ROC-AUC, Latency Trade-Off, Boundary Error Audit
9. **Explainable AI (4 XAI Methods)** — LIME, LinearSHAP, TreeSHAP (20 Domain Features), BiLSTM & BERT Attention Saliency, Discriminative Terms
10. **End-to-End Live Prediction & Streamlit Application Showcase**
"""
        ),
        new_markdown_cell("## 1. Environment & Project Configuration"),
        new_code_cell(
            """import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from IPython.display import Image, display

# Resolve project root cleanly whether launched from project root or notebooks/
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, LABELS, MODELS_DIR, RESULTS_DIR, SCREENSHOTS_DIR, SPLITS_DIR
from src.text_utils import DOMAIN_FEATURE_NAMES, CyberDomainFeatureExtractor, preprocess_lemmatize

print(f"Project Root : {PROJECT_ROOT}")
print(f"Target Labels: {LABELS}")
print(f"Figures Ready: {len(list(FIGURES_DIR.glob('*.png')))} high-res (300 DPI) plots")"""
        ),
        new_markdown_cell("## 2. Dataset Collection & Principled CVSS v3.x Filtering Audit"),
        new_code_cell(
            """ds_summary = json.loads((RESULTS_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
print(f"Source Dataset      : {ds_summary['source_dataset_id']} ({ds_summary['source_url']})")
print(f"Raw Total NVD Rows  : {ds_summary['raw_total_rows']:,}")
print(f"All-Years CVSS v3   : {ds_summary['all_years_valid_cvss3_rows']:,} (Raw SEVERITY vs CVSS-V3 agreement: {ds_summary['cvss3_severity_match_rate_pct']}%)")
print(f"2025 Filtered Corpus: {ds_summary['filtered_rows']:,} rows | Unique CWEs: {ds_summary['unique_cwe_count']:,} | Imbalance Ratio: {ds_summary['imbalance_ratio']}x")

df_clean = pd.read_parquet(PROJECT_ROOT / "data" / "cve_cvss3_clean.parquet")
display(df_clean[["cve_id", "year", "cvss_v3", "severity", "cwe_id", "description"]].head(5))"""
        ),
        new_markdown_cell("## 3. Exploratory Data Analysis (EDA) & Visual Insights"),
        new_code_cell(
            """eda = json.loads((RESULTS_DIR / "eda_stats.json").read_text(encoding="utf-8"))
ol = eda["overall_text_length"]
vc = eda["vocabulary"]

print(f"Word Count : mean={ol['word_mean']}, median={ol['word_median']}, 95th pct={ol['word_p95']}, <=128 words={ol['pct_within_max_seq_len_128']}%")
print(f"Vocabulary : raw={vc['raw_vocab_size']:,} | non-stop={vc['nonstop_vocab_size']:,} | stopwords={vc['stopword_pct']}% of tokens")
print(f"Top 5 Bigrams          : {[x['term'] for x in eda['top_15_bigrams'][:5]]}")
print(f"Top 5 Co-occurring Pair: {[x['pair'] for x in eda['cooccurrence']['top_15_cooccurring_pairs'][:5]]}")

for fig_name in [
    "eda_01_class_distribution.png",
    "eda_02_text_length_distribution.png",
    "eda_03_wordclouds_by_severity.png",
    "eda_04_top_ngrams.png",
    "eda_05_stopwords_and_vocab.png",
    "eda_06_cooccurrence_network.png",
    "eda_07_cwe_severity_heatmap.png",
]:
    print(f"\\n--- {fig_name} ---")
    display(Image(filename=str(FIGURES_DIR / fig_name), width=880))"""
        ),
        new_markdown_cell("## 4. Data Preprocessing, Stemming vs. Lemmatization & Class Imbalance Handling"),
        new_code_cell(
            """stem_lemma = json.loads((RESULTS_DIR / "stem_vs_lemma.json").read_text(encoding="utf-8"))
sl_rows = [
    {"Variant": k, **v}
    for k, v in stem_lemma.items()
    if k != "sample_comparisons"
]
print("=== Stemming vs. Lemmatization (Validation Set) ===")
display(pd.DataFrame(sl_rows)[["Variant", "train_unique_tokens", "accuracy", "macro_f1", "weighted_f1", "roc_auc_macro"]])

imb = json.loads((RESULTS_DIR / "imbalance_study.json").read_text(encoding="utf-8"))
imb_df = pd.DataFrame([{"Strategy": k, **v} for k, v in imb["strategies"].items()])
print("\\n=== Class Imbalance Handling Comparison (Validation Set) ===")
display(imb_df[["Strategy", "accuracy", "macro_f1", "weighted_f1", "low_recall", "low_f1", "critical_f1"]])
display(Image(filename=str(FIGURES_DIR / "pre_01_imbalance_comparison.png"), width=880))"""
        ),
        new_markdown_cell("## 5. Feature Engineering (5 Representations) & 7-Way Ablation Study"),
        new_code_cell(
            """fe = json.loads((RESULTS_DIR / "feature_ablation.json").read_text(encoding="utf-8"))
print(f"Deduplication : {fe['initial_rows']:,} -> {fe['final_unique_rows']:,} unique CVEs (removed {fe['duplicates_removed']:,} duplicates)")
print(f"Splits (70/15/15): {fe['split_sizes']}")
print("\\n=== Trained 100-dim CVE Word2Vec Semantic Nearest Neighbors ===")
for word, neigh in fe["word2vec_semantic_neighbors"].items():
    print(f"  {word:12s} -> {', '.join(neigh[:4])}")

print("\\n=== 7-Way Feature Ablation Study (Validation Set) ===")
display(pd.DataFrame(fe["feature_ablation"])[["feature_set", "n_features", "accuracy", "macro_f1", "weighted_f1", "roc_auc_macro"]])
display(Image(filename=str(FIGURES_DIR / "fe_01_ablation_study.png"), width=860))"""
        ),
        new_markdown_cell("## 6. Model Development — 10 Models Across 7 Algorithm Families (Classical, DL & Fine-Tuned BERT)"),
        new_code_cell(
            """cls_res = json.loads((RESULTS_DIR / "classical_models_results.json").read_text(encoding="utf-8"))
dl_res = json.loads((RESULTS_DIR / "dl_transformer_results.json").read_text(encoding="utf-8"))

base_rows = []
for r in cls_res + dl_res:
    base_rows.append({
        "Model": r["model_name"],
        "Family": r["family"],
        "Features": r["features"],
        "Test Acc": r["test"]["accuracy"],
        "Test Macro-F1": r["test"]["macro_f1"],
        "Test Wt-F1": r["test"]["weighted_f1"],
        "Macro ROC-AUC": r["test"]["roc_auc_macro"],
        "Train (s)": r["train_time_sec"],
    })
print("=== All 10 Baseline Models Across 7 Algorithm Families (Held-Out Test Set) ===")
display(pd.DataFrame(base_rows).sort_values("Test Macro-F1", ascending=False).reset_index(drop=True))

for fig_name in ["dl_01_learning_curves.png", "dl_02_bert_training_curve.png"]:
    display(Image(filename=str(FIGURES_DIR / fig_name), width=860))"""
        ),
        new_markdown_cell("## 7. Hyperparameter Tuning (4 Models, 4 Strategies — Before vs. After)"),
        new_code_cell(
            """tune = json.loads((RESULTS_DIR / "tuning_comparison.json").read_text(encoding="utf-8"))
t_rows = []
for item in tune["tuned_models"]:
    b, a = item["before_test"], item["after_test"]
    t_rows.append({
        "Model": item["model_name"],
        "Tuning Method": item["method"],
        "Before Macro-F1": b["macro_f1"],
        "After Macro-F1": a["macro_f1"],
        "Delta Macro-F1": round(a["macro_f1"] - b["macro_f1"], 4),
        "Before Acc": b["accuracy"],
        "After Acc": a["accuracy"],
        "Before AUC": b["roc_auc_macro"],
        "After AUC": a["roc_auc_macro"],
    })
display(pd.DataFrame(t_rows))
display(Image(filename=str(FIGURES_DIR / "tune_01_before_after_comparison.png"), width=880))
display(Image(filename=str(FIGURES_DIR / "tune_02_optuna_history.png"), width=880))"""
        ),
        new_markdown_cell("## 8. Master Test Evaluation, ROC-AUC, Confusion Matrices & Error Analysis"),
        new_code_cell(
            """lb = pd.read_csv(RESULTS_DIR / "master_leaderboard.csv")
display(lb[["model_name", "family", "accuracy", "macro_f1", "weighted_f1", "roc_auc_macro", "f1_LOW", "f1_MEDIUM", "f1_HIGH", "f1_CRITICAL", "inference_ms_per_sample"]])

for fig_name in [
    "eval_01_model_comparison_bar.png",
    "eval_02_confusion_matrices.png",
    "eval_03_roc_curves_multiclass.png",
    "eval_04_per_class_f1_heatmap.png",
    "eval_05_accuracy_vs_latency.png",
]:
    display(Image(filename=str(FIGURES_DIR / fig_name), width=880))

err = json.loads((RESULTS_DIR / "error_analysis.json").read_text(encoding="utf-8"))
print(f"Error Analysis ({err['analyzed_model']}): {err['total_errors']}/{err['total_test_samples']} errors ({err['error_rate_pct']}%) | "
      f"Adjacent-tier boundary errors = {err['adjacent_tier_error_share_pct']}%")
display(pd.DataFrame(err["representative_misclassified_cves"])[["cve_id", "cwe_id", "cvss_v3", "true_severity", "predicted_severity", "confidence"]])"""
        ),
        new_markdown_cell("## 9. Explainable AI (XAI) — LIME, LinearSHAP, TreeSHAP & Neural Attention"),
        new_code_cell(
            """for fig_name in [
    "xai_01_lime_case_studies.png",
    "xai_02_shap_global_tfidf.png",
    "xai_03_shap_domain_features.png",
    "xai_04_attention_saliency.png",
    "xai_05_top_discriminative_terms.png",
]:
    print(f"\\n--- {fig_name} ---")
    display(Image(filename=str(FIGURES_DIR / fig_name), width=880))"""
        ),
        new_markdown_cell("## 10. End-to-End Inference Demo & VulnGuard NLP Streamlit App"),
        new_code_cell(
            """from scipy.sparse import csr_matrix, hstack

lr_model = joblib.load(MODELS_DIR / "tuned_logistic_regression.joblib")
lr_tfidf = joblib.load(MODELS_DIR / "tuned_lr_tfidf.joblib")
dom_scaler = joblib.load(MODELS_DIR / "domain_scaler.joblib")
dom_ext = CyberDomainFeatureExtractor()

sample_advisories = [
    "An unauthenticated remote attacker can exploit a SQL injection vulnerability in the login API to execute arbitrary commands and gain full system takeover.",
    "Improper neutralization of input during web page generation allows an authenticated contributor to perform stored Cross-Site Scripting (XSS).",
    "A vulnerability classified as problematic in a local diagnostic utility allows an authenticated local user to read non-sensitive log paths.",
]

lemmas = [preprocess_lemmatize(t) for t in sample_advisories]
X_live = hstack([lr_tfidf.transform(lemmas), csr_matrix(dom_scaler.transform(dom_ext.transform(sample_advisories)) * 0.25)]).tocsr()
live_probs = lr_model.predict_proba(X_live)

demo_out = []
for txt, p in zip(sample_advisories, live_probs):
    idx = int(np.argmax(p))
    demo_out.append({
        "Advisory Snippet": txt[:90] + "...",
        "Predicted Severity": LABELS[idx],
        "Confidence": f"{p[idx]:.1%}",
        "P(LOW)": round(float(p[0]), 3),
        "P(MEDIUM)": round(float(p[1]), 3),
        "P(HIGH)": round(float(p[2]), 3),
        "P(CRITICAL)": round(float(p[3]), 3),
    })
display(pd.DataFrame(demo_out))

preview_img = SCREENSHOTS_DIR / "app_01_overview.png"
if not preview_img.exists():
    preview_img = SCREENSHOTS_DIR / "app_tab1_analyzer.png"
print(f"\\nLive VulnGuard NLP Streamlit Application Preview ({preview_img.name} — run locally with: streamlit run app.py):")
display(Image(filename=str(preview_img), width=880))"""
        ),
    ]

    nb.cells = cells
    out_path = NOTEBOOKS_DIR / "CSE432_CVE_Severity_NLP_Pipeline.ipynb"
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[Phase 9A] Built notebook template -> {out_path}")


if __name__ == "__main__":
    build_notebook()
