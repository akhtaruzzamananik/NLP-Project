# 🛡️ VulnGuard NLP — Automated Multi-Class CVE Vulnerability Severity Classification with Explainable AI

> **University:** Daffodil International University (DIU) — Department of Computer Science and Engineering  
> **Course:** CSE432: Natural Language Processing — End-to-End Term Project (**Fall 2026**)  
> **Course Teacher / Supervisor:** **Ms. Samia Nawshin**, Assistant Professor, Dept. of CSE, DIU  
> **Group Members:** [Akhtaruzzaman Anik](https://github.com/akhtaruzzamananik) (`232-15-252`) · [Al-Javin Nishu](https://github.com/aljavin) (`232-15-226`) · Rayan Ahmed (`232-15-847`) · Alzubair Ahmed (`232-15-591`) · Nafis Sadiq (`232-15-895`)  
> **Live Web App (Streamlit Cloud):** [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://vulnguard-nlp.streamlit.app/) — **[https://vulnguard-nlp.streamlit.app/](https://vulnguard-nlp.streamlit.app/)**  
> **Dataset:** [NIST NVD CVE & CWE Corpus (1999–2025) on Hugging Face](https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025)

---

## Overview

**VulnGuard NLP** is an end-to-end Cybersecurity NLP platform that classifies raw English software vulnerability disclosures (CVE advisories) into the four official FIRST CVSS v3.x qualitative severity tiers (**`LOW`**, **`MEDIUM`**, **`HIGH`**, **`CRITICAL`**), explains every prediction with **LIME, LinearSHAP, TreeSHAP, and BiLSTM/BERT Neural Attention**, and serves real-time triage through an interactive **Streamlit** application.

### Key Highlights
- **Real-World Modern Corpus:** Audited **280,694** NIST NVD records → selected the complete **2025 CVSS v3.x cohort** (**12,137** valid records → **11,720** deduplicated CVEs across **379 CWEs**, **12.25×** natural class imbalance, zero-leakage stratified 70/15/15 split).
- **5 Engineered Feature Sets:** Bag-of-Words, Sublinear TF-IDF (1–3g), **20 CVSS-Aligned Cybersecurity Domain Features**, In-Domain **100-d Skip-Gram Word2Vec**, and **384-d MiniLM-BERT Contextual Embeddings** (+ 7-way controlled ablation study).
- **10 Models Across 7 Algorithm Families + Meta-Ensemble:** Linear (`Logistic Regression`, `Calibrated Linear SVM`), Probabilistic (`Multinomial NB`, `Complement NB`), Tree (`Decision Tree`), Ensemble/Boosting (`Random Forest`, `LightGBM`), Deep Learning CNN (`TextCNN`), Deep Learning RNN (`BiLSTM-Attention`), Transformer (`Fine-Tuned MiniLM-L6 BERT`), and a 5-Family Soft-Voting Meta-Ensemble.
- **4 Hyperparameter Tuning Strategies:** `GridSearchCV` (+4.48 pts Macro-F1 on LR), `RandomizedSearchCV` (+3.49 pts Macro-F1 & **0.9001 ROC-AUC** on RF), `Optuna` Bayesian Optimization (LightGBM), and Structured Neural Search (`TextCNN`).
- **4 Explainable AI Methods:** Local **LIME** case studies, Global **LinearSHAP**, Directional **TreeSHAP** validating FIRST CVSS v3.1 logic, and **BiLSTM / 12-Head BERT Attention Saliency Heatmaps**.
- **BreastWise-Inspired Fluent Streamlit SOC Workbench (`app.py`):** 5 interactive pages with Light/Dark mode toggle, custom SVG iconography, Bento Hero overview, 7 live selectable models (~51 ms/CVE), real-time token attribution, BiLSTM/BERT attention & on-demand LIME, bulk CSV triage & export, and interactive Plotly benchmark/XAI explorers.
- **DIU Overleaf-Style Academic PDF Report & 17-Slide Deck:** Publication-grade 17-section academic report (`report/CSE432_NLP_Project_Report.pdf`) featuring the official DIU crest cover page, IEEE-inspired academic typesetting, numbered tables/figures, and references, paired with a 17-slide widescreen presentation (`presentation/CSE432_NLP_Presentation.pptx`) and fully executed Jupyter Notebook.

---

## Held-Out Test Set Benchmark (`n = 1,758` Unique 2025 CVEs)

| Rank | Model | Algorithm Family | Accuracy | Macro-F1 | Weighted-F1 | Macro ROC-AUC | LOW F1 | CRITICAL F1 | Latency (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Random Forest (Tuned)** | Ensemble / Boosting | **0.7321** | **0.6691** | 0.7295 | **0.9001** | 0.537 | 0.641 | 0.098 |
| 2 | **Hybrid Multi-Family Ensemble** | Meta-Ensemble (5 Families) | **0.7321** | 0.6687 | **0.7303** | **0.9029** | **0.540** | 0.633 | ~18.0 |
| 3 | **Logistic Regression (Tuned)** | Linear Models | 0.7309 | 0.6630 | **0.7320** | 0.8965 | 0.493 | **0.654** | 0.005 |
| 4 | **LightGBM (Tuned)** | Ensemble / Boosting | 0.7150 | 0.6452 | 0.7153 | 0.8959 | 0.489 | 0.615 | 0.010 |
| 5 | **TextCNN (1D-CNN) (Tuned)** | CNN for Text (DL) | 0.7196 | 0.6446 | 0.7178 | 0.8897 | 0.476 | 0.618 | 0.415 |
| 6 | **BiLSTM-Attention** | RNN / LSTM (DL) | 0.6945 | 0.6235 | 0.6970 | 0.8787 | 0.428 | 0.632 | 1.32 |
| 7 | **Calibrated Linear SVM** | Linear Models | 0.7258 | 0.6128 | 0.7168 | 0.8914 | 0.345 | 0.612 | 0.004 |
| 8 | **Fine-Tuned BERT (MiniLM-L6)** | Transformer (BERT) | 0.6695 | 0.6083 | 0.6722 | 0.8680 | 0.462 | 0.589 | 15.29 |
| 9 | **Decision Tree** | Tree-Based Models | 0.6388 | 0.5542 | 0.6462 | 0.7780 | 0.330 | 0.534 | 0.001 |
| 10 | **Complement Naive Bayes** | Probabilistic / Bayesian | 0.6212 | 0.5394 | 0.6248 | 0.8351 | 0.333 | 0.520 | 0.003 |
| 11 | **Multinomial Naive Bayes** | Probabilistic / Bayesian | 0.5757 | 0.5301 | 0.5815 | 0.8005 | 0.404 | 0.515 | 0.002 |

> **Safety Highlight:** **84.93%** of all test errors occur strictly between adjacent severity tiers, with **0.0%** of `CRITICAL` vulnerabilities misclassified as `LOW` by Tuned LightGBM and TextCNN.

---

## Visual Showcase

### VulnGuard NLP — Fluent 5-Page Streamlit Web Application (BreastWise-Inspired Light/Dark UI)
> **Try it live:** [https://vulnguard-nlp.streamlit.app/](https://vulnguard-nlp.streamlit.app/)

| Overview Bento Hero & Pipeline | Live Prediction Result & XAI Attribution |
|---|---|
| ![VulnGuard NLP Overview](outputs/screenshots/app_01_overview.png) | ![VulnGuard NLP Result & XAI](outputs/screenshots/app_tab1_analyzer.png) |

### Model Leaderboard & Directional TreeSHAP Explainability
| Master Model Comparison | TreeSHAP Cybersecurity Domain Attribution |
|---|---|
| ![Leaderboard](outputs/figures/eval_01_model_comparison_bar.png) | ![TreeSHAP](outputs/figures/xai_03_shap_domain_features.png) |

---

## Project Deliverables & Directory Layout

```text
NLP-Project/
├── app.py                                           # BreastWise-Inspired Fluent Streamlit Web App (5 Interactive Views)
├── assets/
│   └── diu_logo.png                                 # Official Daffodil International University (DIU) Crest Logo
├── PROJECT_PLAN.md                                  # Detailed Phase 0–9 execution blueprint
├── requirements.txt                                 # Lightweight Streamlit Cloud & app runtime dependencies
├── requirements-dev.txt                             # Full training, PyTorch/BERT, report & PPTX dependencies
├── packages.txt                                     # Linux system packages for Streamlit Cloud (libgomp1 for LightGBM)
├── data/
│   ├── README_DATASET.md                            # Dataset provenance, filtering audit & citations
│   ├── cve_cvss3_clean.parquet                      # 12,137 real 2025 NVD CVSS v3.x records
│   └── splits/                                      # Stratified train/val/test Parquet splits
├── src/
│   ├── config.py                                    # Central paths, seeds, label mappings
│   ├── text_utils.py                                # Security-aware cleaning & 20 Domain Feature Extractor
│   ├── dl_models.py                                 # PyTorch TextCNN & BiLSTM-Attention architectures
│   ├── 01_download_data.py                          # Phase 1: HF NVD ingestion & CVSS v3 audit
│   ├── 02_eda.py                                    # Phase 2: EDA stats + 7 high-res (300 DPI) figures
│   ├── 03_preprocess_features.py                    # Phase 3: Preprocessing, SMOTE/Weights, Word2Vec, BERT emb, Ablation
│   ├── 04_train_classical_ml.py                     # Phase 4: 7 classical & ensemble models
│   ├── 05_train_deep_learning.py                    # Phase 5A: PyTorch TextCNN & BiLSTM-Attention
│   ├── 06_train_transformer.py                      # Phase 5B: Fine-Tuned BERT (all-MiniLM-L6-v2)
│   ├── 07_hyperparameter_tuning.py                  # Phase 6A: Grid, Random, Optuna & DL tuning
│   ├── 08_evaluate_all.py                           # Phase 6B: Unified leaderboard, ROC, CM, Error Analysis
│   ├── 09_xai_analysis.py                           # Phase 7: LIME, LinearSHAP, TreeSHAP & Attention Saliency
│   ├── build_notebook.py                            # Phase 9A: Executed Jupyter Notebook generator
│   ├── build_slides_pptx.py                         # Phase 9A: 17-slide PowerPoint generator
│   └── build_report_pdf.py                          # Phase 9B: 17-section Academic PDF Report generator
├── notebooks/
│   └── CSE432_CVE_Severity_NLP_Pipeline.ipynb       # Fully executed end-to-end Jupyter Notebook
├── report/
│   └── CSE432_NLP_Project_Report.pdf                # DIU Overleaf-Style 17-Section Academic Project Report (PDF)
├── presentation/
│   └── CSE432_NLP_Presentation.pptx                 # 17-Slide Widescreen Presentation Deck (with DIU Crest)
├── models/                                          # Lightweight serialized vectorizers & tuned models
└── outputs/
    ├── figures/                                     # 23 publication-grade 300 DPI plots
    ├── results/                                     # Structured JSON/CSV experiment logs
    ├── xai/                                         # 4 interactive LIME HTML explanations
    └── screenshots/                                 # 4 live Streamlit UI screenshots
```

---

## Quickstart & Reproducibility

```bash
# 1. Clone repository & install app runtime dependencies
git clone https://github.com/akhtaruzzamananik/NLP-Project.git
cd NLP-Project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Launch the interactive Streamlit application immediately (pre-trained lightweight models included!)
streamlit run app.py

# 3. (Optional) Reproduce the entire training, DL/BERT, XAI, report & PPTX pipeline
pip install -r requirements-dev.txt
python -m src.01_download_data --min-year 2025 --max-year 2025
python -m src.02_eda
python -m src.03_preprocess_features
python -m src.04_train_classical_ml
python -m src.05_train_deep_learning
python -m src.06_train_transformer
python -m src.07_hyperparameter_tuning
python -m src.08_evaluate_all
python -m src.09_xai_analysis
```

---

## Group Members & Supervision

**Supervised By:** **Ms. Samia Nawshin**, Assistant Professor, Department of Computer Science and Engineering, Daffodil International University (DIU)

| # | Group Member | Student ID | GitHub | Core Contributions |
|---:|---|---|---|---|
| 1 | **Akhtaruzzaman Anik** | `232-15-252` | [@akhtaruzzamananik](https://github.com/akhtaruzzamananik) | Architecture, EDA & 7 Visual Analytics, 7 Classical/Ensemble Models, Hyperparameter Tuning, BreastWise-Inspired Fluent Streamlit App & DIU Overleaf-Style Academic PDF Report |
| 2 | **Al-Javin Nishu** | `232-15-226` | [@aljavin](https://github.com/aljavin) | Dataset Ingestion & CVSS v3.x Audit, Preprocessing & 5 Feature Representations (Word2Vec/BERT/Domain), PyTorch TextCNN, BiLSTM-Attention & Fine-Tuned BERT, 4-Method XAI Suite |
| 3 | **Rayan Ahmed** | `232-15-847` | — | Explainability (LIME, LinearSHAP, TreeSHAP & Neural Attention) & Boundary Error Auditing |
| 4 | **Alzubair Ahmed** | `232-15-591` | — | Hyperparameter Optimization (Grid/Random/Optuna/DL) & Unified Held-Out Benchmark Verification |
| 5 | **Nafis Sadiq** | `232-15-895` | — | Technical Documentation, Academic Visualization Formatting, Executed Notebook & 17-Slide Presentation |

## Citation & License
- NIST National Vulnerability Database (NVD): https://nvd.nist.gov/
- S. Vinokur, *CVE and CWE Dataset (1999–2025)*, Hugging Face Datasets: https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025
- FIRST.org, *CVSS v3.1 Specification Document*: https://www.first.org/cvss/v3.1/specification-document
