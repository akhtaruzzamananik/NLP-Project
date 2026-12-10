# CSE432: Natural Language Processing — Complete End-to-End Project Plan

> **Project Title:** **VulnGuard NLP: Automated Multi-Class CVE Vulnerability Severity Classification with Explainable AI**  
> **University:** Daffodil International University (DIU)  
> **Department:** Department of Computer Science and Engineering  
> **Course:** CSE432 — Natural Language Processing (**Fall 2026**)  
> **Course Teacher / Supervisor:** **Ms. Samia Nawshin**, Assistant Professor, Dept. of CSE, DIU  
> **Domain:** Cybersecurity (National Vulnerability Database — Software Vulnerability Triage)  
> **Task Type:** 4-Class Supervised Text Classification (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`)  
> **Group Members (5):**
> 1. **Akhtaruzzaman Anik** — Student ID: `232-15-252` (`akhtaruzzamananik31@gmail.com` — [github.com/akhtaruzzamananik](https://github.com/akhtaruzzamananik)) — *Architecture, EDA, Modeling, Tuning & App Engineering*
> 2. **Al-Javin Nishu** — Student ID: `232-15-226` (`aljavin2002@gmail.com` — [github.com/aljavin](https://github.com/aljavin)) — *Dataset Pipeline, Feature Engineering, Deep Learning & XAI*
> 3. **Rayan Ahmed** — Student ID: `232-15-847` — *Explainability (LIME/SHAP/Attention) & Error Auditing*
> 4. **Alzubair Ahmed** — Student ID: `232-15-591` — *Hyperparameter Optimization & Benchmark Verification*
> 5. **Nafis Sadiq** — Student ID: `232-15-895` — *Technical Documentation, Visualization & Presentation*
> **Target Environment:** Local Windows PC — Intel Core i5-1135G7 (4C/8T), 8 GB RAM (CPU-only), Python 3.14.6, Workspace on `D:\NLP Project` (86+ GB free)  
> **Repository:** `https://github.com/akhtaruzzamananik/NLP-Project.git`  
> **Reference Guideline:** `CSE432_NLP_Project_Guidelines.pdf`

---

## 1. Guideline Compliance Matrix

Every single mandatory requirement from `CSE432_NLP_Project_Guidelines.pdf` is mapped directly to our implementation phases:

| # | PDF Requirement | Our Planned Implementation | Phase |
|---|---|---|---|
| 1 | **Problem Definition** | Real-world NVD CVE vulnerability triage; importance; 4-class text classification (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`); expected outputs (severity class, probabilities, XAI phrases) | Phase 1 & 9 |
| 2 | **Dataset Collection** | Public real-world NVD corpus on Hugging Face: `stasvinokur/cve-and-cwe-dataset-1999-2025` (280k+ records); principled temporal CVSS v3.x slice (2024–2025, ~20k–25k records); unique among student groups | Phase 1 |
| 3 | **Data Understanding & EDA** | Feature/target analysis, text length distributions, vocab size, word frequencies, stopwords, n-grams (1–3), word clouds (overall + per class), bar charts, histograms, boxplots, **word co-occurrence network/heatmap** | Phase 2 |
| 4 | **Data Preprocessing** | Missing values, rejected/disputed CVEs, duplicate removal, security-aware cleaning, tokenization, custom stopword removal, stemming vs. lemmatization comparison, encoding, stratified 70/15/15 split (zero leakage), **class imbalance handling** (Class Weights vs. SMOTE/Oversampling) | Phase 3 |
| 5 | **Feature Engineering** | 5 justified feature sets: **Bag-of-Words**, **TF-IDF (1–2 grams)**, **Word2Vec embeddings**, **Contextual BERT embeddings**, and **20 Domain-Specific Cybersecurity Features** + quantitative ablation study | Phase 3 |
| 6 | **Model Development** | **10 Models across 7 Algorithm Families** (exceeds minimum 8 models & 5 families): Linear (2), Probabilistic/NB (2), Tree-Based (1), Ensemble/Boosting (2), CNN for Text (1), RNN/BiLSTM-Attention (1), Fine-Tuned BERT Transformer (1) | Phase 4 & 5 |
| 7 | **Hyperparameter Tuning** | **4 Tuned Models** using **Grid Search**, **Random Search**, **Bayesian Optimization (Optuna)**, and **DL Validation Tuning**, with full **Before vs. After** comparison tables & charts | Phase 6 |
| 8 | **Model Evaluation** | Full comparison across all 10 models on held-out Test Set: Accuracy, Macro & Weighted Precision/Recall/F1, Per-Class metrics, Confusion Matrices, Multi-Class One-vs-Rest **ROC-AUC & ROC Curves**, latency, and error analysis | Phase 6 |
| 9 | **Explainable AI (XAI)** | **4 XAI Methods:** **LIME** local text explanations, **SHAP** global & class-wise feature attribution, **BiLSTM/BERT Attention Saliency Maps**, and **Domain Feature Importance** | Phase 7 |
| 10 | **End-to-End Application** | Interactive **Streamlit** multi-tab web app (`app.py` — *VulnGuard NLP*) with live CVE analysis, real-time XAI word highlighting, batch CSV triage, benchmark dashboard, and EDA/XAI explorer | Phase 8 |
| 11 | **Deliverables** | Modular Python source code (`src/`), reproducible Jupyter Notebook (`notebooks/`), Dataset + Source Link, **17-Section Professional PDF Report**, **Presentation Slides (`.pptx`)**, Streamlit App screenshots, GitHub repository | Phase 8 & 9 |

---

## 2. Target Repository & Folder Architecture

```text
D:\NLP Project\
├── .git/
├── .gitignore                        # Ignores .venv/, hf_cache/, large raw/checkpoint binaries (>50MB), __pycache__/
├── .venv/                            # Local Python 3.14 virtual environment (kept on D: drive)
├── PROJECT_PLAN.md                   # This detailed step-by-step execution plan
├── README.md                         # Professional GitHub repo README with setup, results & screenshots
├── requirements.txt                  # Pinned Python dependencies
├── CSE432_NLP_Project_Guidelines.pdf # Official course guideline
├── app.py                            # End-to-End BreastWise-Inspired Fluent Streamlit Web Application (VulnGuard NLP)
├── assets/
│   └── diu_logo.png                  # Official Daffodil International University (DIU) Crest Logo
├── data/
│   ├── README_DATASET.md             # Dataset provenance, license, citation, download command
│   ├── cve_cvss3_clean.parquet       # Filtered real-world CVSS v3 dataset (compact Parquet)
│   └── splits/                       # Stratified train.parquet / val.parquet / test.parquet
├── src/
│   ├── __init__.py
│   ├── config.py                     # Central paths, random seeds (42), label map, CPU-safe settings
│   ├── 01_download_data.py           # Hugging Face NVD dataset fetch, CVSS v3 filtering, sanity checks
│   ├── 02_eda.py                     # Full EDA stats + 300 DPI visualizations (incl. co-occurrence plot)
│   ├── 03_preprocess_features.py     # Cleaning, stemming vs lemmatization, 20 domain features, imbalance study, feature builders
│   ├── 04_train_classical_ml.py      # 7 classical/ensemble models (LR, LinearSVC, MNB, CNB, DT, RF, LightGBM)
│   ├── 05_train_deep_learning.py     # PyTorch TextCNN (1D-CNN) & BiLSTM-Attention (CPU-optimized)
│   ├── 06_train_transformer.py       # Fine-tuned BERT Transformer (Hugging Face + PyTorch, CPU-optimized)
│   ├── 07_hyperparameter_tuning.py   # Grid Search, Random Search, Optuna Bayesian Opt, DL tuning + before/after logs
│   ├── 08_evaluate_all.py            # Master test evaluation: metrics table, ROC curves, confusion matrices, error analysis
│   ├── 09_xai_analysis.py            # LIME, SHAP, Attention saliency heatmaps, domain feature importance
│   ├── build_notebook.py             # Generates clean executed Jupyter Notebook
│   ├── build_report_pdf.py           # Generates full 17-section academic PDF report with embedded figures & tables
│   └── build_slides_pptx.py          # Generates 17-slide PowerPoint presentation (.pptx)
├── models/                           # Saved best lightweight models, vectorizers, encoders for Streamlit inference
├── outputs/
│   ├── figures/                      # All 300 DPI EDA, Evaluation, Tuning, and XAI figures
│   ├── results/                      # JSON/CSV metrics tables, tuning logs, ablation results, error analysis
│   ├── xai/                          # LIME HTML exports, SHAP plots, attention visualizations
│   └── screenshots/                  # Verified live Streamlit app screenshots
├── notebooks/
│   └── CSE432_CVE_Severity_NLP_Pipeline.ipynb
├── report/
│   └── CSE432_NLP_Project_Report.pdf
└── presentation/
    └── CSE432_NLP_Presentation.pptx
```

---

## 3. Git & GitHub Collaboration Strategy

- **Two Collaborators:**
  - **Akhtaruzzaman Anik** — `Akhtaruzzaman Anik <akhtaruzzamananik31@gmail.com>`
  - **Al-Javin** — `Al-Javin <aljavin2002@gmail.com>`
- **Commit Attribution Rules:**
  - Each phase is committed and pushed immediately upon completion and verification.
  - Modules are cleanly divided between both collaborators so both profiles show authentic, meaningful, balanced contributions across data, modeling, XAI, app, and documentation.
  - Joint integration milestones include `Co-authored-by:` trailers in the commit message.
  - **Large File Safety:** `.venv/`, `hf_cache/`, and any model checkpoint larger than 50 MB will be excluded in `.gitignore` (with automated re-download/reproducibility scripts) so `git push` never hits GitHub's 100 MB push limit.

### Commit Ownership Schedule

| Phase | Primary Author | Co-Author | Planned Commit Message |
|---|---|---|---|
| **Phase 0** | Akhtaruzzaman Anik | — | `chore: initialize project structure, gitignore, config, and detailed project plan` |
| **Phase 1** | aljavin | — | `feat(data): add NVD CVE dataset ingestion, CVSS v3 filtering, and environment setup` |
| **Phase 2** | Akhtaruzzaman Anik | — | `feat(eda): implement exploratory data analysis and generate 300-dpi visualizations` |
| **Phase 3** | aljavin | — | `feat(features): add preprocessing pipeline, imbalance handling, and 5 feature representations` |
| **Phase 4** | Akhtaruzzaman Anik | — | `feat(models): train and benchmark 7 classical and ensemble NLP models` |
| **Phase 5** | aljavin | — | `feat(dl): implement PyTorch TextCNN, BiLSTM-Attention, and fine-tuned BERT transformer` |
| **Phase 6** | Akhtaruzzaman Anik | — | `feat(eval): add hyperparameter tuning (grid/random/optuna/dl) and unified test evaluation` |
| **Phase 7** | aljavin | — | `feat(xai): add LIME, SHAP, attention saliency maps, and domain feature interpretation` |
| **Phase 8** | Akhtaruzzaman Anik | aljavin | `feat(app): build VulnGuard NLP interactive Streamlit web application and capture UI screenshots` |
| **Phase 9A** | aljavin | — | `docs(deliverables): create reproducible Jupyter notebook and presentation slides` |
| **Phase 9B** | Akhtaruzzaman Anik | aljavin | `docs(report): generate 17-section CSE432 PDF report and finalized GitHub README` |

---

## 4. Step-by-Step Execution Plan

> **Execution Rule:** No phase will be started automatically. After your approval/command for each phase (e.g., *"Phase 0 & 1 execute koro"*), I will execute it end-to-end, verify outputs, commit & push with the designated author, and report exact results before moving to the next phase.

---

### Phase 0: Git Repository Initialization & Workspace Configuration
**Owner:** Akhtaruzzaman Anik  
**Prerequisites Needed from User before Pushing:**
1. GitHub repository URL: `https://github.com/akhtaruzzamananik/NLP-Project.git` *(Received)*
2. Collaborator `aljavin`'s GitHub display name & commit email: `Al-Javin <aljavin2002@gmail.com>` *(Received)*

**Tasks:**
1. Initialize Git repository in `D:\NLP Project` (`main` branch) and connect `origin` remote.
2. Create comprehensive `.gitignore` (ignoring `.venv/`, `hf_cache/`, `__pycache__/`, `*.pyc`, `.ipynb_checkpoints/`, large `.bin`/`.safetensors`/`.pt` weights >50 MB while keeping lightweight inference models & all results/plots/report/slides tracked).
3. Create `src/__init__.py` and `src/config.py` with centralized paths, deterministic seed (`SEED = 42`), label mappings (`LOW=0, MEDIUM=1, HIGH=2, CRITICAL=3`), and local `HF_HOME = D:\NLP Project\hf_cache`.
4. Commit & push Phase 0 as **Akhtaruzzaman Anik**.

**Exit Criteria:** Clean git repo connected to GitHub with `PROJECT_PLAN.md`, `.gitignore`, and `src/config.py` pushed to `main`.

---

### Phase 1: Python Environment Setup & Real-World NVD CVE Dataset Collection
**Owner:** aljavin  
**Tasks:**
1. Finish clean setup of `D:\NLP Project\.venv` (Python 3.14) and install verified compatible packages:
   - Core ML/Data: `numpy`, `pandas`, `scipy`, `pyarrow`, `scikit-learn`, `lightgbm`, `imbalanced-learn`, `optuna`
   - Deep Learning & Transformer: `torch` (CPU wheel), `transformers`, `datasets`, `accelerate`, `huggingface_hub`
   - NLP & Visualization: `nltk`, `wordcloud`, `matplotlib`, `seaborn`, `plotly`, `networkx`, `gensim` *(if Python 3.14 wheel exists; otherwise lightweight PyTorch Skip-gram Word2Vec trainer)*
   - Explainable AI: `lime`, `shap`
   - App & Deliverables: `streamlit`, `jupyter`, `nbformat`, `nbconvert`, `ipykernel`, `reportlab`, `python-pptx`
   - Save exact versions into `requirements.txt`.
2. Build and run `src/01_download_data.py`:
   - Download `stasvinokur/cve-and-cwe-dataset-1999-2025` from Hugging Face Datasets (cache stored strictly in `D:\NLP Project\hf_cache`).
   - Inspect raw row count (280,694), column types, missingness, year distribution, and CVSS v2 vs. CVSS v3 coverage.
   - Apply **principled, documented filtering** (zero arbitrary sampling):
     - Keep records with valid **CVSS v3** score & 4-class qualitative severity (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) — justified because CVSS v2 lacked the `CRITICAL` tier.
     - Remove rejected/reserved/disputed placeholder entries (`** REJECT **`, `** RESERVED **`).
     - Select a clean, complete recent temporal window (e.g., **2024–2025 CVSS v3 CVEs**, targeting ~20,000–25,000 clean real-world records — exact year cutoff finalized after inspecting per-year counts so the corpus is both modern and comfortably trainable on 8 GB RAM CPU).
   - Save filtered dataset to `data/cve_cvss3_clean.parquet`, log summary JSON to `outputs/results/dataset_summary.json`, and generate `data/README_DATASET.md` with full source links & citations.
3. Commit & push Phase 1 as **aljavin**.

**Exit Criteria:** `.venv` verified with all imports passing; clean NVD CVE dataset saved and verified with exact class/year counts; pushed to GitHub.

---

### Phase 2: Data Understanding & Exploratory Data Analysis (EDA)
**Owner:** Akhtaruzzaman Anik  
**Tasks:**
1. Build and run `src/02_eda.py` to compute comprehensive corpus statistics (`outputs/results/eda_stats.json`):
   - Total samples, missing counts (raw vs. filtered), exact & normalized duplicates, class counts & imbalance ratio (majority:minority).
   - Text length statistics (characters, words, sentences) overall and broken down by severity class (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
   - Vocabulary size (raw vs. cleaned), Type-Token Ratio (TTR), stopword frequency & percentage, top 20 CWE categories and their severity distributions.
   - Top 20 unigrams, bigrams, and trigrams (overall & class-discriminative TF-IDF/frequency n-grams).
   - Word co-occurrence matrix for top cybersecurity terms (sliding window = 5).
2. Generate **7 publication-grade 300 DPI figures** in `outputs/figures/`:
   - `eda_01_class_distribution.png` — Bar chart + percentage annotation highlighting natural CVSS imbalance.
   - `eda_02_text_length_distribution.png` — Combined histogram + KDE + class-wise boxplot of word/character lengths.
   - `eda_03_wordclouds_by_severity.png` — 2×2 grid of severity-specific Word Clouds (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) + overall wordcloud.
   - `eda_04_top_ngrams.png` — Multi-panel horizontal bar charts for top Unigrams, Bigrams, and Trigrams.
   - `eda_05_stopwords_and_vocab.png` — Top stopwords frequency + raw vs. cleaned vocabulary & TTR comparison.
   - `eda_06_cooccurrence_network.png` — **Word Co-occurrence Network Graph & Co-occurrence Heatmap** of top cybersecurity attack/impact terms (explicitly required by PDF).
   - `eda_07_cwe_severity_heatmap.png` — Top 15 CWE weakness categories vs. Severity distribution heatmap.
3. Commit & push Phase 2 as **Akhtaruzzaman Anik**.

**Exit Criteria:** All 7 EDA plots generated, visually verified for clarity/readability (no overlapping labels), EDA stats JSON saved, pushed to GitHub.

---

### Phase 3: Data Preprocessing, Imbalance Handling & Feature Engineering
**Owner:** aljavin  
**Tasks:**
1. Build and run `src/03_preprocess_features.py`:
   - **Data Cleaning:** Handle missing descriptions/labels, drop exact & normalized duplicate texts, remove NVD noise (`URLs`, long hex hashes, raw version strings normalized to `<VER>`, file paths normalized while preserving critical acronyms like `SQL`, `XSS`, `RCE`, `CSRF`, `DoS`, `SSRF`, `PHP`, `CWE`).
   - **Text Normalization & Tokenization:** Lowercasing, punctuation cleanup, tokenization.
   - **Security-Aware Stopword Removal:** Standard English stopwords MINUS security-critical scope/negation terms (`not`, `no`, `without`, `before`, `through`, `after`, `all`, `any`, `only`) whose removal would distort vulnerability severity!
   - **Stemming vs. Lemmatization Experiment:** Compare Snowball Stemmer vs. WordNet Lemmatizer on a baseline classifier + vocabulary reduction stats (`outputs/results/stem_vs_lemma.json`) -> justify selecting **Lemmatization** (better readability for XAI + equal/higher F1).
   - **Zero-Leakage Stratified Split:** Split into **70% Train / 15% Validation / 15% Test** (`stratify=severity`, `random_state=42`) and save to `data/splits/`. Every vectorizer, scaler, SVD, Word2Vec model, and resampler is fitted **exclusively on `train`**.
   - **Class Imbalance Handling Study (`outputs/results/imbalance_study.json` + `outputs/figures/pre_01_imbalance_comparison.png`):**
     - Compare 3 strategies on validation set:
       1. No imbalance handling (raw imbalanced training set)
       2. Cost-sensitive **Balanced Class Weights** (`class_weight='balanced'`)
       3. **SMOTE / Random Oversampling** on training features
     - Report exact class counts before/after and Macro-F1 / LOW-class Recall gains -> justify the winning strategy used downstream.
2. **Five Feature Representations + Quantitative Ablation Study (`outputs/results/feature_ablation.json` + `outputs/figures/fe_01_ablation_study.png`):**
   - **Feature Set 1 — Bag-of-Words (BoW):** `CountVectorizer(max_features=20000, ngram_range=(1,1))`
   - **Feature Set 2 — TF-IDF (Unigrams + Bigrams):** `TfidfVectorizer(max_features=25000, ngram_range=(1,2), sublinear_tf=True, min_df=3, max_df=0.90)`
   - **Feature Set 3 — 20 Domain-Specific Cybersecurity Features:**
     - *Attack Vector / Auth cues:* `is_remote`, `is_local`, `is_unauthenticated`, `requires_user_interaction`, `requires_authenticated`
     - *Vulnerability / Impact cues:* `has_rce_arbitrary_code`, `has_sqli`, `has_xss`, `has_dos_crash`, `has_buffer_overflow`, `has_priv_escalation`, `has_info_disclosure`, `has_auth_bypass`, `has_path_traversal`, `has_csrf_ssrf`
     - *Structural cues:* `char_len`, `word_count`, `avg_word_len`, `uppercase_acronym_count`, `has_version_or_cwe_ref`
   - **Feature Set 4 — Dense Word2Vec Embeddings (100-dim):** Trained on the training CVE corpus (mean + TF-IDF weighted sentence vectors).
   - **Feature Set 5 — Contextual BERT Embeddings (384/512-dim):** Extracted from pretrained lightweight BERT encoder (`prajjwal1/bert-small` or `sentence-transformers/all-MiniLM-L6-v2`) with batch CPU inference & cached to disk.
   - **Combined Representation:** `TF-IDF + Scaled Domain Features` (sparse `hstack`) and `SVD(TF-IDF) + Domain + Word2Vec` for tree/boosting models.
   - Run controlled ablation study with Logistic Regression & LightGBM to quantify exact Macro-F1 gain of each feature set!
3. Commit & push Phase 3 as **aljavin**.

**Exit Criteria:** Clean stratified splits saved, preprocessing & imbalance ablation tables + charts generated, all 5 feature sets verified with zero leakage, pushed to GitHub.

---

### Phase 4: Classical Machine Learning & Ensemble Model Development (7 Models, 4 Families)
**Owner:** Akhtaruzzaman Anik  
**Tasks:**
1. Build and run `src/04_train_classical_ml.py` to train, validate, and test **7 baseline models across 4 algorithm families**:
   - **Family 1 — Linear Models:**
     1. **Logistic Regression** (TF-IDF + Domain Features, `class_weight='balanced'`)
     2. **Calibrated Linear SVM (`LinearSVC` + `CalibratedClassifierCV`)** (TF-IDF + Domain Features, `class_weight='balanced'`)
   - **Family 2 — Probabilistic / Bayesian Models:**
     3. **Multinomial Naive Bayes** (BoW / TF-IDF)
     4. **Complement Naive Bayes** (TF-IDF — specifically suited for skewed/imbalanced classes)
   - **Family 3 — Tree-Based Models:**
     5. **Decision Tree Classifier** (TF-IDF + Domain Features, `class_weight='balanced'`)
   - **Family 4 — Ensemble & Gradient Boosting Models:**
     6. **Random Forest Classifier** (TF-IDF + Domain Features, `class_weight='balanced_subsample'`)
     7. **LightGBM Classifier** (Top TF-IDF / TruncatedSVD + 20 Domain Features + Word2Vec Embeddings, `class_weight='balanced'`)
2. Log validation & test metrics (Accuracy, Macro-P/R/F1, Weighted-F1, Macro ROC-AUC, training time, inference latency) to `outputs/results/classical_models_results.json`.
3. Save fitted vectorizers, domain extractor, and baseline classical models to `models/`.
4. Commit & push Phase 4 as **Akhtaruzzaman Anik**.

**Exit Criteria:** All 7 classical/ensemble models trained cleanly, metrics verified and logged, artifacts saved, pushed to GitHub.

---

### Phase 5: Deep Learning & Transformer Model Development (3 Models, 3 Families)
**Owner:** aljavin  
**CPU / 8 GB RAM Optimization Strategy:**
- Strict memory control (`gc.collect()`, `batch_size=32` for CNN/BiLSTM, `batch_size=16` with gradient accumulation for BERT, `max_seq_len=128` verified against EDA 95th percentile CVE length, `torch.set_num_threads(6)`).
- Early stopping on validation Macro-F1 + best checkpoint saving.

**Tasks:**
1. Build and run `src/05_train_deep_learning.py` (PyTorch CPU):
   - **Family 5 — Convolutional Neural Network (CNN for Text):**
     8. **Multi-Kernel 1D-CNN (`TextCNN` — Kim 2014 architecture):** Embedding layer initialized with our trained CVE Word2Vec vectors -> parallel Conv1D filters (`kernel_size = 3, 4, 5`, 100 filters each) -> Global Max Pooling -> Dropout (0.5) -> Linear classifier; trained with **class-weighted CrossEntropyLoss** & AdamW.
   - **Family 6 — Recurrent Neural Network (RNN/LSTM/GRU):**
     9. **Bidirectional LSTM with Additive Self-Attention (`BiLSTM-Attention`):** Word2Vec-initialized Embeddings -> 2-layer Bidirectional LSTM -> Learned Attention Pooling layer *(returns token-level attention weights directly usable for XAI in Phase 7!)* -> Dropout -> Linear classifier; class-weighted CrossEntropyLoss & AdamW.
   - Save training/validation loss & Macro-F1 learning curves (`outputs/figures/dl_01_learning_curves.png`).
2. Build and run `src/06_train_transformer.py` (Hugging Face `transformers` + PyTorch CPU):
   - **Family 7 — Transformer-Based Model (BERT Family):**
     10. **Fine-Tuned BERT (`prajjwal1/bert-small` — 4 layers, 512 hidden, 8 attention heads, 29M params; or `distilbert-base-uncased` benchmarked first for runtime):**
         - Genuine pretrained BERT architecture fine-tuned end-to-end on CVE descriptions (`max_length=128`, 3–4 epochs, AdamW + linear warmup, class-weighted CrossEntropyLoss, gradient clipping).
         - Extract and save attention weights & probabilities on test set for Phase 6 & 7!
         - Save learning curve (`outputs/figures/dl_02_bert_training_curve.png`).
3. Log all 3 neural/transformer model metrics & runtimes to `outputs/results/dl_transformer_results.json`.
4. Commit & push Phase 5 as **aljavin**.

**Exit Criteria:** All 3 neural models (TextCNN, BiLSTM-Attention, Fine-Tuned BERT) trained cleanly on local CPU without OOM, learning curves & test predictions saved, total = **10 Models across 7 Families**, pushed to GitHub.

---

### Phase 6: Hyperparameter Tuning (>= 4 Models) & Comprehensive Model Evaluation
**Owner:** Akhtaruzzaman Anik  
**Tasks:**
1. Build and run `src/07_hyperparameter_tuning.py` — tune **4 distinct models** using **3 distinct optimization methods** and compare **Before vs. After Tuning**:
   - **Model 1 — Logistic Regression (`GridSearchCV`, 5-fold Stratified CV):**
     - Search space: `C ∈ {0.1, 0.5, 1.0, 2.0, 5.0}`, `ngram_range ∈ {(1,1), (1,2), (1,3)}`, `sublinear_tf ∈ {True, False}`, `max_features ∈ {15000, 30000, 50000}`.
   - **Model 2 — LinearSVC / Random Forest (`RandomizedSearchCV`, 5-fold Stratified CV, 20 iterations):**
     - Search space: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features` (and SVM `C` / calibration method).
   - **Model 3 — LightGBM (`Optuna` Bayesian Optimization — TPE Sampler, 25–30 trials):**
     - Search space: `num_leaves`, `learning_rate`, `max_depth`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `n_estimators`.
   - **Model 4 — BiLSTM-Attention (Structured Validation Tuning):**
     - Search space: `hidden_dim ∈ {64, 128}`, `dropout ∈ {0.3, 0.5}`, `lr ∈ {5e-4, 1e-3, 2e-3}` -> compare baseline vs. tuned architecture on held-out Test Set.
   - Save exact before/after metrics (`outputs/results/tuning_comparison.json`) & visualization (`outputs/figures/tune_01_before_after_comparison.png` + `outputs/figures/tune_02_optuna_history.png`).
   - Save tuned best models to `models/` for Streamlit deployment.
2. Build and run `src/08_evaluate_all.py` — Unified Held-Out Test Set Evaluation across **all 10+ models (baselines + tuned)**:
   - Master leaderboard CSV & JSON (`outputs/results/master_leaderboard.csv`, `master_leaderboard.json`): Accuracy, Macro-Precision, Macro-Recall, **Macro-F1**, Weighted-F1, **Macro ROC-AUC (OvR)**, Weighted ROC-AUC, Train Time (s), Inference Time (ms/sample).
   - Per-class classification reports (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) for top models.
   - **Evaluation Visualizations (300 DPI):**
     - `eval_01_model_comparison_bar.png` — Grouped comparison of Accuracy, Macro-F1, Weighted-F1, and ROC-AUC across all 10 models (grouped by family).
     - `eval_02_confusion_matrices.png` — 2×2 grid of normalized + raw Confusion Matrices (Best Linear, Tuned LightGBM, BiLSTM-Attention, Fine-Tuned BERT).
     - `eval_03_roc_curves_multiclass.png` — Multi-class One-vs-Rest ROC curves (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL` + Macro-average) for top models.
     - `eval_04_per_class_f1_heatmap.png` — Per-class F1-score heatmap across all 10 models (shows which model handles minority `LOW` and `CRITICAL` classes best!).
     - `eval_05_accuracy_vs_latency.png` — Macro-F1 vs. Inference Speed scatter plot (practical SOC deployment trade-off).
   - **Qualitative Error Analysis (`outputs/results/error_analysis.json`):** Extract and categorize top misclassified test CVEs (e.g., `HIGH` predicted as `CRITICAL` due to ambiguous privilege/authentication wording) for the Discussion section.
3. Commit & push Phase 6 as **Akhtaruzzaman Anik**.

**Exit Criteria:** 4 models tuned with genuine before/after gains logged; full 10-model evaluation tables, 5 evaluation figures, and error analysis complete; pushed to GitHub.

---

### Phase 7: Explainable AI (XAI) & Model Interpretation
**Owner:** aljavin  
**Tasks:**
1. Build and run `src/09_xai_analysis.py` implementing **4 complementary XAI methods**:
   - **Method 1 — LIME (`LimeTextExplainer`):**
     - Generate local word-level explanations on 4 representative test CVEs (1 `CRITICAL` RCE/unauthenticated, 1 `HIGH` SQLi/Buffer Overflow, 1 `MEDIUM` XSS/DoS, 1 `LOW` Local Info Disclosure).
     - Save interactive HTML files (`outputs/xai/lime_*.html`) AND clean 300 DPI matplotlib summary figure (`outputs/figures/xai_01_lime_case_studies.png`).
   - **Method 2 — SHAP (`shap.LinearExplainer` + `shap.TreeExplainer`):**
     - Global SHAP importance across top TF-IDF n-grams per severity class (`outputs/figures/xai_02_shap_global_tfidf.png`).
     - TreeSHAP beeswarm/bar summary for our **20 Cybersecurity Domain Features** in Tuned LightGBM (`outputs/figures/xai_03_shap_domain_features.png`) showing how `is_unauthenticated`, `has_rce_arbitrary_code`, `is_remote`, `has_xss`, `is_local` shift severity predictions!
   - **Method 3 — Deep Learning & Transformer Attention / Saliency Visualization:**
     - Extract token-level attention weights from **BiLSTM-Attention** and last-layer `[CLS]` self-attention from **Fine-Tuned BERT** on real CRITICAL/HIGH/MEDIUM/LOW CVE advisories.
     - Render color-coded token saliency heatmaps (`outputs/figures/xai_04_attention_saliency.png`).
   - **Method 4 — Global Discriminative Feature Importance:**
     - Top positive/negative weighted n-grams per severity class from Tuned Logistic Regression (`outputs/figures/xai_05_top_discriminative_terms.png`).
2. Save structured XAI summary (`outputs/results/xai_summary.json`) for Report & Slides.
3. Commit & push Phase 7 as **aljavin**.

**Exit Criteria:** All 4 XAI techniques executed, 5 crisp XAI figures + LIME HTMLs generated and verified, pushed to GitHub.

---

### Phase 8: End-to-End Streamlit Web Application (`VulnGuard NLP`)
**Owner:** Akhtaruzzaman Anik *(Co-authored-by: aljavin)*  
**Tasks:**
1. Build **`app.py`** — a clean, responsive, dark-cybersecurity-accented Streamlit web application with **4 interactive tabs**:
   - **Tab 1 — Live CVE Severity Analyzer:**
     - Text box to paste any real or custom vulnerability description + 4 one-click realistic sample CVE buttons (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`).
     - Model selector dropdown (Fine-Tuned BERT, Tuned Logistic Regression, Tuned LightGBM, BiLSTM-Attention, Ensemble Voting).
     - Real-time outputs: Color-coded CVSS severity badge, confidence gauge & 4-class probability bar chart, extracted Cybersecurity Risk Indicators (Remote/Local, Unauthenticated, RCE/SQLi/XSS/Overflow flags), and **live LIME / word-level attribution highlighting** directly overlaid on the CVE text!
   - **Tab 2 — Batch CSV Vulnerability Triage:**
     - Upload any CSV with a `DESCRIPTION` column (or load a built-in sample batch of test CVEs) -> run bulk severity classification -> visualize severity distribution pie/bar chart -> download prioritized triage report CSV.
   - **Tab 3 — Model Benchmarks & Tuning Lab:**
     - Interactive Plotly charts comparing all 10 models (Accuracy, Macro-F1, Weighted-F1, ROC-AUC, Latency), Before vs. After Tuning comparison, Confusion Matrices, and ROC Curves.
   - **Tab 4 — EDA & Explainable AI Explorer:**
     - Interactive showcase of dataset insights, Word Clouds, Co-occurrence Network, SHAP global explanations, and Attention Saliency heatmaps.
2. Launch Streamlit locally (`streamlit run app.py`), verify zero runtime/console errors, test live prediction + LIME + batch CSV triage, and capture high-resolution UI screenshots (`outputs/screenshots/app_tab1_analyzer.png`, `app_tab2_batch.png`, `app_tab3_benchmarks.png`, `app_tab4_xai.png`) for the Report & Slides!
3. Commit & push Phase 8 as **Akhtaruzzaman Anik** with `Co-authored-by: aljavin`.

**Exit Criteria:** Streamlit app runs smoothly locally with zero errors, all 4 tabs tested, clean screenshots saved, pushed to GitHub.

---

### Phase 9: Final Deliverables — Jupyter Notebook, 17-Section PDF Report, Presentation Slides & GitHub README
**Split Ownership:**
- **Phase 9A (aljavin):** Reproducible Jupyter Notebook + Presentation Slides (`.pptx`)
- **Phase 9B (Akhtaruzzaman Anik, co-authored with aljavin):** Complete 17-Section Academic PDF Report + Final GitHub `README.md`

**Tasks — Phase 9A (aljavin):**
1. **`notebooks/CSE432_CVE_Severity_NLP_Pipeline.ipynb`:**
   - Complete, well-structured Jupyter Notebook walking sequentially through all 10 guideline sections (Problem Definition -> Dataset -> EDA -> Preprocessing -> Feature Engineering -> 10 Models -> Tuning -> Evaluation -> XAI -> App Demo) with clean markdown narration, code cells, and embedded outputs/figures.
2. **`presentation/CSE432_NLP_Presentation.pptx`:**
   - **17 professionally styled slides** (modern dark-navy/cyan cybersecurity aesthetic, crisp typography, zero text overflow) containing:
     1. Title Slide (VulnGuard NLP, CSE432, Team Members)
     2. Problem Statement & Motivation (Why Automated CVE Triage Matters)
     3. Dataset Overview & Filtering Strategy (NVD CVSS v3 Corpus)
     4. EDA Insights — Class Imbalance & Text Lengths (with real plots)
     5. EDA Insights — Word Clouds, N-Grams & Co-occurrence Network
     6. Data Preprocessing & Class Imbalance Handling
     7. Feature Engineering — 5 Representations & Ablation Results
     8. Model Architecture Portfolio (10 Models across 7 Families)
     9. Deep Learning & Fine-Tuned BERT Architecture + Learning Curves
     10. Hyperparameter Tuning (Grid, Random, Optuna, DL — Before vs. After)
     11. Experimental Results — Full 10-Model Leaderboard
     12. Confusion Matrices & Multi-Class ROC-AUC Curves
     13. Explainable AI — LIME & SHAP Case Studies
     14. Explainable AI — Attention Saliency & Domain Feature Insights
     15. End-to-End Application — *VulnGuard NLP* Streamlit Demo (real screenshots)
     16. Error Analysis, Discussion & Future Work
     17. Conclusion & Q&A
   - Visually convert/inspect slides to verify layout quality (no overlapping text or clipped images).
3. Commit & push Phase 9A as **aljavin**.

**Tasks — Phase 9B (Akhtaruzzaman Anik, co-authored with aljavin):**
1. **`report/CSE432_NLP_Project_Report.pdf`:**
   - Professionally typeset academic PDF report (built via ReportLab with custom page headers/footers, page numbers, table of contents, numbered Figures `Figure 1..N`, numbered Tables `Table 1..M`, proper captions, and IEEE references) containing **ALL 17 mandatory sections from `CSE432_NLP_Project_Guidelines.pdf`**:
     1. **Cover Page** (Department of CSE, CSE432: NLP, Project Title, Team Members & IDs, Course Instructor, Submission Date)
     2. **Abstract**
     3. **Introduction** (Background, Real-world Motivation, Problem Statement, Objectives)
     4. **Literature Review / Related Work** (Survey of classical ML, CNN/LSTM, and BERT-based CVE severity & cybersecurity NLP papers with citations)
     5. **Dataset Description** (NVD source, Hugging Face URL, schema, temporal CVSS v3 filtering, sample rows)
     6. **Exploratory Data Analysis** (All EDA statistics + embedded numbered Figures & Tables)
     7. **Data Preprocessing** (Pipeline diagram/steps, Stemming vs. Lemmatization table, Split strategy, Class Imbalance Handling experiments)
     8. **Feature Engineering** (Detailed justification of BoW, TF-IDF, Word2Vec, BERT embeddings, 20 Domain Features + Ablation table & chart)
     9. **Model Development** (Formulation & architecture of all 10 models across 7 families)
     10. **Hyperparameter Tuning** (Grid Search, Random Search, Optuna Bayesian Optimization, DL tuning + Before/After table & plots)
     11. **Experimental Results and Evaluation** (Master 10-model leaderboard, per-class F1, Confusion Matrices, ROC-AUC curves, latency trade-offs, error analysis)
     12. **Explainability and Interpretation** (LIME case studies, SHAP global/domain plots, BiLSTM/BERT attention saliency heatmaps, domain feature importance)
     13. **End-to-End Application Description** (*VulnGuard NLP* Streamlit architecture, feature breakdown, live UI screenshots)
     14. **Discussion** (Key insights, classical vs. DL vs. Transformer on CPU constraints, limitations, real-world SOC applicability)
     15. **Conclusion and Future Work** (Summary of contributions + future extensions: CVSS v4 vectors, domain-pretrained SecBERT/CySecBERT, live NVD API feed)
     16. **References** (18–25 properly formatted IEEE academic references)
     17. **Appendix** (Repository layout, reproducibility guide, full hyperparameter search spaces, complete per-model classification reports)
   - Render & visually inspect PDF pages to guarantee clean typography, page breaks, and zero clipped figures/tables!
2. **`README.md`:** Polished GitHub README with project badges, architecture overview, benchmark table, Streamlit quickstart, screenshots, dataset citation, and contributor credits.
3. Commit & push Phase 9B as **Akhtaruzzaman Anik** with `Co-authored-by: aljavin`.

**Exit Criteria:** Every single deliverable from `CSE432_NLP_Project_Guidelines.pdf` verified locally and pushed cleanly to GitHub under both collaborators' names.

---

## 5. Information Needed Before Starting Phase 0

Before we execute **Phase 0**, please confirm/share:
1. **GitHub Repository URL:** `https://github.com/akhtaruzzamananik/NLP-Project.git` *(Confirmed)*
2. **`aljavin`'s Git Author Name & Email:** `Al-Javin <aljavin2002@gmail.com>` *(Confirmed)*
3. **Cover Page Details:** University: **Daffodil International University (DIU)**, Department: **Dept. of CSE**, Semester: **Fall 2026**, Course Teacher / Supervisor: **Ms. Samia Nawshin (Assistant Professor, Dept. of CSE, DIU)**, Group Members: **Akhtaruzzaman Anik (`232-15-252`)**, **Al-Javin Nishu (`232-15-226`)**, **Rayan Ahmed (`232-15-847`)**, **Alzubair Ahmed (`232-15-591`)**, **Nafis Sadiq (`232-15-895`)** *(Confirmed)*.
