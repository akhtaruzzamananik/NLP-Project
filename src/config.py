"""Central configuration for VulnGuard NLP (CSE432 Natural Language Processing Project)."""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project Paths (anchored on D:\NLP Project so C: drive stays clean)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
RESULTS_DIR = OUTPUTS_DIR / "results"
XAI_DIR = OUTPUTS_DIR / "xai"
SCREENSHOTS_DIR = OUTPUTS_DIR / "screenshots"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
REPORT_DIR = PROJECT_ROOT / "report"
PRESENTATION_DIR = PROJECT_ROOT / "presentation"
HF_CACHE_DIR = PROJECT_ROOT / "hf_cache"

# Route Hugging Face & NLTK caches onto D: drive
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_DATASETS_CACHE", str(HF_CACHE_DIR / "datasets"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("NLTK_DATA", str(HF_CACHE_DIR / "nltk_data"))

# ---------------------------------------------------------------------------
# Reproducibility & Hardware Settings (Intel Core i5-1135G7 4C/8T, 8 GB RAM)
# ---------------------------------------------------------------------------
SEED = 42
N_JOBS = 4
CPU_TORCH_THREADS = 4

# ---------------------------------------------------------------------------
# Dataset & Target Configuration
# ---------------------------------------------------------------------------
HF_DATASET_ID = "stasvinokur/cve-and-cwe-dataset-1999-2025"
HF_DATASET_URL = f"https://huggingface.co/datasets/{HF_DATASET_ID}"

CLEAN_DATASET_PATH = DATA_DIR / "cve_cvss3_clean.parquet"
TRAIN_SPLIT_PATH = SPLITS_DIR / "train.parquet"
VAL_SPLIT_PATH = SPLITS_DIR / "val.parquet"
TEST_SPLIT_PATH = SPLITS_DIR / "test.parquet"

# Ordered CVSS v3 qualitative severity classes
LABELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}
NUM_CLASSES = len(LABELS)

# Consistent color palette across all figures, XAI plots, slides, and Streamlit UI
SEVERITY_COLORS = {
    "LOW": "#2ECC71",       # Emerald green
    "MEDIUM": "#F39C12",    # Amber
    "HIGH": "#E67E22",      # Deep orange
    "CRITICAL": "#E74C3C",  # Crimson red
}

# Split ratios (Stratified 70 / 15 / 15)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Transformer & Deep Learning CPU-safe defaults
MAX_SEQ_LEN = 128
TRANSFORMER_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Team & Project Metadata
PROJECT_TITLE = "VulnGuard NLP: Automated Multi-Class CVE Vulnerability Severity Classification with Explainable AI"
UNIVERSITY_NAME = "Daffodil International University"
DEPARTMENT_NAME = "Department of Computer Science and Engineering"
COURSE_CODE = "CSE432: Natural Language Processing"
SEMESTER_LABEL = "Fall 2026"
SECTION_LABEL = "65_G"
INSTRUCTOR_NAME = "Ms. Samia Nawshin"
INSTRUCTOR_DESIGNATION = "Assistant Professor, Dept. of CSE, DIU"
DIU_LOGO_PATH = PROJECT_ROOT / "assets" / "diu_logo.png"
REPO_URL = "https://github.com/akhtaruzzamananik/NLP-Project"
LIVE_APP_URL = "https://vulnguard-nlp.streamlit.app/"
TEAM_MEMBERS = [
    {"initials": "AA", "name": "Akhtaruzzaman Anik", "student_id": "232-15-252", "email": "akhtaruzzamananik31@gmail.com", "github": "akhtaruzzamananik", "role": "Architecture, EDA, Modeling, Tuning & App Engineering"},
    {"initials": "AN", "name": "Al-Javin Nishu", "student_id": "232-15-226", "email": "aljavin2002@gmail.com", "github": "aljavin", "role": "Dataset Pipeline, Feature Engineering, Deep Learning & XAI"},
    {"initials": "RA", "name": "Rayan Ahmed", "student_id": "232-15-847", "email": "", "github": "", "role": "Explainability (LIME/SHAP/Attention) & Error Auditing"},
    {"initials": "ZA", "name": "Alzubair Ahmed", "student_id": "232-15-591", "email": "", "github": "", "role": "Hyperparameter Optimization & Benchmark Verification"},
    {"initials": "NS", "name": "Nafis Sadiq", "student_id": "232-15-895", "email": "", "github": "", "role": "Technical Documentation, Visualization & Presentation"},
]


def ensure_directories() -> None:
    """Create all project directories if they do not exist."""
    for path in [
        DATA_DIR,
        SPLITS_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        FIGURES_DIR,
        RESULTS_DIR,
        XAI_DIR,
        SCREENSHOTS_DIR,
        NOTEBOOKS_DIR,
        REPORT_DIR,
        PRESENTATION_DIR,
        HF_CACHE_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
