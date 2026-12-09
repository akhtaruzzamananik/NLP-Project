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
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE_DIR / "transformers"))
os.environ.setdefault("NLTK_DATA", str(HF_CACHE_DIR / "nltk_data"))

# ---------------------------------------------------------------------------
# Reproducibility & Hardware Settings (Intel Core i5-1135G7 4C/8T, 8 GB RAM)
# ---------------------------------------------------------------------------
SEED = 42
N_JOBS = 4
CPU_TORCH_THREADS = 6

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
TRANSFORMER_MODEL_NAME = "prajjwal1/bert-small"

# Team & Project Metadata
PROJECT_TITLE = "VulnGuard NLP: Automated Multi-Class CVE Vulnerability Severity Classification with Explainable AI"
COURSE_CODE = "CSE432: Natural Language Processing"
REPO_URL = "https://github.com/akhtaruzzamananik/NLP-Project"
TEAM_MEMBERS = [
    {"name": "Akhtaruzzaman Anik", "email": "akhtaruzzamananik31@gmail.com", "github": "akhtaruzzamananik"},
    {"name": "Al-Javin", "email": "aljavin2002@gmail.com", "github": "aljavin"},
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
