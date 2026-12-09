"""Phase 4: Train and benchmark 7 Classical ML & Ensemble NLP models across 4 families.

Families & Models (all fitted strictly on Train split, evaluated on Val & Held-Out Test):
  Family 1 — Linear Models:
    1. Logistic Regression (TF-IDF + 20 Domain Features, balanced class weights)
    2. Calibrated Linear SVM (LinearSVC + CalibratedClassifierCV, TF-IDF + 20 Domain)
  Family 2 — Probabilistic / Bayesian Models:
    3. Multinomial Naive Bayes (Bag-of-Words Unigrams)
    4. Complement Naive Bayes (TF-IDF 1-2 Grams — designed for imbalanced text)
  Family 3 — Tree-Based Models:
    5. Decision Tree Classifier (TF-IDF + 20 Domain Features, balanced)
  Family 4 — Ensemble & Gradient Boosting Models:
    6. Random Forest Classifier (TF-IDF + 20 Domain Features, balanced_subsample)
    7. LightGBM Classifier (Top-2500 TF-IDF + 20 Cybersecurity Domain Features, balanced)
"""

from __future__ import annotations

import json
import time
import warnings

from src.config import (
    LABELS,
    MODELS_DIR,
    N_JOBS,
    RESULTS_DIR,
    SEED,
    SPLITS_DIR,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
    ensure_directories,
)

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=UserWarning)

DOMAIN_SCALE_FACTOR = 0.25


def compute_full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    per_p = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_r = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_precision": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "weighted_recall": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc_macro": round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")), 4),
        "roc_auc_weighted": round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")), 4),
        "per_class_f1": {lbl: round(float(per_f1[i]), 4) for i, lbl in enumerate(LABELS)},
        "per_class_precision": {lbl: round(float(per_p[i]), 4) for i, lbl in enumerate(LABELS)},
        "per_class_recall": {lbl: round(float(per_r[i]), 4) for i, lbl in enumerate(LABELS)},
    }


def main() -> None:
    ensure_directories()
    print("[Phase 4] Loading stratified splits & pre-fitted Phase 3 feature extractors...", flush=True)

    train_df = pd.read_parquet(TRAIN_SPLIT_PATH)
    val_df = pd.read_parquet(VAL_SPLIT_PATH)
    test_df = pd.read_parquet(TEST_SPLIT_PATH)

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    tfidf_vec = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
    bow_vec = joblib.load(MODELS_DIR / "bow_vectorizer.joblib")
    dom_scaler = joblib.load(MODELS_DIR / "domain_scaler.joblib")

    X_tr_tfidf = tfidf_vec.transform(train_df["lemma_text"])
    X_va_tfidf = tfidf_vec.transform(val_df["lemma_text"])
    X_te_tfidf = tfidf_vec.transform(test_df["lemma_text"])

    X_tr_bow = bow_vec.transform(train_df["lemma_text"])
    X_va_bow = bow_vec.transform(val_df["lemma_text"])
    X_te_bow = bow_vec.transform(test_df["lemma_text"])

    X_tr_dom_raw = np.load(SPLITS_DIR / "domain_train.npy")
    X_va_dom_raw = np.load(SPLITS_DIR / "domain_val.npy")
    X_te_dom_raw = np.load(SPLITS_DIR / "domain_test.npy")

    X_tr_dom_s = dom_scaler.transform(X_tr_dom_raw) * DOMAIN_SCALE_FACTOR
    X_va_dom_s = dom_scaler.transform(X_va_dom_raw) * DOMAIN_SCALE_FACTOR
    X_te_dom_s = dom_scaler.transform(X_te_dom_raw) * DOMAIN_SCALE_FACTOR

    # Hybrid TF-IDF + 20 Domain features for Linear & Tree/RF models
    X_tr_hyb = hstack([X_tr_tfidf, csr_matrix(X_tr_dom_s)]).tocsr()
    X_va_hyb = hstack([X_va_tfidf, csr_matrix(X_va_dom_s)]).tocsr()
    X_te_hyb = hstack([X_te_tfidf, csr_matrix(X_te_dom_s)]).tocsr()

    # Compact named TF-IDF (2,500 features) + raw 20 Domain features for LightGBM (fast + TreeSHAP-friendly!)
    lgb_tfidf = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_df=0.90)
    X_tr_lgb_txt = lgb_tfidf.fit_transform(train_df["lemma_text"])
    X_va_lgb_txt = lgb_tfidf.transform(val_df["lemma_text"])
    X_te_lgb_txt = lgb_tfidf.transform(test_df["lemma_text"])
    joblib.dump(lgb_tfidf, MODELS_DIR / "lgbm_tfidf_vectorizer.joblib")

    X_tr_lgb = hstack([X_tr_lgb_txt, csr_matrix(X_tr_dom_raw)]).tocsr().astype(np.float32)
    X_va_lgb = hstack([X_va_lgb_txt, csr_matrix(X_va_dom_raw)]).tocsr().astype(np.float32)
    X_te_lgb = hstack([X_te_lgb_txt, csr_matrix(X_te_dom_raw)]).tocsr().astype(np.float32)

    model_specs = [
        (
            "logistic_regression",
            "Logistic Regression",
            "Linear Models",
            "TF-IDF (1-2g) + 20 Domain",
            LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=SEED),
            (X_tr_hyb, X_va_hyb, X_te_hyb),
            True,
        ),
        (
            "linear_svm",
            "Calibrated Linear SVM",
            "Linear Models",
            "TF-IDF (1-2g) + 20 Domain",
            CalibratedClassifierCV(
                LinearSVC(C=0.5, class_weight="balanced", random_state=SEED, max_iter=3000),
                cv=3,
                method="sigmoid",
            ),
            (X_tr_hyb, X_va_hyb, X_te_hyb),
            True,
        ),
        (
            "multinomial_nb",
            "Multinomial Naive Bayes",
            "Probabilistic / Bayesian",
            "Bag-of-Words Unigrams",
            MultinomialNB(alpha=1.0),
            (X_tr_bow, X_va_bow, X_te_bow),
            False,
        ),
        (
            "complement_nb",
            "Complement Naive Bayes",
            "Probabilistic / Bayesian",
            "TF-IDF (1-2g)",
            ComplementNB(alpha=1.0),
            (X_tr_tfidf, X_va_tfidf, X_te_tfidf),
            False,
        ),
        (
            "decision_tree",
            "Decision Tree",
            "Tree-Based Models",
            "TF-IDF (1-2g) + 20 Domain",
            DecisionTreeClassifier(max_depth=25, min_samples_leaf=4, class_weight="balanced", random_state=SEED),
            (X_tr_hyb, X_va_hyb, X_te_hyb),
            False,
        ),
        (
            "random_forest",
            "Random Forest",
            "Ensemble / Boosting",
            "TF-IDF (1-2g) + 20 Domain",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=40,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=N_JOBS,
                random_state=SEED,
            ),
            (X_tr_hyb, X_va_hyb, X_te_hyb),
            False,
        ),
        (
            "lightgbm",
            "LightGBM",
            "Ensemble / Boosting",
            "Top-2.5k TF-IDF + 20 Domain",
            lgb.LGBMClassifier(
                objective="multiclass",
                num_class=len(LABELS),
                n_estimators=250,
                learning_rate=0.08,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                class_weight="balanced",
                n_jobs=N_JOBS,
                random_state=SEED,
                verbose=-1,
            ),
            (X_tr_lgb, X_va_lgb, X_te_lgb),
            True,
        ),
    ]

    results: list[dict] = []
    saved_probs: dict[str, np.ndarray] = {}

    print(
        f"\n{'Model':26s} | {'Family':24s} | {'Val MacF1':9s} | {'Test Acc':8s} | {'Test MacF1':10s} | {'Test WtF1':9s} | {'ROC-AUC':7s} | {'Train(s)':8s}",
        flush=True,
    )
    print("-" * 118, flush=True)

    for key, display_name, family, feat_desc, model, (Xtr, Xva, Xte), save_artifact in model_specs:
        t0 = time.time()
        model.fit(Xtr, y_train)
        train_sec = round(time.time() - t0, 2)

        val_prob = model.predict_proba(Xva)
        val_pred = np.argmax(val_prob, axis=1)
        val_metrics = compute_full_metrics(y_val, val_pred, val_prob)

        t_inf0 = time.perf_counter()
        test_prob = model.predict_proba(Xte)
        inf_ms = round(((time.perf_counter() - t_inf0) / len(y_test)) * 1000.0, 4)
        test_pred = np.argmax(test_prob, axis=1)
        test_metrics = compute_full_metrics(y_test, test_pred, test_prob)

        saved_probs[f"{key}_val_prob"] = val_prob.astype(np.float32)
        saved_probs[f"{key}_test_prob"] = test_prob.astype(np.float32)

        if save_artifact:
            joblib.dump(model, MODELS_DIR / f"baseline_{key}.joblib", compress=3)

        entry = {
            "key": key,
            "model_name": display_name,
            "family": family,
            "features": feat_desc,
            "stage": "baseline",
            "train_time_sec": train_sec,
            "inference_ms_per_sample": inf_ms,
            "val": val_metrics,
            "test": test_metrics,
        }
        results.append(entry)

        print(
            f"{display_name:26s} | {family:24s} | {val_metrics['macro_f1']:9.4f} | "
            f"{test_metrics['accuracy']:8.4f} | {test_metrics['macro_f1']:10.4f} | "
            f"{test_metrics['weighted_f1']:9.4f} | {test_metrics['roc_auc_macro']:7.4f} | {train_sec:8.2f}",
            flush=True,
        )

    out_json = RESULTS_DIR / "classical_models_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS_DIR / "preds_classical.npz", **saved_probs)
    print(f"\n[Phase 4] Saved 7 classical/ensemble model results -> {out_json}", flush=True)
    print(f"[Phase 4] Saved test/val probability predictions  -> {RESULTS_DIR / 'preds_classical.npz'}", flush=True)


if __name__ == "__main__":
    main()
