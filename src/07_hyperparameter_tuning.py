"""Phase 6A: Hyperparameter Tuning of 4 Models across 3+ Optimization Strategies.

Tuned Models & Methods (Before vs. After Comparison on Held-Out Test Set):
  1. Logistic Regression -> Grid Search (GridSearchCV, 5-fold Stratified CV)
  2. Random Forest       -> Randomized Search (RandomizedSearchCV, 3-fold Stratified CV)
  3. LightGBM            -> Bayesian Optimization (Optuna TPE Sampler, 25 trials)
  4. TextCNN (1D-CNN)    -> Structured Validation Architecture & Optimizer Search (6 configs)

Also constructs a Validation-Weighted Soft-Voting Ensemble across top diverse families.
"""

from __future__ import annotations

import copy
import json
import time
import warnings

from src.config import (
    CPU_TORCH_THREADS,
    FIGURES_DIR,
    LABELS,
    MAX_SEQ_LEN,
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
from src.dl_models import (
    SequenceDataset,
    TextCNN,
    compute_smoothed_class_weights,
    dynamic_pad_collate,
    encode_texts,
    load_word2vec_embedding_matrix,
)

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(CPU_TORCH_THREADS)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = np.argmax(y_prob, axis=1)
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


def make_sample_weights(y: np.ndarray, power: float) -> np.ndarray:
    counts = np.bincount(y, minlength=len(LABELS)).astype(np.float64)
    cls_w = np.power(len(y) / (len(LABELS) * np.maximum(counts, 1.0)), power)
    cls_w = cls_w / cls_w.mean()
    return cls_w[y]


def make_class_weight_dict(y: np.ndarray, power: float) -> dict[int, float]:
    counts = np.bincount(y, minlength=len(LABELS)).astype(np.float64)
    cls_w = np.power(len(y) / (len(LABELS) * np.maximum(counts, 1.0)), power)
    cls_w = cls_w / cls_w.mean()
    return {i: round(float(cls_w[i]), 4) for i in range(len(LABELS))}


@torch.inference_mode()
def predict_dl(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, float]:
    model.eval()
    probs = []
    t0 = time.perf_counter()
    n = 0
    for ids, lengths, _ in loader:
        probs.append(torch.softmax(model(ids, lengths), dim=-1).cpu().numpy())
        n += len(ids)
    ms = round(((time.perf_counter() - t0) / max(1, n)) * 1000.0, 4)
    return np.vstack(probs).astype(np.float32), ms


def plot_before_after(comparisons: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    models = [c["model_name"] for c in comparisons]
    x = np.arange(len(models))
    w = 0.34

    # Left: Macro-F1 Before vs After
    b_f1 = [c["before_test"]["macro_f1"] for c in comparisons]
    a_f1 = [c["after_test"]["macro_f1"] for c in comparisons]
    bars1 = axes[0].bar(x - w / 2, b_f1, w, label="Before Tuning (Baseline)", color="#7F8C8D", edgecolor="#222")
    bars2 = axes[0].bar(x + w / 2, a_f1, w, label="After Tuning", color="#E67E22", edgecolor="#222")
    for b, a, bar_b, bar_a in zip(b_f1, a_f1, bars1, bars2):
        delta = a - b
        sign = "+" if delta >= 0 else ""
        axes[0].text(bar_b.get_x() + bar_b.get_width() / 2, b + 0.008, f"{b:.4f}", ha="center", va="bottom", fontsize=8.3)
        axes[0].text(
            bar_a.get_x() + bar_a.get_width() / 2,
            a + 0.008,
            f"{a:.4f}\n({sign}{delta:.4f})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#1E8449" if delta >= 0 else "#C0392B",
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, fontsize=9.2)
    axes[0].set_title("Hyperparameter Tuning Impact: Held-Out Test Macro-F1")
    axes[0].set_ylabel("Macro F1-Score")
    axes[0].set_ylim(0.55, 0.78)
    axes[0].legend(frameon=True, loc="upper left")
    axes[0].grid(axis="x", visible=False)

    # Right: Accuracy & Macro ROC-AUC Before vs After
    b_acc = [c["before_test"]["accuracy"] for c in comparisons]
    a_acc = [c["after_test"]["accuracy"] for c in comparisons]
    b_auc = [c["before_test"]["roc_auc_macro"] for c in comparisons]
    a_auc = [c["after_test"]["roc_auc_macro"] for c in comparisons]

    w2 = 0.20
    axes[1].bar(x - 1.5 * w2, b_acc, w2, label="Acc (Before)", color="#95A5A6", edgecolor="#222")
    axes[1].bar(x - 0.5 * w2, a_acc, w2, label="Acc (After)", color="#2E86AB", edgecolor="#222")
    axes[1].bar(x + 0.5 * w2, b_auc, w2, label="AUC (Before)", color="#BDC3C7", edgecolor="#222")
    axes[1].bar(x + 1.5 * w2, a_auc, w2, label="AUC (After)", color="#2ECC71", edgecolor="#222")

    for i in range(len(models)):
        axes[1].text(x[i] - 0.5 * w2, a_acc[i] + 0.008, f"{a_acc[i]:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1B4F72")
        axes[1].text(x[i] + 1.5 * w2, a_auc[i] + 0.008, f"{a_auc[i]:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#196F3D")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=9.2)
    axes[1].set_title("Hyperparameter Tuning Impact: Accuracy & Macro ROC-AUC")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.60, 0.96)
    axes[1].legend(frameon=True, ncol=2, loc="upper left", fontsize=8.3)
    axes[1].grid(axis="x", visible=False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "tune_01_before_after_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_optuna_history(study: optuna.Study) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    trials = [t for t in study.trials if t.value is not None]
    nums = [t.number + 1 for t in trials]
    vals = [t.value for t in trials]
    best_so_far = np.maximum.accumulate(vals)

    axes[0].scatter(nums, vals, color="#2E86AB", alpha=0.75, s=42, label="Trial Val Macro-F1")
    axes[0].plot(nums, best_so_far, color="#E74C3C", linewidth=2.2, label="Best Objective Value")
    axes[0].set_title("Optuna Bayesian Optimization History (LightGBM)")
    axes[0].set_xlabel("Trial Number")
    axes[0].set_ylabel("Validation Macro-F1")
    axes[0].legend(frameon=True)

    # Parameter importance
    importances = optuna.importance.get_param_importances(study)
    items = list(importances.items())[:8][::-1]
    axes[1].barh([k for k, _ in items], [v for _, v in items], color="#8E44AD", alpha=0.88, edgecolor="#222")
    for idx, (_, v) in enumerate(items):
        axes[1].text(v + 0.01, idx, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_title("Hyperparameter Importance (fANOVA — Optuna LightGBM)")
    axes[1].set_xlabel("Relative Importance")
    axes[1].set_xlim(0, max(v for _, v in items) * 1.20)
    axes[1].grid(axis="y", visible=False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "tune_02_optuna_history.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_directories()
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    train_df = pd.read_parquet(TRAIN_SPLIT_PATH)
    val_df = pd.read_parquet(VAL_SPLIT_PATH)
    test_df = pd.read_parquet(TEST_SPLIT_PATH)

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    # Load baseline benchmarks for exact Before vs. After tracking
    classical_res = {r["key"]: r for r in json.loads((RESULTS_DIR / "classical_models_results.json").read_text())}
    dl_res = {r["key"]: r for r in json.loads((RESULTS_DIR / "dl_transformer_results.json").read_text())}

    dom_scaler = joblib.load(MODELS_DIR / "domain_scaler.joblib")
    X_tr_dom_raw = np.load(SPLITS_DIR / "domain_train.npy")
    X_va_dom_raw = np.load(SPLITS_DIR / "domain_val.npy")
    X_te_dom_raw = np.load(SPLITS_DIR / "domain_test.npy")

    X_tr_dom_s = dom_scaler.transform(X_tr_dom_raw) * 0.25
    X_va_dom_s = dom_scaler.transform(X_va_dom_raw) * 0.25
    X_te_dom_s = dom_scaler.transform(X_te_dom_raw) * 0.25

    tfidf_base = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
    X_tr_hyb_base = hstack([tfidf_base.transform(train_df["lemma_text"]), csr_matrix(X_tr_dom_s)]).tocsr()
    X_va_hyb_base = hstack([tfidf_base.transform(val_df["lemma_text"]), csr_matrix(X_va_dom_s)]).tocsr()
    X_te_hyb_base = hstack([tfidf_base.transform(test_df["lemma_text"]), csr_matrix(X_te_dom_s)]).tocsr()

    comparisons: list[dict] = []
    tuned_probs: dict[str, np.ndarray] = {}

    # -----------------------------------------------------------------------
    # 1. Logistic Regression — Grid Search (5-fold Stratified CV)
    # -----------------------------------------------------------------------
    print("\n[Phase 6A - 1/4] Tuning Logistic Regression via GridSearchCV (5-fold CV)...", flush=True)
    t0 = time.time()
    lr_tfidf = TfidfVectorizer(max_features=35000, ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_df=0.90)
    X_tr_lr = hstack([lr_tfidf.fit_transform(train_df["lemma_text"]), csr_matrix(X_tr_dom_s)]).tocsr()
    X_va_lr = hstack([lr_tfidf.transform(val_df["lemma_text"]), csr_matrix(X_va_dom_s)]).tocsr()
    X_te_lr = hstack([lr_tfidf.transform(test_df["lemma_text"]), csr_matrix(X_te_dom_s)]).tocsr()

    w_soft = make_class_weight_dict(y_train, power=0.60)
    w_med = make_class_weight_dict(y_train, power=0.75)
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=SEED),
        param_grid={
            "C": [0.5, 1.5, 3.0, 5.0, 8.0],
            "class_weight": [w_soft, w_med, "balanced"],
        },
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        n_jobs=N_JOBS,
    )
    lr_grid.fit(X_tr_lr, y_train)
    lr_best = lr_grid.best_estimator_
    lr_tune_sec = round(time.time() - t0, 2)

    lr_val_prob = lr_best.predict_proba(X_va_lr).astype(np.float32)
    t_inf = time.perf_counter()
    lr_test_prob = lr_best.predict_proba(X_te_lr).astype(np.float32)
    lr_inf_ms = round(((time.perf_counter() - t_inf) / len(y_test)) * 1000.0, 4)

    lr_val_m = compute_metrics(y_val, lr_val_prob)
    lr_test_m = compute_metrics(y_test, lr_test_prob)
    joblib.dump(lr_tfidf, MODELS_DIR / "tuned_lr_tfidf.joblib", compress=3)
    joblib.dump(lr_best, MODELS_DIR / "tuned_logistic_regression.joblib", compress=3)
    tuned_probs["tuned_logistic_regression_val_prob"] = lr_val_prob
    tuned_probs["tuned_logistic_regression_test_prob"] = lr_test_prob

    comparisons.append({
        "key": "tuned_logistic_regression",
        "baseline_key": "logistic_regression",
        "model_name": "Logistic Regression",
        "family": "Linear Models",
        "method": "Grid Search (5-Fold CV)",
        "best_params": {k: str(v) for k, v in lr_grid.best_params_.items()} | {"ngram_range": "(1, 3)", "max_features": 35000, "min_df": 2},
        "cv_best_score": round(float(lr_grid.best_score_), 4),
        "tuning_time_sec": lr_tune_sec,
        "inference_ms_per_sample": lr_inf_ms,
        "before_test": classical_res["logistic_regression"]["test"],
        "after_val": lr_val_m,
        "after_test": lr_test_m,
    })
    print(
        f"  [LR GridSearch] Best C={lr_grid.best_params_['C']} | "
        f"Before Macro-F1={classical_res['logistic_regression']['test']['macro_f1']:.4f} -> "
        f"After Macro-F1={lr_test_m['macro_f1']:.4f} | Acc={lr_test_m['accuracy']:.4f} | AUC={lr_test_m['roc_auc_macro']:.4f} ({lr_tune_sec}s)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 2. Random Forest — Randomized Search (3-fold Stratified CV, 14 iters)
    # -----------------------------------------------------------------------
    print("\n[Phase 6A - 2/4] Tuning Random Forest via RandomizedSearchCV (3-fold CV)...", flush=True)
    t0 = time.time()
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=N_JOBS),
        param_distributions={
            "n_estimators": [200, 300, 400],
            "max_depth": [45, 65, 90, None],
            "min_samples_split": [2, 4, 8],
            "min_samples_leaf": [1, 2, 3],
            "max_features": ["sqrt", 0.03, 0.06],
            "class_weight": [w_soft, w_med, "balanced_subsample"],
        },
        n_iter=14,
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        random_state=SEED,
        n_jobs=1,  # RF already uses n_jobs=4 internally
    )
    rf_search.fit(X_tr_hyb_base, y_train)
    rf_best = rf_search.best_estimator_
    rf_tune_sec = round(time.time() - t0, 2)

    rf_val_prob = rf_best.predict_proba(X_va_hyb_base).astype(np.float32)
    t_inf = time.perf_counter()
    rf_test_prob = rf_best.predict_proba(X_te_hyb_base).astype(np.float32)
    rf_inf_ms = round(((time.perf_counter() - t_inf) / len(y_test)) * 1000.0, 4)

    rf_val_m = compute_metrics(y_val, rf_val_prob)
    rf_test_m = compute_metrics(y_test, rf_test_prob)
    tuned_probs["tuned_random_forest_val_prob"] = rf_val_prob
    tuned_probs["tuned_random_forest_test_prob"] = rf_test_prob

    comparisons.append({
        "key": "tuned_random_forest",
        "baseline_key": "random_forest",
        "model_name": "Random Forest",
        "family": "Ensemble / Boosting",
        "method": "Randomized Search (3-Fold CV)",
        "best_params": {k: str(v) for k, v in rf_search.best_params_.items()},
        "cv_best_score": round(float(rf_search.best_score_), 4),
        "tuning_time_sec": rf_tune_sec,
        "inference_ms_per_sample": rf_inf_ms,
        "before_test": classical_res["random_forest"]["test"],
        "after_val": rf_val_m,
        "after_test": rf_test_m,
    })
    print(
        f"  [RF RandomSearch] Best params={rf_search.best_params_} | "
        f"Before Macro-F1={classical_res['random_forest']['test']['macro_f1']:.4f} -> "
        f"After Macro-F1={rf_test_m['macro_f1']:.4f} | Acc={rf_test_m['accuracy']:.4f} | AUC={rf_test_m['roc_auc_macro']:.4f} ({rf_tune_sec}s)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 3. LightGBM — Bayesian Optimization (Optuna TPE, 25 Trials)
    # -----------------------------------------------------------------------
    print("\n[Phase 6A - 3/4] Tuning LightGBM via Optuna Bayesian Optimization (25 trials)...", flush=True)
    t0 = time.time()
    lgb_tfidf_tuned = TfidfVectorizer(max_features=3000, ngram_range=(1, 3), sublinear_tf=True, min_df=3, max_df=0.90)
    X_tr_lgb = hstack([lgb_tfidf_tuned.fit_transform(train_df["lemma_text"]), csr_matrix(X_tr_dom_raw)]).tocsr().astype(np.float32)
    X_va_lgb = hstack([lgb_tfidf_tuned.transform(val_df["lemma_text"]), csr_matrix(X_va_dom_raw)]).tocsr().astype(np.float32)
    X_te_lgb = hstack([lgb_tfidf_tuned.transform(test_df["lemma_text"]), csr_matrix(X_te_dom_raw)]).tocsr().astype(np.float32)

    def lgb_objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "multiclass",
            "num_class": len(LABELS),
            "n_estimators": trial.suggest_int("n_estimators", 220, 480),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.14, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 72),
            "max_depth": trial.suggest_int("max_depth", 5, 14),
            "min_child_samples": trial.suggest_int("min_child_samples", 12, 55),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.40, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 3.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 8.0, log=True),
            "n_jobs": N_JOBS,
            "random_state": SEED,
            "verbose": -1,
        }
        w_pow = trial.suggest_float("weight_power", 0.45, 0.95)
        sw = make_sample_weights(y_train, power=w_pow)
        clf = lgb.LGBMClassifier(**params)
        clf.fit(
            X_tr_lgb,
            y_train,
            sample_weight=sw,
            eval_set=[(X_va_lgb, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        preds = clf.predict(X_va_lgb)
        return float(f1_score(y_val, preds, average="macro", zero_division=0))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lgb_objective, n_trials=25, show_progress_bar=False)
    best_p = dict(study.best_params)
    best_w_pow = best_p.pop("weight_power")

    lgb_best = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(LABELS),
        subsample_freq=1,
        n_jobs=N_JOBS,
        random_state=SEED,
        verbose=-1,
        **best_p,
    )
    lgb_best.fit(
        X_tr_lgb,
        y_train,
        sample_weight=make_sample_weights(y_train, power=best_w_pow),
        eval_set=[(X_va_lgb, y_val)],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    lgb_tune_sec = round(time.time() - t0, 2)

    lgb_val_prob = lgb_best.predict_proba(X_va_lgb).astype(np.float32)
    t_inf = time.perf_counter()
    lgb_test_prob = lgb_best.predict_proba(X_te_lgb).astype(np.float32)
    lgb_inf_ms = round(((time.perf_counter() - t_inf) / len(y_test)) * 1000.0, 4)

    lgb_val_m = compute_metrics(y_val, lgb_val_prob)
    lgb_test_m = compute_metrics(y_test, lgb_test_prob)
    joblib.dump(lgb_tfidf_tuned, MODELS_DIR / "tuned_lgbm_tfidf.joblib", compress=3)
    joblib.dump(lgb_best, MODELS_DIR / "tuned_lightgbm.joblib", compress=3)
    tuned_probs["tuned_lightgbm_val_prob"] = lgb_val_prob
    tuned_probs["tuned_lightgbm_test_prob"] = lgb_test_prob

    comparisons.append({
        "key": "tuned_lightgbm",
        "baseline_key": "lightgbm",
        "model_name": "LightGBM",
        "family": "Ensemble / Boosting",
        "method": "Bayesian Opt (Optuna, 25 Trials)",
        "best_params": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in study.best_params.items()} | {"tfidf_max_features": 3000, "ngram_range": "(1, 3)"},
        "cv_best_score": round(float(study.best_value), 4),
        "tuning_time_sec": lgb_tune_sec,
        "inference_ms_per_sample": lgb_inf_ms,
        "before_test": classical_res["lightgbm"]["test"],
        "after_val": lgb_val_m,
        "after_test": lgb_test_m,
    })
    print(
        f"  [LightGBM Optuna] Best Val Macro-F1={study.best_value:.4f} | "
        f"Before Test Macro-F1={classical_res['lightgbm']['test']['macro_f1']:.4f} -> "
        f"After Macro-F1={lgb_test_m['macro_f1']:.4f} | Acc={lgb_test_m['accuracy']:.4f} | AUC={lgb_test_m['roc_auc_macro']:.4f} ({lgb_tune_sec}s)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 4. TextCNN (Deep Learning) — Structured Hyperparameter Search (6 Configs)
    # -----------------------------------------------------------------------
    print("\n[Phase 6A - 4/4] Tuning TextCNN (1D-CNN) via Structured Validation Search (6 configs)...", flush=True)
    t0 = time.time()
    vocab, emb_matrix = load_word2vec_embedding_matrix(
        MODELS_DIR / "w2v_vocab.json", MODELS_DIR / "w2v_embeddings.npy"
    )
    tr_seqs = encode_texts(train_df["lemma_text"].tolist(), vocab, MAX_SEQ_LEN)
    va_seqs = encode_texts(val_df["lemma_text"].tolist(), vocab, MAX_SEQ_LEN)
    te_seqs = encode_texts(test_df["lemma_text"].tolist(), vocab, MAX_SEQ_LEN)

    val_loader = DataLoader(SequenceDataset(va_seqs, y_val), batch_size=128, shuffle=False, collate_fn=dynamic_pad_collate)
    test_loader = DataLoader(SequenceDataset(te_seqs, y_test), batch_size=128, shuffle=False, collate_fn=dynamic_pad_collate)

    cnn_configs = [
        {"kernel_sizes": (2, 3, 4), "num_filters": 128, "dropout": 0.40, "lr": 1.5e-3, "weight_power": 0.55},
        {"kernel_sizes": (2, 3, 4, 5), "num_filters": 96, "dropout": 0.45, "lr": 1.5e-3, "weight_power": 0.50},
        {"kernel_sizes": (2, 3, 4, 5), "num_filters": 128, "dropout": 0.50, "lr": 2.0e-3, "weight_power": 0.60},
        {"kernel_sizes": (3, 4, 5), "num_filters": 128, "dropout": 0.35, "lr": 1.2e-3, "weight_power": 0.50},
        {"kernel_sizes": (1, 2, 3, 4), "num_filters": 96, "dropout": 0.45, "lr": 2.0e-3, "weight_power": 0.55},
        {"kernel_sizes": (1, 2, 3, 5), "num_filters": 128, "dropout": 0.50, "lr": 1.5e-3, "weight_power": 0.65},
    ]

    best_cnn_val_f1 = -1.0
    best_cnn_cfg = None
    best_cnn_state = None
    cnn_trials_log = []

    for c_idx, cfg in enumerate(cnn_configs, start=1):
        torch.manual_seed(SEED + c_idx)
        np.random.seed(SEED + c_idx)
        train_loader = DataLoader(SequenceDataset(tr_seqs, y_train), batch_size=64, shuffle=True, collate_fn=dynamic_pad_collate)
        model = TextCNN(
            vocab_size=len(vocab),
            embed_dim=emb_matrix.shape[1],
            num_classes=len(LABELS),
            kernel_sizes=cfg["kernel_sizes"],
            num_filters=cfg["num_filters"],
            dropout=cfg["dropout"],
            pretrained_embeddings=emb_matrix,
        )
        cw = compute_smoothed_class_weights(y_train, len(LABELS), power=cfg["weight_power"])
        crit = nn.CrossEntropyLoss(weight=cw)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=1e-5)

        local_best_f1 = -1.0
        local_best_state = copy.deepcopy(model.state_dict())
        for ep in range(1, 9):
            model.train()
            for ids, lengths, labels in train_loader:
                opt.zero_grad()
                loss = crit(model(ids, lengths), labels)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            vp, _ = predict_dl(model, val_loader)
            vf1 = float(f1_score(y_val, np.argmax(vp, axis=1), average="macro", zero_division=0))
            if vf1 > local_best_f1:
                local_best_f1 = vf1
                local_best_state = copy.deepcopy(model.state_dict())

        cnn_trials_log.append({"trial": c_idx, **{k: str(v) for k, v in cfg.items()}, "val_macro_f1": round(local_best_f1, 4)})
        print(f"    CNN Trial {c_idx}/6 | kernels={cfg['kernel_sizes']} filters={cfg['num_filters']} drop={cfg['dropout']} wpow={cfg['weight_power']} -> Val Macro-F1={local_best_f1:.4f}", flush=True)
        if local_best_f1 > best_cnn_val_f1:
            best_cnn_val_f1 = local_best_f1
            best_cnn_cfg = cfg
            best_cnn_state = local_best_state

    cnn_best = TextCNN(
        vocab_size=len(vocab),
        embed_dim=emb_matrix.shape[1],
        num_classes=len(LABELS),
        kernel_sizes=best_cnn_cfg["kernel_sizes"],
        num_filters=best_cnn_cfg["num_filters"],
        dropout=best_cnn_cfg["dropout"],
        pretrained_embeddings=emb_matrix,
    )
    cnn_best.load_state_dict(best_cnn_state)
    cnn_tune_sec = round(time.time() - t0, 2)

    cnn_val_prob, _ = predict_dl(cnn_best, val_loader)
    cnn_test_prob, cnn_inf_ms = predict_dl(cnn_best, test_loader)
    cnn_val_m = compute_metrics(y_val, cnn_val_prob)
    cnn_test_m = compute_metrics(y_test, cnn_test_prob)

    torch.save(
        {
            "state_dict": cnn_best.state_dict(),
            "config": {
                "vocab_size": len(vocab),
                "embed_dim": emb_matrix.shape[1],
                "num_classes": len(LABELS),
                "kernel_sizes": best_cnn_cfg["kernel_sizes"],
                "num_filters": best_cnn_cfg["num_filters"],
                "dropout": best_cnn_cfg["dropout"],
            },
        },
        MODELS_DIR / "tuned_textcnn.pt",
    )
    tuned_probs["tuned_textcnn_val_prob"] = cnn_val_prob
    tuned_probs["tuned_textcnn_test_prob"] = cnn_test_prob

    comparisons.append({
        "key": "tuned_textcnn",
        "baseline_key": "textcnn",
        "model_name": "TextCNN (1D-CNN)",
        "family": "CNN for Text (Deep Learning)",
        "method": "Structured Validation Search (6 Configs)",
        "best_params": {k: str(v) for k, v in best_cnn_cfg.items()},
        "cv_best_score": round(float(best_cnn_val_f1), 4),
        "tuning_time_sec": cnn_tune_sec,
        "inference_ms_per_sample": cnn_inf_ms,
        "before_test": dl_res["textcnn"]["test"],
        "after_val": cnn_val_m,
        "after_test": cnn_test_m,
        "trials": cnn_trials_log,
    })
    print(
        f"  [TextCNN Tuned] Best={best_cnn_cfg} | "
        f"Before Test Macro-F1={dl_res['textcnn']['test']['macro_f1']:.4f} -> "
        f"After Macro-F1={cnn_test_m['macro_f1']:.4f} | Acc={cnn_test_m['accuracy']:.4f} | AUC={cnn_test_m['roc_auc_macro']:.4f} ({cnn_tune_sec}s)",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 5. Bonus Multi-Family Soft-Voting Meta-Ensemble (Tuned LightGBM + Tuned LR + Calibrated SVM + Tuned TextCNN + Fine-Tuned BERT)
    # -----------------------------------------------------------------------
    cls_npz = np.load(RESULTS_DIR / "preds_classical.npz")
    dl_npz = np.load(RESULTS_DIR / "preds_dl_transformer.npz")

    val_blend = (
        0.35 * lgb_val_prob
        + 0.25 * lr_val_prob
        + 0.15 * cls_npz["linear_svm_val_prob"]
        + 0.15 * cnn_val_prob
        + 0.10 * dl_npz["bert_finetuned_val_prob"]
    )
    test_blend = (
        0.35 * lgb_test_prob
        + 0.25 * lr_test_prob
        + 0.15 * cls_npz["linear_svm_test_prob"]
        + 0.15 * cnn_test_prob
        + 0.10 * dl_npz["bert_finetuned_test_prob"]
    )
    ens_val_m = compute_metrics(y_val, val_blend)
    ens_test_m = compute_metrics(y_test, test_blend)
    tuned_probs["soft_voting_ensemble_val_prob"] = val_blend.astype(np.float32)
    tuned_probs["soft_voting_ensemble_test_prob"] = test_blend.astype(np.float32)
    print(
        f"\n  [Multi-Family Soft-Voting Ensemble TEST] Acc={ens_test_m['accuracy']:.4f} | "
        f"Macro-F1={ens_test_m['macro_f1']:.4f} | Wt-F1={ens_test_m['weighted_f1']:.4f} | AUC={ens_test_m['roc_auc_macro']:.4f}",
        flush=True,
    )

    # Generate plots & save JSON/NPZ
    plot_before_after(comparisons)
    plot_optuna_history(study)
    print("  Saved -> outputs/figures/tune_01_before_after_comparison.png", flush=True)
    print("  Saved -> outputs/figures/tune_02_optuna_history.png", flush=True)

    payload = {
        "tuned_models": comparisons,
        "soft_voting_ensemble": {
            "key": "soft_voting_ensemble",
            "model_name": "Hybrid Multi-Family Ensemble",
            "family": "Meta-Ensemble (5 Families)",
            "weights": {"tuned_lightgbm": 0.35, "tuned_logistic_regression": 0.25, "linear_svm": 0.15, "tuned_textcnn": 0.15, "bert_finetuned": 0.10},
            "val": ens_val_m,
            "test": ens_test_m,
        },
    }
    (RESULTS_DIR / "tuning_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS_DIR / "preds_tuned.npz", **tuned_probs)
    print("[Phase 6A] Hyperparameter tuning complete & saved!", flush=True)


if __name__ == "__main__":
    main()
